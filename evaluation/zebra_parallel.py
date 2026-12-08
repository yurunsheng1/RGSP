"""One independent vLLM TP=1 process per visible GPU, followed by an atomic merge."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from evaluation.zebra_checkpoint import atomic_json
from evaluation.zebra_generate import argument_parser, build_summary
from logical_reasoning.benchmark import load_zebra_samples

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_KEYS = ("model", "split", "num_samples", "temperature", "top_p", "top_k", "seed", "max_tokens")


def shard_samples(samples, index, count):
    if count < 1 or not 0 <= index < count:
        raise ValueError("Invalid Zebra shard index/count")
    return samples[index::count]


def merge_shards(args, samples, directories, output):
    rows = [None] * len(samples)
    for index, directory in enumerate(directories):
        payload = json.loads((directory / "results_zebra_logic.json").read_text())
        summary = json.loads((directory / "accuracy_zebra_logic.json").read_text())
        for key in PROTOCOL_KEYS:
            if summary.get(key) != getattr(args, key):
                raise ValueError(f"Shard {index} protocol mismatch: {key}")
        records = [row for row in payload if "responses" in row]
        expected = shard_samples(samples, index, len(directories))
        if len(records) != len(expected):
            raise ValueError(f"Shard {index} incomplete")
        for offset, (row, sample) in enumerate(zip(records, expected)):
            if row["id"] != sample.get("puzzle_id") or row["prompt"] != sample["prompt"]:
                raise ValueError(f"Shard {index} puzzle identity/order mismatch")
            if len(row["responses"]) != args.num_samples or len(row["sample_scores"]) != args.num_samples:
                raise ValueError(f"Shard {index} response count mismatch")
            rows[index + offset * len(directories)] = row
    if any(row is None for row in rows):
        raise ValueError("Missing evaluation rows")
    summary = build_summary(args, rows)
    summary["parallelism"] = {"workers": len(directories), "tensor_parallel_size": 1,
                              "partition": "dataset_index_mod_workers", "seed_policy": "same_seed_per_worker"}
    atomic_json(output / "results_zebra_logic.json", rows + [summary])
    atomic_json(output / "accuracy_zebra_logic.json", summary)
    return summary


def stop_processes(processes):
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 30
    for process in processes:
        try:
            process.wait(timeout=max(.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def main(argv=None):
    parser = argument_parser()
    parser.add_argument("--gpus", default=os.getenv("ZEBRA_EVAL_GPUS", "0,1,2,3,4,5,6,7"))
    args = parser.parse_args(argv)
    gpus = args.gpus.replace(",", " ").split()
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("Evaluation GPU list must be nonempty and unique")
    samples = load_zebra_samples(args.dataset_path, private_dataset_path=args.private_dataset_path,
                                split=args.split, require_answers=True)
    if not samples:
        raise ValueError("Empty Zebra evaluation dataset")
    gpus = gpus[:len(samples)]
    output = Path(args.output_dir or Path(os.environ["STORAGE_PATH"]) / "evaluation" / args.model.replace("/", "_"))
    output.mkdir(parents=True, exist_ok=True)
    directories = [output / "shards" / f"shard_{i:02d}_of_{len(gpus):02d}" for i in range(len(gpus))]
    children = []
    retries = [0] * len(gpus)
    log_offsets = [0] * len(gpus)
    retry_limit = int(os.getenv('ZEBRA_EVAL_PORT_RETRIES', '2'))
    port_base = int(os.getenv('ZEBRA_EVAL_PORT_BASE', '20000'))
    if not 0 <= retry_limit <= 8 or not 1024 <= port_base <= 65535 - 256 * len(gpus):
        raise ValueError('Invalid evaluation port range or retry limit')
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    previous = {s: signal.signal(s, interrupted) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        with ExitStack() as stack:
            def launch(index):
                gpu, directory = gpus[index], directories[index]
                directory.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, "-m", "evaluation.zebra_generate"]
                for key in PROTOCOL_KEYS + ("dataset_path", "private_dataset_path", "gpu_memory_utilization"):
                    value = getattr(args, key)
                    if value is not None:
                        command += [f"--{key}", str(value)]
                command += ["--shard_index", str(index), "--num_shards", str(len(gpus)), "--output_dir", str(directory)]
                log = stack.enter_context((directory / "worker.log").open("a"))
                log_offsets[index] = (directory / 'worker.log').stat().st_size
                # Separate blocks avoid the free-port lookup/bind race between
                # eight independent TP=1 engines, including on hostNetwork nodes.
                env = {**os.environ, 'CUDA_VISIBLE_DEVICES': gpu,
                       'VLLM_PORT': str(port_base + 256 * index + 16 * retries[index])}
                return subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
            for index in range(len(gpus)):
                children.append(launch(index))
            while True:
                for index, process in enumerate(children):
                    if process.poll() not in (None, 0):
                        with (directories[index] / 'worker.log').open('rb') as log:
                            log.seek(log_offsets[index])
                            error = log.read().decode(errors='replace')
                        if 'EADDRINUSE' in error and retries[index] < retry_limit:
                            stop_processes([process])
                            retries[index] += 1
                            print(f'ZEBRA_PORT_RETRY shard={index} attempt={retries[index]}', flush=True)
                            children[index] = launch(index)
                        else:
                            raise RuntimeError(f"Zebra evaluation shard failed; see {output}/shards/*/worker.log")
                if all(p.poll() == 0 for p in children):
                    break
                time.sleep(1)
            if any(p.returncode for p in children):
                raise RuntimeError(f"Zebra evaluation shard failed; see {output}/shards/*/worker.log")
            summary = merge_shards(args, samples, directories, output)
            print(json.dumps(summary, ensure_ascii=False), flush=True)
    finally:
        stop_processes(children)
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    main()
