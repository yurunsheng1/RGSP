"""Profile Q rollout/reward or a full Q step; never evaluate or save checkpoints."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tp", type=int, choices=[1, 2], nargs="+", default=[1])
    parser.add_argument("--rollout-only", action="store_true", help="Stop after reward; no optimizer update")
    parser.add_argument('--prompt-batch-size', type=int, default=32)
    parser.add_argument("--dispatch-batch-size", type=int, default=0, help="Questions/request; default 0 uses static shards")
    parser.add_argument("--model", default="/data/hf/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    os.environ.update(SKILL_SP_OUTPUT_DIR=str(output), QWEN3_4B_MODEL_PATH=args.model,
                      LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH=str(ROOT / "benchmarks/ZebraLogicBench-private/grid_mode"))
    # Import only the launcher's configuration, never its main()/evaluations.
    configured = runpy.run_path(str(ROOT / "experiment_orchestration/zebra/run_full.py"))
    base = configured["E"]
    base.update(SKILL_SP_RUN_SEED="1", SKILL_SP_DYNAMIC_SAMPLING="0", SKILL_SP_ITERATION="0",
                LOGICAL_SKILL_SP_TRAIN_GPUS="0,1,2,3", LOGICAL_SKILL_SP_QUESTIONER_MAX_STEPS="1",
                LOGICAL_SKILL_SP_QUESTIONER_EXPORT="0", LOGICAL_SKILL_SP_QUESTIONER_REWARD_GPU_SHARING="1",
                SKILL_SP_VLLM_SERVICE_GPUS="0 1 2 3 4 5 6 7",
                SKILL_SP_VLLM_SERVICE_PORTS="6500 6501 6502 6503 6504 6505 6506 6507",
                VLLM_SERVICE_PORT_BASE="6500", SKILL_SP_VLLM_SERVICE_HEALTH_TIMEOUT_SECONDS="600",
                SKILL_SP_VLLM_SERVICE_MAX_RETRIES="1", PYTHONUNBUFFERED="1",
                CUDA_HOME=str(ROOT / ".pixi/envs/gpu"),
                NCCL_CUMEM_ENABLE="0", NCCL_P2P_DISABLE="1",
                LD_PRELOAD=str(ROOT / "vendor/nccl-2.27.7/lib/libnccl.so.2"))
    base['LOGICAL_SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE'] = str(args.prompt_batch_size)
    base["SKILL_SP_TRAINER_EXTRA_ARGS"] += (
        " trainer.save_freq=-1 trainer.save_final=false trainer.logger=[console,jsonl]"
    )
    if args.rollout_only:
        base["SKILL_SP_TRAINER_EXTRA_ARGS"] += " trainer.rollout_only=true trainer.val_before_train=false trainer.val_freq=-1"
    base["LOGICAL_SKILL_SP_QUESTIONER_VAL_BEFORE_TRAIN"] = "false"
    base["LOGICAL_SKILL_SP_SOLVER_DISPATCH_BATCH_SIZE"] = str(args.dispatch_batch_size)
    status = {"phase": "running", "hostname": os.uname().nodename, "model": args.model, "cases": []}
    write(output / "status.json", status)
    try:
        for tp in args.tp:
            case = output / f"tp{tp}"
            case.mkdir()
            storage = case / "Skill-SP"
            env = dict(base, SKILL_SP_OUTPUT_DIR=str(case), STORAGE_PATH=str(storage),
                       LOGICAL_SKILL_SP_LIBRARY_PATH=str(storage / "logical_skill_library/skills.json"),
                       LOGICAL_QUESTIONER_SEED_DATA_DIR=str(storage / "datasets/synthetic_questioner_seed"),
                       SKILL_SP_RAY_SPILL_DIR=str(case / "ray_spill"),
                       LOGICAL_SKILL_SP_QUESTIONER_ROLLOUT_TP=str(tp),
                       LOGICAL_SKILL_SP_SOLVER_DISPATCH_TRACE=str(case / "dispatch.jsonl"),
                       SKILL_SP_VLLM_SERVICE_LOG_DIR=str(case / "services"), RUN_ID=f"qshare-{output.name}-tp{tp}")
            # Store only experiment settings, not arbitrary inherited credentials.
            write(case / "config.json", {k: v for k, v in env.items()
                  if k.startswith(("SKILL_SP_", "LOGICAL_", "NCCL_", "VLLM_"))})
            record = {"tp": tp, "rollout_only": args.rollout_only,
                      "dispatch_batch_size": args.dispatch_batch_size,
                      "phase": "running", "started_unix": time.time()}
            status["cases"].append(record)
            write(output / "status.json", status)
            start = time.monotonic()
            with (case / "train.log").open("w") as log:
                proc = subprocess.run([
                    "bash", "scripts/skill_logical_questioner_train_penalty.sh",
                    args.model, args.model, "q_profile", "8192", "12288", "12288", "20480",
                ], env=env, stdout=log, stderr=subprocess.STDOUT, timeout=7200)
            record.update(exit_code=proc.returncode, wall_seconds=time.monotonic()-start)
            metric_path = storage / "models/q_profile/metrics.jsonl"
            if proc.returncode:
                record["phase"] = "failed"
                raise RuntimeError(f"TP={tp} failed; inspect {case / 'train.log'}")
            metrics = [json.loads(line) for line in metric_path.read_text().splitlines()]
            if len(metrics) != 1 or metrics[0]["step"] != 1:
                raise RuntimeError(f"Expected exactly one completed step: {metric_path}")
            record.update(phase="complete", metrics=metrics[0])
            write(case / "result.json", record)
            write(output / "status.json", status)
            print(json.dumps(record), flush=True)
            # Own allocation only. Stop the local Ray instance before the next topology.
            subprocess.run([str(Path(sys.executable).parent / "ray"), "stop", "--force"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=False)
        status["phase"] = "complete"
    except BaseException as exc:
        status.update(phase="failed", error=str(exc))
        raise
    finally:
        write(output / "status.json", status)
    write(output / "results.json", status)


if __name__ == "__main__":
    main()
