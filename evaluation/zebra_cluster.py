"""Submit one finite, dedicated 8-GPU evaluation allocation and always clean it up.

Runs as a background child of the coordinator. Only its own rendered manifest is
deleted; no lookup or deletion of training allocations is performed.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

import yaml

from evaluation.zebra_checkpoint import atomic_json
from scripts.runtime.submit_kjob import replace

ROOT = Path(__file__).resolve().parents[1]


class ClusterCommandError(RuntimeError):
    pass


def configure_cluster(directory):
    """Support both login-node kubeconfig and in-cluster ServiceAccount identity."""
    account = Path('/var/run/secrets/kubernetes.io/serviceaccount')
    if not os.environ.get('KUBECONFIG') and not (Path.home() / '.kube/config').exists() and (account / 'token').exists():
        path = directory / 'kubeconfig.yaml'
        host = os.environ.get('KUBERNETES_SERVICE_HOST', 'kubernetes.default.svc')
        port = os.environ.get('KUBERNETES_SERVICE_PORT', '443')
        path.write_text(yaml.safe_dump({
            'apiVersion': 'v1', 'kind': 'Config', 'current-context': 'evaluation',
            'clusters': [{'name': 'cluster', 'cluster': {'server': f'https://{host}:{port}',
                         'certificate-authority': str(account / 'ca.crt')}}],
            'users': [{'name': 'serviceaccount', 'user': {'tokenFile': str(account / 'token')}}],
            'contexts': [{'name': 'evaluation', 'context': {'cluster': 'cluster', 'user': 'serviceaccount'}}],
        }))
        os.environ['KUBECONFIG'] = str(path)
    if not os.environ.get('KUBE_USER_NAMESPACE') and (account / 'namespace').exists():
        os.environ['KUBE_USER_NAMESPACE'] = (account / 'namespace').read_text().strip()
    namespace = os.environ['KUBE_USER_NAMESPACE']
    if not os.environ.get('KUEUE_USER_QUEUE'):
        kubectl = os.getenv('ZEBRA_KUBECTL', 'kubectl')
        queues = json.loads(command([kubectl, 'get', 'localqueues.kueue.x-k8s.io', '-n', namespace, '-o', 'json']))['items']
        if len(queues) != 1:
            raise RuntimeError('Set KUEUE_USER_QUEUE explicitly when the namespace does not have exactly one LocalQueue')
        os.environ['KUEUE_USER_QUEUE'] = queues[0]['metadata']['name']
    return namespace


def command(args, **kwargs):
    try:
        return subprocess.run(args, check=True, text=True, capture_output=True, timeout=60, **kwargs).stdout
    except subprocess.CalledProcessError as exc:
        raise ClusterCommandError(f"{args[:3]} failed (exit {exc.returncode}): {exc.stderr.strip()}") from exc


def evaluation_environment(env):
    """Shared paths/runtime settings, never a serialized copy of login credentials."""
    exact = {"PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "STORAGE_PATH",
             "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_DATASETS_CACHE",
             "HF_DATASETS_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
             "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "MALLOC_ARENA_MAX",
             "LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH", "LOGICAL_SKILL_SP_ZEBRA_PRIVATE_DATASET_PATH",
             "SKILL_SP_TRUST_REMOTE_CODE", "SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT", "SKILL_SP_ENABLE_THINKING",
             "SKILL_SP_MAX_PROMPT_LENGTH", "SKILL_SP_MAX_RESPONSE_LENGTH", "SKILL_SP_MAX_MODEL_LEN",
             "SKILL_SP_MAX_NUM_BATCHED_TOKENS", "SKILL_SP_MINISTRAL_NATIVE", "SKILL_SP_MINISTRAL_FORMAT_PROMPTS",
             "SKILL_SP_MINISTRAL_SOLVER_FORMAT", "SKILL_SP_GEMMA4_NATIVE", "SKILL_SP_GEMMA4_SOLVER_FORMAT",
             "CUDA_HOME", "CUDA_PATH",
             "VLLM_DEEP_GEMM_WARMUP", "VLLM_ENABLE_V1_MULTIPROCESSING", "VLLM_USE_V1",
             "VLLM_WORKER_MULTIPROC_METHOD", "VLLM_ATTENTION_BACKEND", "VLLM_USE_TRITON_FLASH_ATTN"}
    if env.get('SKILL_SP_GEMMA4_NATIVE') == '1':
        exact.update({'VLLM_CACHE_ROOT', 'XDG_CACHE_HOME', 'FLASHINFER_WORKSPACE_BASE',
                      'TRITON_CACHE_DIR', 'CUDA_CACHE_PATH', 'TORCHINDUCTOR_CACHE_DIR',
                      'PYTHONDONTWRITEBYTECODE'})
    return {k: v for k, v in env.items() if (k in exact or k.startswith((
        "LOGICAL_SKILL_SP_BENCHMARK_", "NCCL_")))
        and not k.endswith(("_KEY", "_TOKEN", "_SECRET", "_PASSWORD"))}


def render_job(script, directory, namespace, timeout):
    rendered = command([os.getenv("ZEBRA_KJOBCTL", "kjobctl"), "create", "slurm", "--profile",
                        os.getenv("ZEBRA_EVAL_PROFILE", "slurm-profile"), "--namespace", namespace,
                        "--localqueue", os.environ["KUEUE_USER_QUEUE"], "--dry-run=client", "-o", "yaml", "--",
                        "--output", str(directory / "eval-__KJOB_NAME__.out"),
                        "--error", str(directory / "eval-__KJOB_NAME__.err"), str(script)])
    docs = [d for d in yaml.safe_load_all(rendered) if d]
    job = next(d for d in docs if d["kind"] == "Job")
    name = job["metadata"]["name"]
    job["spec"].update(backoffLimit=0, activeDeadlineSeconds=timeout + 120, ttlSecondsAfterFinished=600)
    container = job["spec"]["template"]["spec"]["containers"][0]
    container.setdefault("env", []).append({"name": "NVIDIA_DRIVER_CAPABILITIES", "value": "compute,utility,graphics"})
    return name, [replace(d, name) for d in docs]


def cleanup(manifest, namespace):
    # Deleting the Job cascades to its Pods/Workload. Delete its exact companion
    # ConfigMap and Service from the same manifest too; never use broad selectors.
    for attempt in range(3):
        try:
            command([os.getenv("ZEBRA_KUBECTL", "kubectl"), "delete", "-n", namespace, "-f", str(manifest),
                     "--ignore-not-found=true", "--cascade=foreground", "--wait=true", "--timeout=40s"])
            return
        except (subprocess.SubprocessError, OSError, ClusterCommandError):
            if attempt == 2:
                raise
            time.sleep(2)


def run(model, directory, timeout, queue_timeout):
    directory.mkdir(parents=True, exist_ok=True)
    namespace = configure_cluster(directory)
    request = directory / "request.json"
    atomic_json(request, {"model": model, "env": evaluation_environment(os.environ)})
    script = directory / "evaluate.sh"
    # A finite Slurm script: exiting (even on failure) returns the GPU allocation.
    script.write_text("\n".join([
        "#!/usr/bin/env bash", "#SBATCH --job-name=zebra-evaluation",
        "#SBATCH --gpus-per-task=nvidia.com/gpu:8", "#SBATCH --nodes=1", "#SBATCH --ntasks=1",
        "set -euo pipefail", f"cd {shlex.quote(str(ROOT))}",
        f"exec {shlex.quote(sys.executable)} -m evaluation.zebra_cluster --worker {shlex.quote(str(request))}", ""]))
    name, docs = render_job(script, directory, namespace, timeout)
    manifest = directory / "manifest.yaml"
    manifest.write_text(yaml.safe_dump_all(docs, sort_keys=False))
    status = {"job": name, "namespace": namespace, "model": model, "phase": "submitting"}
    def save():
        atomic_json(directory / "status.json", status)
    save()
    try:
        kubectl = os.getenv("ZEBRA_KUBECTL", "kubectl")
        # ServiceAccounts may create/delete companions without patch permission.
        # Create the Job once, then create its companions with owner references
        # already attached. The Pod waits for its script ConfigMap to appear.
        job_doc = next(doc for doc in docs if doc['kind'] == 'Job')
        command([kubectl, "create", "-f", "-"], input=yaml.safe_dump(job_doc, sort_keys=False))
        # TTL garbage collection also removes companions if the controller is
        # abruptly killed and cannot execute its finally block.
        job = json.loads(command([os.getenv("ZEBRA_KUBECTL", "kubectl"), "get", "job", name,
                                  "-n", namespace, "-o", "json"]))
        for doc in docs:
            if doc['kind'] != 'Job':
                doc['metadata']['ownerReferences'] = [{'apiVersion': 'batch/v1', 'kind': 'Job',
                                                       'name': name, 'uid': job['metadata']['uid']}]
        manifest.write_text(yaml.safe_dump_all(docs, sort_keys=False))
        companions = [doc for doc in docs if doc['kind'] != 'Job']
        if companions:
            command([kubectl, "create", "-f", "-"], input=yaml.safe_dump_all(companions, sort_keys=False))
        submitted = time.monotonic()
        running = None
        while True:
            job = json.loads(command([os.getenv("ZEBRA_KUBECTL", "kubectl"), "get", "job", name,
                                      "-n", namespace, "-o", "json"]))
            state = job.get("status", {})
            conditions = {c["type"] for c in state.get("conditions", []) if c.get("status") == "True"}
            if "Failed" in conditions:
                raise RuntimeError(f"Evaluation Job {name} failed: {state.get('conditions')}; logs: {directory}")
            if "Complete" in conditions:
                status["phase"] = "succeeded"
                save()
                break
            active = state.get("active", 0) and not job["spec"].get("suspend", False)
            if active and running is None:
                pods = json.loads(command([os.getenv("ZEBRA_KUBECTL", "kubectl"), "get", "pods",
                                           "-n", namespace, "-l", f"job-name={name}", "-o", "json"]))
                # Job.active also includes Pending Pods. Start the runtime clock
                # only when a node is assigned, not while waiting for capacity.
                if any(p.get('spec', {}).get('nodeName') for p in pods['items']):
                    running = time.monotonic()
            status["phase"] = "running" if running is not None else "queued"
            save()
            if running is None and time.monotonic() - submitted > queue_timeout:
                raise TimeoutError(f"Evaluation {name} queue timeout after {queue_timeout}s")
            if running is not None and time.monotonic() - running > timeout:
                raise TimeoutError(f"Evaluation {name} timeout after {timeout}s")
            time.sleep(10)
    except BaseException as exc:
        status.update(phase="failed", error=str(exc))
        save()
        raise
    finally:
        try:
            cleanup(manifest, namespace)
            status["resources_released"] = True
        except BaseException as exc:
            status.update(resources_released=False, cleanup_error=str(exc))
            raise
        finally:
            save()


def worker(request):
    request = json.loads(request.read_text())
    env = {**os.environ, **request["env"], "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
           "ZEBRA_EVAL_GPUS": "0,1,2,3,4,5,6,7"}
    os.execve("/bin/bash", ["bash", str(ROOT / "evaluation/zebra_evaluate.bash"), request["model"],
                           env.get("LOGICAL_SKILL_SP_BENCHMARK_MAX_TOKENS", "12288")], env)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--timeout", type=int, default=43200)
    parser.add_argument("--queue-timeout", type=int, default=86400)
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not args.model or not args.directory or min(args.timeout, args.queue_timeout) <= 0:
        parser.error("model, directory and positive timeouts are required")
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, interrupted)
    run(args.model, args.directory.resolve(), args.timeout, args.queue_timeout)


if __name__ == "__main__":
    main()
