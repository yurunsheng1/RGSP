"""One dedicated finite dispatch benchmark allocation, with unconditional cleanup."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import yaml
from evaluation.zebra_cluster import command, configure_cluster, render_job, cleanup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Monitor an existing allocation without submitting another")
    parser.add_argument("--notify-feishu", action="store_true")
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=args.resume)
    namespace = configure_cluster(directory)
    manifest = directory / "manifest.yaml"
    if args.resume:
        state = json.loads((directory / "allocation.json").read_text())
        name, namespace = state["job"], state["namespace"]
        docs = list(yaml.safe_load_all(manifest.read_text()))
    else:
        name, docs = render_job(ROOT / "scripts/runtime/benchmark_questioner_dispatch.sh", directory, namespace, 3600)
        job_doc = next(doc for doc in docs if doc["kind"] == "Job")
        job_doc["spec"]["template"]["spec"]["containers"][0]["env"].append(
            {"name": "Q_DISPATCH_BENCHMARK_OUTPUT", "value": str(directory / "run")})
        state = {"job": name, "namespace": namespace, "phase": "submitting", "started_unix": time.time()}
    state["monitor_pid"] = os.getpid()
    state["notify_feishu"] = args.notify_feishu

    def save():
        path = directory / "allocation.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(path)

    def notify(key, message):
        if not args.notify_feishu or key in state.get("notifications", {}):
            return True
        env = {k: v for k, v in os.environ.items()
               if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")}
        try:
            result = subprocess.run([sys.executable, str(ROOT / "scripts/runtime/notify_feishu.py"), message],
                                    env=env, capture_output=True, text=True, timeout=55)
            if result.returncode:
                raise RuntimeError(f"Feishu sender exited {result.returncode}")
        except Exception as exc:
            state.setdefault("notification_errors", []).append({"key": key, "unix": time.time(), "error": str(exc)})
            save()
            print(f"Notification {key} failed: {exc}", flush=True)
            return False
        state.setdefault("notifications", {})[key] = {"unix": time.time(), "message": message}
        save()
        print(f"Sent Feishu notification: {key}", flush=True)
        return True

    save()
    try:
        if not args.resume:
            manifest.write_text(yaml.safe_dump_all(docs, sort_keys=False))
            command(["kubectl", "create", "-f", "-"], input=yaml.safe_dump(job_doc, sort_keys=False))
            live_job = json.loads(command(["kubectl", "get", "job", name, "-n", namespace, "-o", "json"]))
            for doc in docs:
                if doc["kind"] != "Job":
                    doc["metadata"]["ownerReferences"] = [{"apiVersion": "batch/v1", "kind": "Job",
                        "name": name, "uid": live_job["metadata"]["uid"], "blockOwnerDeletion": False}]
            manifest.write_text(yaml.safe_dump_all(docs, sort_keys=False))
            for doc in docs:
                if doc["kind"] != "Job":
                    command(["kubectl", "create", "-f", "-"], input=yaml.safe_dump(doc, sort_keys=False))
        print(f"Monitoring {name}", flush=True)
        deadline = time.monotonic() + 5400
        while time.monotonic() < deadline:
            job = json.loads(command(["kubectl", "get", "job", name, "-n", namespace, "-o", "json"]))
            pods = json.loads(command(["kubectl", "get", "pods", "-n", namespace,
                                      "-l", f"job-name={name}", "-o", "json"]))["items"]
            if pods:
                pod = pods[0]
                state.update(pod=pod["metadata"]["name"], node=pod["spec"].get("nodeName"),
                             phase=pod["status"]["phase"])
                save()
                if state["phase"] == "Running":
                    notify("running", f"Qwen3-8B 动态打分测试已进入 Running。\n节点：{state['node']}\n"
                           f"作业：{name}\nQuestioner TP=1，32×4=128 个候选；8 卡 Solver，每批 8 道、每题 10 次。\n"
                           "不做 evaluation 或参数更新，完成后自动释放本次节点。")
            conditions = job.get("status", {}).get("conditions", [])
            terminal = next((c for c in conditions if c["type"] in ("Complete", "Failed") and c["status"] == "True"), None)
            if terminal:
                state["phase"] = terminal["type"]
                state["condition"] = terminal
                save()
                if terminal["type"] == "Failed":
                    raise RuntimeError(f"Benchmark job failed: {terminal}")
                print("Benchmark completed", flush=True)
                break
            time.sleep(10)
        else:
            raise TimeoutError("Benchmark allocation exceeded overall deadline")
    except BaseException as exc:
        state["error"] = str(exc)
        raise
    finally:
        cleanup(manifest, namespace)
        # Read-only verification of exact objects, never other allocations.
        remaining = []
        for doc in docs:
            text = command(["kubectl", "get", doc["kind"], doc["metadata"]["name"],
                            "-n", namespace, "--ignore-not-found", "-o", "name"]).strip()
            if text:
                remaining.append(text)
        pods = json.loads(command(["kubectl", "get", "pods", "-n", namespace,
                                  "-l", f"job-name={name}", "-o", "json"]))["items"]
        state.update(cleanup_verified=not remaining and not pods, remaining_objects=remaining,
                     remaining_pods=[p["metadata"]["name"] for p in pods], finished_unix=time.time())
        save()
        if state.get("phase") == "Complete" and (directory / "run/tp1/result.json").exists():
            result = json.loads((directory / "run/tp1/result.json").read_text())
            metrics = result["metrics"]
            message = ("Qwen3-8B 动态打分测试已完成。\n"
                       f"Questioner rollout：{metrics['timing_s/gen']:.1f} 秒\n"
                       f"Solver 打分：{metrics['timing_s/solver_reward']:.1f} 秒\n"
                       f"rollout＋打分全流程：{metrics['timing_s/rollout_and_reward']:.1f} 秒\n"
                       f"候选数：{metrics['rollout/sequences']}；未做 evaluation 或参数更新。\n")
        else:
            message = f"Qwen3-8B 动态打分测试异常结束。\n作业：{name}\n原因：{state.get('error', state.get('phase'))}\n"
        message += "本次计算资源已释放。" if state["cleanup_verified"] else "资源释放尚未确认，请检查。"
        for attempt in range(3):
            if notify("finished", message):
                break
            if attempt < 2:
                time.sleep(5)
        print(json.dumps(state), flush=True)


if __name__ == "__main__":
    main()
