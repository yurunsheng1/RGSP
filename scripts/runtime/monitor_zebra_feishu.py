#!/usr/bin/env python3
"""Durable workspace-side Zebra completion/exit monitoring; never releases GPUs."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BUCKETS = ("Small", "Medium", "Large", "X-Large")

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)

def now():
    return datetime.now(timezone.utc).isoformat()

def round_message(run, index):
    receipt = read(run / "audit" / f"S{index}_EVAL_ACCEPTANCE.json")
    complete = read(run / "audit" / f"round{index}_COMPLETE.json")
    assert receipt["model"] == complete["new_solver"]
    folder = run / "Skill-SP" / "evaluation" / receipt["model"].replace("/", "_")
    summary = read(folder / "accuracy_zebra_logic.json")
    assert summary["num_samples"] == 8 and summary["temperature"] == 1
    assert summary["max_tokens"] == 12288 and summary["seed"] == 0
    assert receipt["num_puzzles"] == 1000 and receipt["total"] == 8000
    assert abs(summary["grid_accuracy"] - receipt["grid_acc_pct"]) <= .0051
    lines = [f"Qwen3-8B ZebraLogic 第 {index}/5 轮已结束", "full-grid exact avg@8", f"Overall: {summary['grid_accuracy']:.2f}%"]
    for bucket in BUCKETS:
        item = summary["complexity_breakdown"][bucket]
        assert item["count"] > 0
        lines.append(f"{bucket}: {item['grid_accuracy']:.2f}%")
    return "\n".join(lines)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--namespace", default="user-sxzhuang")
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()
    args.control.mkdir(parents=True, exist_ok=True)
    state_path = args.control / "feishu_receipts.json"
    state = read(state_path) if state_path.exists() else {"sent": {}, "errors": []}
    env = {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")}

    def notify(key, message):
        if key in state["sent"]:
            return
        result = subprocess.run([sys.executable, str(ROOT / "scripts/runtime/notify_feishu.py"), message], env=env, capture_output=True, text=True, timeout=80)
        if result.returncode:
            raise RuntimeError(f"Feishu sender exit {result.returncode}: {result.stderr[-1000:]}")
        state["sent"][key] = {"utc": now(), "message": message}
        write(state_path, state)
        print(f"Sent {key} at {now()}", flush=True)

    while True:
        try:
            for index in range(1, 6):
                if (args.run / "audit" / f"round{index}_COMPLETE.json").exists():
                    notify(f"round{index}", round_message(args.run, index))
            status_path = args.run / "STATUS.json"
            status = read(status_path) if status_path.exists() else {}
            if status.get("phase") == "failed":
                key = "failure:" + str(status.get("utc", "unknown"))
                notify(key, f"Qwen3-8B ZebraLogic 训练异常中止。\n轮次: {status.get('current_round', '?')}\n原因: {status.get('error', '?')}\n计算节点保留，等待修复恢复。\n日志: {args.run}/coordinator.log")
            exit_path = args.control / "exit.json"
            current_exit = False
            if exit_path.exists():
                result = read(exit_path)
                launch_path = args.control / "launch.json"
                active_launch = read(launch_path) if launch_path.exists() else {}
                current_exit = result["utc"] >= active_launch.get("utc", "")
                if current_exit and result["returncode"] != 0 and status.get("phase") != "failed":
                    notify("exit:" + result["utc"], f"Qwen3-8B ZebraLogic 训练中止，退出码 {result['returncode']}。\n节点保留。日志: {args.control}/launcher.log")
                if current_exit and result["returncode"] == 0 and status.get("phase") == "finished":
                    assert all(f"round{i}" in state["sent"] for i in range(1, 6))
                    assert read(args.run / "FINALIZE_STATUS.json")["returncode"] == 0
                    notify("finished", "Qwen3-8B ZebraLogic 五轮训练与评测全部完成。各轮结果已分别发送。")
                    write(args.control / "monitor_finished.json", {"utc": now()})
                    return
            # Poll the allocation too: a lost container may not write exit.json.
            check = subprocess.run(["kubectl", "get", "pods", "-n", args.namespace, "-l", f"job-name={args.job}", "-o", "json"], capture_output=True, text=True, timeout=25)
            if check.returncode == 0:
                pods = json.loads(check.stdout)["items"]
                if not pods or any(p["status"].get("phase") in ("Failed", "Succeeded") for p in pods):
                    notify("allocation_lost:" + args.job, f"Qwen3-8B ZebraLogic 计算节点作业已终止或消失，训练无法继续。\n作业: {args.job}\n结果目录: {args.run}")
                elif (args.control / "launch.json").exists() and not current_exit:
                    launch = read(args.control / "launch.json")
                    live = subprocess.run(["kubectl", "exec", "-n", args.namespace, pods[0]["metadata"]["name"], "--", "kill", "-0", str(launch["pid"])], capture_output=True, text=True, timeout=25)
                    if live.returncode and "No such process" in live.stderr:
                        notify("process_lost:" + launch["utc"], "Qwen3-8B ZebraLogic 训练进程已异常消失，计算节点仍保留。\n日志: " + str(args.control / "launcher.log"))
            write(args.control / "monitor_heartbeat.json", {"pid": os.getpid(), "utc": now(), "phase": status.get("phase", "waiting"), "notified_rounds": [i for i in range(1,6) if f"round{i}" in state["sent"]]})
        except Exception as exc:
            error = {"utc": now(), "error": str(exc)}
            print(json.dumps(error), flush=True)
            state["errors"] = (state["errors"] + [error])[-30:]
            write(state_path, state)
        time.sleep(args.interval)

if __name__ == "__main__":
    main()
