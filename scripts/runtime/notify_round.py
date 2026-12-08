#!/usr/bin/env python3
"""Notify only after a completed solver round and all benchmark summaries exist."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

BFCL = ["bfcl_simple_python", "bfcl_simple_java", "bfcl_simple_javascript",
        "bfcl_multiple", "bfcl_live_simple", "bfcl_live_multiple"]
ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--round", type=int, required=True)
    args = parser.parse_args()
    storage = Path(os.environ["STORAGE_PATH"])
    with (storage.parent / f'round_{args.round}_notify.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        pending = storage.parent / f"round_{args.round}_notification_pending.json"
        pending.unlink(missing_ok=True)
        try:
            _complete_round(args, storage)
        except Exception:
            pending.write_text(json.dumps({'round': args.round, 'model': args.model}) + '\n')
            raise


def _complete_round(args, storage):
    model = Path(args.model)
    if not ((model / "model.safetensors").is_file() or
            (model / "model.safetensors.index.json").is_file()):
        raise RuntimeError("Completed round is missing its merged checkpoint")
    eval_dir = storage / "evaluation" / args.model.replace("/", "_")
    rows = {name: json.loads((eval_dir / f"accuracy_{name}.json").read_text())
            for name in ["api_bank", *BFCL]}
    for name, row in rows.items():
        if row.get("model") != args.model or row.get("dataset") != name:
            raise RuntimeError(f"Evaluation identity mismatch: {name}")
        if (row.get('metric') != 'avg@8' or row.get('num_samples') != 8
                or int(row.get('total', 0)) <= 0
                or not math.isfinite(float(row['accuracy']))
                or not 0 <= float(row['accuracy']) <= 100):
            raise RuntimeError(f"Incomplete or incompatible evaluation: {name}")
    api = float(rows["api_bank"]["accuracy"])
    bfcl = sum(float(rows[name]["accuracy"]) for name in BFCL) / len(BFCL)
    message = f"第 {args.round} 轮已结束\nAPI-Bank 准确率：{api:.2f}%\nBFCL 准确率：{bfcl:.2f}%"
    stamp = storage.parent / f"round_{args.round}_complete.json"
    previous = json.loads(stamp.read_text()) if stamp.exists() else {}
    record = {"round": args.round, "model": args.model, "api_bank": api,
              "bfcl6": bfcl, "message": message, "notified": False}
    if previous.get("notified") and previous.get("model") == args.model:
        return
    for attempt in range(3):
        try:
            result = subprocess.run([sys.executable, str(ROOT / "scripts/runtime/notify_feishu.py"), message],
                                    capture_output=True, text=True, timeout=75)
            success = result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            success = False
        if success:
            record["notified"] = True
            break
        print(f"Round notification attempt {attempt + 1} failed", flush=True)
        if attempt < 2:
            time.sleep(5)
    stamp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(message, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Notification failures must not alter the training workflow.
        print(f"Round notification failed: {type(exc).__name__}", flush=True)
