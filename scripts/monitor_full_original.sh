#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="${1:-/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-full-original-20260822-r2}"
LOG="${2:-/home/jovyan1/skillsp-official-runs/lookahead_full_original_monitor.log}"
mkdir -p "$(dirname "$LOG")"
while true; do
    {
        echo "==== $(date -Is) ===="
        python3 - "$RUN_ROOT/status.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print("status", d.get("state"), d.get("reason"), d.get("progress"), d.get("updated_at"), d.get("evidence"))
except Exception as exc:
    print("status_error", repr(exc))
PY
        nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader || true
        tail -n 1 "$RUN_ROOT/memory_guard.log" 2>/dev/null || true
    } >> "$LOG" 2>&1
    sleep 300
done
