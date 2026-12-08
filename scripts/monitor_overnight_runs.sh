#!/usr/bin/env bash
set -euo pipefail

LOG_PATH="${1:-/home/jovyan1/skillsp-official-runs/lookahead_overnight_monitor.log}"
CURRENT_ROOT="${CURRENT_ROOT:-/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-lite-inheritv1-20260821-r3}"
QUEUED_ROOT="${QUEUED_ROOT:-/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-v0-batch512-20260822-r1}"
mkdir -p "$(dirname "$LOG_PATH")"
exec >>"$LOG_PATH" 2>&1

while true
do
    now=$(date -Is)
    current=$(< /sys/fs/cgroup/memory.current)
    gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tr '\n' ';')
    echo "[$now] cgroup_current=$current gpu=$gpu"
    for root in "$CURRENT_ROOT" "$QUEUED_ROOT"
    do
        if [[ -f "$root/status.json" ]]; then
            printf '[%s] status ' "$now"
            python3 - "$root/status.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print(d.get("state"), d.get("reason"), d.get("progress"))
PY
        fi
        if [[ -f "$root/run.log" ]]; then
            marker=$(rg -a 'Final validation metrics:|Lookahead probes:|Skill-guided solver training finished|Starting Solver v2 test-set evaluation|Average score:' "$root/run.log" | tail -n 1 || true)
            [[ -n "$marker" ]] && echo "[$now] $(basename "$root") $marker"
        fi
    done
    sleep 300
done
