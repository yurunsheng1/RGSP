#!/usr/bin/env bash
set -euo pipefail

CURRENT_BASE="${CURRENT_BASE:-/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-v0-batch512-20260822}"
CURRENT_PREFIX="${CURRENT_PREFIX:-lookahead_v0_batch512}"
CURRENT_SUPERVISOR="${CURRENT_SUPERVISOR:-lookahead_v0_batch512_supervisor}"
TRIGGER_RUN_INDEX="${TRIGGER_RUN_INDEX:-4}"
TARGET_LAUNCHER="${TARGET_LAUNCHER:-/home/jovyan1/skill-self-play-lookahead/scripts/launch_lookahead_full_original_guarded.sh}"
TARGET_ROOT="${TARGET_ROOT:-/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-full-original-20260822-r1}"
TARGET_SESSION="${TARGET_SESSION:-lookahead_full_original_r1}"
LOG="${SWITCH_LOG:-/home/jovyan1/skillsp-official-runs/lookahead_full_original_switch.log}"

mkdir -p "$(dirname "$LOG")"
exec >>"$LOG" 2>&1
echo "$(date -Is) switcher_start trigger_run_index=$TRIGGER_RUN_INDEX target=$TARGET_SESSION"

failure_seen=0
success_seen=0
while true; do
    for status in "$CURRENT_BASE"-r*/status.json; do
        [[ -f "$status" ]] || continue
        idx=$(sed -n 's/.*-r\([0-9][0-9]*\)\/status\.json$/\1/p' <<<"$status")
        [[ "$idx" =~ ^[0-9]+$ ]] || continue
        (( idx < TRIGGER_RUN_INDEX )) && continue
        state=$(python3 - "$status" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1])).get("state", ""))
except Exception:
    print("")
PY
)
        echo "$(date -Is) observed run=$idx state=$state status=$status"
        if [[ "$state" == "FAILED" || "$state" == "STOPPED" ]]; then
            failure_seen=1
        elif [[ "$state" == "SUCCESS" ]]; then
            success_seen=1
        fi
    done
    if (( failure_seen )); then
        echo "$(date -Is) failure_trigger stopping_v0_chain"
        tmux kill-session -t "=$CURRENT_SUPERVISOR" 2>/dev/null || true
        while IFS= read -r session; do
            [[ -z "$session" ]] && continue
            case "$session" in
                ${CURRENT_PREFIX}_r[0-9]*|${CURRENT_PREFIX}_r[0-9]*_memory_guard|${CURRENT_PREFIX}_r[0-9]*_status_watcher)
                    echo "$(date -Is) stopping_owned_session=$session"
                    tmux kill-session -t "=$session" 2>/dev/null || true
                    ;;
            esac
        done < <(tmux list-sessions -F '#{session_name}' 2>/dev/null || true)
        break
    fi
    if (( success_seen )) && ! tmux has-session -t "=$CURRENT_SUPERVISOR" 2>/dev/null; then
        echo "$(date -Is) success_trigger current_chain_finished"
        break
    fi
    sleep 300
done

while true; do
    gpu_busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 4096 {n++} END {print n+0}')
    current=$(< /sys/fs/cgroup/memory.current)
    read -r anon inactive_file active_file < <(
        awk '$1 == "anon" {anon=$2} $1 == "inactive_file" {inactive_file=$2} $1 == "active_file" {active_file=$2} END {printf "%s %s %s\n", anon+0, inactive_file+0, active_file+0}' /sys/fs/cgroup/memory.stat
    )
    working_set=$((current - inactive_file - active_file))
    (( working_set < 0 )) && working_set=0
    echo "$(date -Is) launch_gate gpu_busy=$gpu_busy current=$current working_set=$working_set anon=$anon"
    if (( gpu_busy == 0 && working_set < 34359738368 && anon < 17179869184 )); then
        break
    fi
    sleep 30
done

if [[ -e "$TARGET_ROOT/status.json" || -e "$TARGET_ROOT/Skill-SP" ]]; then
    echo "$(date -Is) target_root_nonempty refusing_launch root=$TARGET_ROOT"
    exit 1
fi
echo "$(date -Is) launching_full_original"
SKILL_SP_RUN_ROOT="$TARGET_ROOT" SKILL_SP_SESSION="$TARGET_SESSION" bash "$TARGET_LAUNCHER"
echo "$(date -Is) full_original_launched"
