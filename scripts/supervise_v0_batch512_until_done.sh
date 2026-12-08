#!/usr/bin/env bash
set -euo pipefail

# Persistent recovery supervisor. It never touches an active run; after a
# terminal failure it waits for the guarded process to disappear and launches
# the next isolated run root/session. A successful run is left untouched.
RUN_BASE="${RUN_BASE:-/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-v0-batch512-20260822}"
RUN_INDEX="${RUN_INDEX:-1}"
MAX_RETRIES="${MAX_RETRIES:-9999}"
LAUNCHER="${LAUNCHER:-/home/jovyan1/skill-self-play-lookahead/scripts/launch_lookahead_v0_batch512_eval_guarded.sh}"
LOG="${SUPERVISOR_LOG:-/home/jovyan1/skillsp-official-runs/lookahead_v0_batch512_supervisor.log}"

mkdir -p "$(dirname "$LOG")"
exec >>"$LOG" 2>&1
echo "$(date -Is) supervisor_start run_index=$RUN_INDEX max_retries=$MAX_RETRIES"

while (( RUN_INDEX <= MAX_RETRIES )); do
    session="lookahead_v0_batch512_r${RUN_INDEX}"
    root="${RUN_BASE}-r${RUN_INDEX}"
    status="$root/status.json"

    # Do not interfere with an active run. This also makes the supervisor safe
    # to start after the launcher has already created its tmux sessions.
    while tmux has-session -t "=$session" 2>/dev/null || \
          tmux has-session -t "=${session}_memory_guard" 2>/dev/null || \
          tmux has-session -t "=${session}_status_watcher" 2>/dev/null; do
        echo "$(date -Is) active session=$session"
        sleep 300
    done

    if [[ ! -e "$status" ]]; then
        # r1 may still be in the tiny launch gap; do not infer failure yet.
        if (( RUN_INDEX == 1 )); then
            echo "$(date -Is) waiting_for_initial_status root=$root"
            sleep 30
            continue
        fi
        echo "$(date -Is) missing_status root=$root; retrying"
    else
        state=$(python3 - "$status" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1])).get("state", ""))
except Exception:
    print("")
PY
)
        echo "$(date -Is) terminal_state run=$RUN_INDEX state=$state status=$status"
        if [[ "$state" == "SUCCESS" ]]; then
            echo "$(date -Is) supervisor_done success_run=$RUN_INDEX"
            exit 0
        fi
    fi

    # Wait until the previous run has released GPUs and the cgroup working set
    # is genuinely low. The guarded launcher performs its own stricter check.
    while true; do
        current=$(< /sys/fs/cgroup/memory.current)
        read -r anon inactive_file active_file shmem < <(awk '$1 == "anon" {anon=$2} $1 == "inactive_file" {inactive_file=$2} $1 == "active_file" {active_file=$2} $1 == "shmem" {shmem=$2} END {printf "%s %s %s %s\n", anon+0, inactive_file+0, active_file+0, shmem+0}' /sys/fs/cgroup/memory.stat)
        working_set=$((current - inactive_file - active_file + shmem))
        (( working_set < 0 )) && working_set=0
        gpu_busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 4096 {n++} END {print n+0}')
        echo "$(date -Is) retry_gate run=$((RUN_INDEX+1)) current=$current working_set=$working_set anon=$anon gpu_busy=$gpu_busy"
        if (( working_set < 34359738368 && anon < 17179869184 && gpu_busy == 0 )); then
            break
        fi
        sleep 30
    done

    RUN_INDEX=$((RUN_INDEX + 1))
    next_session="lookahead_v0_batch512_r${RUN_INDEX}"
    next_root="${RUN_BASE}-r${RUN_INDEX}"
    echo "$(date -Is) restarting session=$next_session root=$next_root"
    if SKILL_SP_RUN_ROOT="$next_root" SKILL_SP_SESSION="$next_session" bash "$LAUNCHER"; then
        echo "$(date -Is) restart_launched session=$next_session"
    else
        echo "$(date -Is) restart_launcher_refused session=$next_session"
        sleep 30
    fi
done

echo "$(date -Is) supervisor_exhausted max_retries=$MAX_RETRIES"
exit 1
