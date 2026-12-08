#!/usr/bin/env bash
set -euo pipefail

# Queue-only helper. It never kills or attaches to the current v0 run; it
# waits for the v0 supervisor and its owned sessions to finish, then launches
# the separate full-original run.
CURRENT_PREFIX="${CURRENT_PREFIX:-lookahead_v0_batch512}"
CURRENT_SUPERVISOR="${CURRENT_SUPERVISOR:-lookahead_v0_batch512_supervisor}"
TARGET_LAUNCHER="${TARGET_LAUNCHER:-/home/jovyan1/skill-self-play-lookahead/scripts/launch_lookahead_full_original_guarded.sh}"
TARGET_ROOT="${TARGET_ROOT:-/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-full-original-20260822-r1}"
TARGET_SESSION="${TARGET_SESSION:-lookahead_full_original_r1}"
LOG="${QUEUE_LOG:-/home/jovyan1/skillsp-official-runs/lookahead_full_original_queue.log}"

mkdir -p "$(dirname "$LOG")"
exec >>"$LOG" 2>&1
echo "$(date -Is) queue_start target=$TARGET_SESSION root=$TARGET_ROOT"

while true; do
    active=0
    while IFS= read -r session; do
        [[ -z "$session" ]] && continue
        active=1
        echo "$(date -Is) current_active session=$session"
    done < <(tmux list-sessions -F '#{session_name}' 2>/dev/null | awk -v p="^${CURRENT_PREFIX}" '$0 ~ p {print}')
    if tmux has-session -t "=$CURRENT_SUPERVISOR" 2>/dev/null; then
        active=1
        echo "$(date -Is) current_active session=$CURRENT_SUPERVISOR"
    fi
    gpu_busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 4096 {n++} END {print n+0}')
    current=$(< /sys/fs/cgroup/memory.current)
    read -r anon inactive_file active_file shmem < <(
        awk '$1 == "anon" {anon=$2} $1 == "inactive_file" {inactive_file=$2} $1 == "active_file" {active_file=$2} $1 == "shmem" {shmem=$2} END {printf "%s %s %s %s\n", anon+0, inactive_file+0, active_file+0, shmem+0}' /sys/fs/cgroup/memory.stat
    )
    working_set=$((current - inactive_file - active_file))
    (( working_set < 0 )) && working_set=0
    echo "$(date -Is) queue_gate active=$active gpu_busy=$gpu_busy current=$current working_set=$working_set anon=$anon"
    if (( active == 0 && gpu_busy == 0 && working_set < 34359738368 && anon < 17179869184 )); then
        break
    fi
    sleep 300
done

if [[ -e "$TARGET_ROOT/status.json" || -e "$TARGET_ROOT/Skill-SP" ]]; then
    echo "$(date -Is) target_root_nonempty refusing_launch root=$TARGET_ROOT"
    exit 1
fi
echo "$(date -Is) launching_full_original"
SKILL_SP_RUN_ROOT="$TARGET_ROOT" SKILL_SP_SESSION="$TARGET_SESSION" bash "$TARGET_LAUNCHER"
echo "$(date -Is) full_original_launched"
