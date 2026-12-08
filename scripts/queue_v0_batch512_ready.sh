#!/usr/bin/env bash
set -euo pipefail

# Queue controller for the v0-from-scratch fair run.  Readiness is based on
# reclaimable-aware working set and anonymous memory, not raw cgroup.current:
# the failed predecessor left page cache behind, which is safe to reclaim but
# would otherwise keep this queue waiting forever.
CURRENT_SESSION="${CURRENT_SESSION:-lookahead_lite_inheritv1_r3}"
CURRENT_GUARD="${CURRENT_GUARD:-${CURRENT_SESSION}_memory_guard}"
CURRENT_STATUS="${CURRENT_STATUS:-${CURRENT_SESSION}_status_watcher}"
TARGET_SESSION="${TARGET_SESSION:-lookahead_v0_batch512_r1}"
TARGET_LAUNCHER="${TARGET_LAUNCHER:-/home/jovyan1/skill-self-play-lookahead/scripts/launch_lookahead_v0_batch512_eval_guarded.sh}"
QUEUE_LOG="${QUEUE_LOG:-/home/jovyan1/skillsp-official-runs/lookahead_v0_batch512_queue_ready.log}"

mkdir -p "$(dirname "$QUEUE_LOG")"
exec >>"$QUEUE_LOG" 2>&1
echo "$(date -Is) queue_start current=$CURRENT_SESSION target=$TARGET_LAUNCHER"

while tmux has-session -t "=$CURRENT_SESSION" 2>/dev/null || \
      tmux has-session -t "=$CURRENT_GUARD" 2>/dev/null || \
      tmux has-session -t "=$CURRENT_STATUS" 2>/dev/null
do
    echo "$(date -Is) waiting current_session_or_watchers"
    sleep 30
done

while true; do
    current=$(< /sys/fs/cgroup/memory.current)
    read -r anon inactive_file active_file shmem < <(awk '$1 == "anon" {anon=$2} $1 == "inactive_file" {inactive_file=$2} $1 == "active_file" {active_file=$2} $1 == "shmem" {shmem=$2} END {printf "%s %s %s %s\n", anon+0, inactive_file+0, active_file+0, shmem+0}' /sys/fs/cgroup/memory.stat)
    working_set=$((current - inactive_file - active_file + shmem))
    (( working_set < 0 )) && working_set=0
    gpu_busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 4096 {n++} END {print n+0}')
    echo "$(date -Is) drain current=$current working_set=$working_set anon=$anon gpu_busy=$gpu_busy"
    # Conservative idle gate: 32 GiB working set / 16 GiB anon, plus all GPUs
    # idle.  The guarded launcher applies the stronger run-time thresholds.
    if (( working_set < 34359738368 && anon < 17179869184 && gpu_busy == 0 )); then
        echo "$(date -Is) starting_v0_batch512"
        if bash "$TARGET_LAUNCHER"; then
            if tmux has-session -t "=$TARGET_SESSION" 2>/dev/null; then
                echo "$(date -Is) target_started session=$TARGET_SESSION"
                exit 0
            fi
            echo "$(date -Is) launcher_returned_without_target_session; retrying"
        else
            echo "$(date -Is) launcher_refused_or_failed; retrying after drain"
        fi
    fi
    sleep 30
done
