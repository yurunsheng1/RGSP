#!/usr/bin/env bash
set -euo pipefail

CURRENT_SESSION="${CURRENT_SESSION:-lookahead_lite_inheritv1_r3}"
CURRENT_GUARD="${CURRENT_GUARD:-${CURRENT_SESSION}_memory_guard}"
CURRENT_STATUS="${CURRENT_STATUS:-${CURRENT_SESSION}_status_watcher}"
TARGET_SESSION="${TARGET_SESSION:-lookahead_v0_batch512_r1}"
TARGET_LAUNCHER="${TARGET_LAUNCHER:-/home/jovyan1/skill-self-play-lookahead/scripts/launch_lookahead_v0_batch512_eval_guarded.sh}"
QUEUE_LOG="${QUEUE_LOG:-/home/jovyan1/skillsp-official-runs/lookahead_v0_batch512_queue_reliable.log}"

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

while true
do
    current=$(< /sys/fs/cgroup/memory.current)
    gpu_busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 4096 {n++} END {print n+0}')
    echo "$(date -Is) drain current=$current gpu_busy=$gpu_busy"
    if (( current < 17179869184 && gpu_busy == 0 )); then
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
