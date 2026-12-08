#!/usr/bin/env bash
set -euo pipefail

CURRENT_SESSION="${CURRENT_SESSION:-lookahead_lite_inheritv1_r3}"
CURRENT_GUARD="${CURRENT_GUARD:-${CURRENT_SESSION}_memory_guard}"
CURRENT_STATUS="${CURRENT_STATUS:-${CURRENT_SESSION}_status_watcher}"
TARGET_LAUNCHER="${TARGET_LAUNCHER:-/home/jovyan1/skill-self-play-lookahead/scripts/launch_lookahead_v0_batch512_guarded.sh}"
QUEUE_LOG="${QUEUE_LOG:-/home/jovyan1/skillsp-official-runs/lookahead_v0_batch512_queue.log}"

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

# Let vLLM/Ray children and the cgroup file cache drain before the guarded
# launcher checks its start budget.  No process is killed here.
for _ in $(seq 1 40)
do
    current=$(< /sys/fs/cgroup/memory.current)
    gpu_busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 4096 {n++} END {print n+0}')
    echo "$(date -Is) drain current=$current gpu_busy=$gpu_busy"
    if (( current < 17179869184 && gpu_busy == 0 )); then
        break
    fi
    sleep 30
done

echo "$(date -Is) starting_v0_batch512"
exec bash "$TARGET_LAUNCHER"
