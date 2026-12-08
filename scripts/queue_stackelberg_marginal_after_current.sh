#!/usr/bin/env bash
set -euo pipefail

SOURCE_SESSION="${SKILL_SP_SOURCE_SESSION:-stackelberg_v0_r1}"
LAUNCHER=/home/jovyan1/skill-self-play-lookahead/scripts/launch_stackelberg_marginal_v0_guarded.sh
TARGET_ROOT="${SKILL_SP_TARGET_ROOT:-/home/jovyan1/skillsp-official-runs/qwen3-4b-stackelberg-marginal-v0-20260824-r1}"
TARGET_SESSION="${SKILL_SP_TARGET_SESSION:-stackelberg_marginal_v0_r1}"
START_MAX_WORKING_SET="${SKILL_SP_START_MAX_WORKING_SET_BYTES:-34359738368}"
START_MAX_ANON="${SKILL_SP_START_MAX_ANON_BYTES:-17179869184}"

echo "Waiting for training session: $SOURCE_SESSION"
while tmux has-session -t "=$SOURCE_SESSION" 2>/dev/null; do
    sleep 30
done

echo "Source training session ended; waiting for process and page-cache release"
while true; do
    current=$(< /sys/fs/cgroup/memory.current)
    read -r anon inactive_file active_file < <(
        awk '$1 == "anon" {anon=$2} $1 == "inactive_file" {inactive_file=$2} $1 == "active_file" {active_file=$2} END {printf "%s %s %s\n", anon+0, inactive_file+0, active_file+0}' /sys/fs/cgroup/memory.stat
    )
    working_set=$((current - inactive_file - active_file))
    (( working_set < 0 )) && working_set=0
    gpu_process_count=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | awk 'NF {count += 1} END {print count + 0}')
    if (( anon < START_MAX_ANON && working_set < START_MAX_WORKING_SET && gpu_process_count == 0 )); then
        break
    fi
    echo "Resources still busy: anon=$anon working_set=$working_set current=$current gpu_processes=$gpu_process_count"
    sleep 30
done

echo "Launching marginal Stackelberg v0: root=$TARGET_ROOT session=$TARGET_SESSION"
export SKILL_SP_RUN_ROOT="$TARGET_ROOT"
export SKILL_SP_SESSION="$TARGET_SESSION"
exec bash "$LAUNCHER"
