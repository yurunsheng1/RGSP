#!/usr/bin/env bash
set -euo pipefail

SESSION="${1:-hybrid-lookahead-formal}"
LOG_PATH="${2:-/home/jovyan1/skill-self-play-lookahead/outputs/qwen3-4b-hybrid-lookahead-formal-fullstate-20260819/memory_guard.log}"
CGROUP="/sys/fs/cgroup"
ANON_LIMIT=${SKILL_SP_MEMORY_GUARD_ANON_BYTES:-107374182400}
CURRENT_LIMIT=${SKILL_SP_MEMORY_GUARD_CURRENT_BYTES:-128849018880}
POLL_SECONDS=${SKILL_SP_MEMORY_GUARD_POLL_SECONDS:-0.25}
peak_current=0
peak_anon=0
ticks=0

printf '%s guard_start session=%s anon_limit=%s current_limit=%s\n' "$(date -Is)" "$SESSION" "$ANON_LIMIT" "$CURRENT_LIMIT" >> "$LOG_PATH"
while tmux has-session -t "=$SESSION" 2>/dev/null; do
    current=$(cat "$CGROUP/memory.current")
    anon=$(awk '$1 == "anon" {print $2}' "$CGROUP/memory.stat")
    (( current > peak_current )) && peak_current=$current
    (( anon > peak_anon )) && peak_anon=$anon
    ticks=$((ticks + 1))
    if (( ticks % 60 == 0 )); then
        printf '%s current=%s anon=%s peak_current=%s peak_anon=%s\n' "$(date -Is)" "$current" "$anon" "$peak_current" "$peak_anon" >> "$LOG_PATH"
    fi
    if (( anon >= ANON_LIMIT || current >= CURRENT_LIMIT )); then
        printf '%s MEMORY_GUARD_TRIGGER current=%s anon=%s peak_current=%s peak_anon=%s\n' "$(date -Is)" "$current" "$anon" "$peak_current" "$peak_anon" >> "$LOG_PATH"
        tmux send-keys -t "$SESSION" C-c 2>/dev/null || true
        tmux kill-session -t "$SESSION" 2>/dev/null || true
        source /home/jovyan1/skill-self-play-lookahead/activate_env.sh
        ray stop --force >> "$LOG_PATH" 2>&1 || true
        exit 2
    fi
    sleep "$POLL_SECONDS"
done
printf '%s guard_exit peak_current=%s peak_anon=%s\n' "$(date -Is)" "$peak_current" "$peak_anon" >> "$LOG_PATH"
