#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SESSION="${SKILL_SP_BASELINE_SESSION:-skillsp_paper_balanced_20260907_r1}"
GUARD_SESSION="${SESSION}_memory_guard"
OUTPUT_DIR="${SKILL_SP_OUTPUT_DIR:-/home/jovyan1/skillsp-official-runs/qwen3-4b-skillsp-paper-balanced-v0-v5-20260907-r1}"
RUN_LOG="$OUTPUT_DIR/run.log"
GUARD_LOG="$OUTPUT_DIR/memory_guard.log"
CGROUP_CURRENT="/sys/fs/cgroup/memory.current"
START_MAX_CURRENT="${SKILL_SP_MEMORY_GUARD_START_MAX_BYTES:-17179869184}"

cd "$REPO_ROOT"
source "$REPO_ROOT/activate_env.sh"

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "Refusing to reuse active tmux session: $SESSION" >&2
    exit 1
fi
if tmux has-session -t "$GUARD_SESSION" 2>/dev/null; then
    echo "Refusing to reuse active guard session: $GUARD_SESSION" >&2
    exit 1
fi
if [[ -e "$OUTPUT_DIR/Skill-SP" ]]; then
    echo "Refusing to reuse a non-clean Skill-SP output: $OUTPUT_DIR" >&2
    exit 1
fi

current="$(<"$CGROUP_CURRENT")"
if (( current >= START_MAX_CURRENT )); then
    echo "Refusing to start with cgroup memory.current=$current (limit=$START_MAX_CURRENT)." >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"
echo "$(date -Is) guarded_launch session=$SESSION current=$current" > "$GUARD_LOG"

tmux new-session -d -s "$SESSION" "cd '$REPO_ROOT' && export SKILL_SP_OUTPUT_DIR='$OUTPUT_DIR' && bash run-skill-sp-heuristic-paper-clean.sh > '$RUN_LOG' 2>&1"
tmux new-session -d -s "$GUARD_SESSION" "cd '$REPO_ROOT' && bash scripts/watch_cgroup_memory.sh '$SESSION' '$GUARD_LOG'"

echo "Training session: $SESSION"
echo "Guard session: $GUARD_SESSION"
echo "Output: $OUTPUT_DIR"
echo "Memory guard: current<120GiB anon<100GiB poll=0.25s"
