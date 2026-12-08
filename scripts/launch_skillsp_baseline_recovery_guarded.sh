#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/jovyan1/skill-self-play-lookahead"
OUTPUT_DIR="$REPO_ROOT/outputs/qwen3-4b-skillsp-heuristic-paper-clean-20260821-r2"
SESSION="${SKILL_SP_BASELINE_RECOVERY_SESSION:-skillsp_heuristic_r2_recovery}"
GUARD_SESSION="${SESSION}_memory_guard"
RUN_LOG="$OUTPUT_DIR/run.log"
GUARD_LOG="$OUTPUT_DIR/memory_guard.log"
START_MAX_CURRENT="${SKILL_SP_MEMORY_GUARD_START_MAX_BYTES:-17179869184}"
GATE_DIR="$(mktemp -d /tmp/skillsp-baseline-recovery-XXXXXX)"
GATE="$GATE_DIR/start"

cd "$REPO_ROOT"
source "$REPO_ROOT/activate_env.sh"

cleanup_failed_launch() {
    tmux kill-session -t "=$SESSION" 2>/dev/null || true
    tmux kill-session -t "=$GUARD_SESSION" 2>/dev/null || true
}
trap cleanup_failed_launch ERR

if tmux has-session -t "=$SESSION" 2>/dev/null; then
    echo "Refusing to reuse active tmux session: $SESSION" >&2
    exit 1
fi
if tmux has-session -t "=$GUARD_SESSION" 2>/dev/null; then
    echo "Refusing to reuse active guard session: $GUARD_SESSION" >&2
    exit 1
fi
if [[ -e "$OUTPUT_DIR/Skill-SP/generated_question/skill_solver_removed_problems.jsonl" ]]; then
    echo "Refusing to start with an unarchived removed-problem state." >&2
    exit 1
fi
current="$(</sys/fs/cgroup/memory.current)"
if (( current >= START_MAX_CURRENT )); then
    echo "Refusing to start with cgroup memory.current=$current (limit=$START_MAX_CURRENT)." >&2
    exit 1
fi

tmux new-session -d -s "$SESSION" "while [[ ! -e '$GATE' ]]; do sleep 0.1; done; cd '$REPO_ROOT' && echo '--- clean Solver v1 recovery from Step 0 ---' >> '$RUN_LOG' && bash scripts/resume_skillsp_baseline_solver_v1.sh >> '$RUN_LOG' 2>&1"
tmux new-session -d -s "$GUARD_SESSION" "cd '$REPO_ROOT' && bash scripts/watch_cgroup_memory.sh '$SESSION' '$GUARD_LOG'"
tmux has-session -t "=$GUARD_SESSION"
touch "$GATE"
trap - ERR

echo "Recovery training session: $SESSION"
echo "Recovery guard session: $GUARD_SESSION"
echo "Gate released only after guard confirmation: $GATE"
echo "Output: $OUTPUT_DIR"
