#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="${SKILL_SP_OUTPUT_DIR:-/home/jovyan1/skillsp-official-runs/qwen3-4b-skillsp-soft-worst-v0-v5-20260906-r1}"
SESSION="${SKILL_SP_SESSION:-skillsp_soft_worst_v0_v5_r1}"
GUARD_SESSION="${SESSION}_memory_guard"
STATUS_SESSION="${SESSION}_status_watcher"
REPO_ROOT=/home/jovyan1/skill-self-play-lookahead
RUNTIME=/home/jovyan1/skillsp-official-runtime
RUN_SCRIPT="$REPO_ROOT/scripts/run_skillsp_soft_worst_v0_v5.sh"
RUN_LOG="$RUN_ROOT/run.log"
GUARD_LOG="$RUN_ROOT/memory_guard.log"
STATUS_LOG="$RUN_ROOT/status_watcher.log"
STATUS_PATH="$RUN_ROOT/status.json"
EXIT_CODE_PATH="$RUN_ROOT/exit_code"
GATE_DIR=$(mktemp -d /tmp/skillsp-soft-worst-v0-v5-XXXXXX)
GATE="$GATE_DIR/start"

cleanup_failed_launch() {
    tmux kill-session -t "=$SESSION" 2>/dev/null || true
    tmux kill-session -t "=$GUARD_SESSION" 2>/dev/null || true
    tmux kill-session -t "=$STATUS_SESSION" 2>/dev/null || true
}
trap cleanup_failed_launch ERR

for session_name in "$SESSION" "$GUARD_SESSION" "$STATUS_SESSION"; do
    if tmux has-session -t "=$session_name" 2>/dev/null; then
        echo "Refusing to reuse active tmux session: $session_name" >&2
        exit 1
    fi
done
if [[ -e "$RUN_ROOT/Skill-SP" ]]; then
    echo "Refusing to reuse non-clean output: $RUN_ROOT" >&2
    exit 1
fi

mkdir -p "$RUN_ROOT"
: > "$RUN_LOG"
: > "$GUARD_LOG"
rm -f "$EXIT_CODE_PATH" "$STATUS_PATH"

# The gate lets all monitors attach before training starts.  The memory guard
# uses anonymous/working-set limits only; it deliberately ignores page cache.
tmux new-session -d -s "$SESSION" \
    "while [[ ! -e '$GATE' ]]; do sleep 0.1; done; export SKILL_SP_OUTPUT_DIR='$RUN_ROOT'; export VLLM_DEEP_GEMM_WARMUP=skip; exec bash '$RUNTIME/run_with_exit_status.sh' '$RUN_SCRIPT' '$RUN_LOG' '$EXIT_CODE_PATH'"
tmux new-session -d -s "$GUARD_SESSION" \
    "export SKILL_SP_MEMORY_GUARD_WORKING_SET_BYTES=118111600640; export SKILL_SP_MEMORY_GUARD_ANON_BYTES=103079215104; exec bash '$RUNTIME/watch_memory_safe.sh' '$SESSION' '$GUARD_LOG' '$RUN_ROOT'"
tmux new-session -d -s "$STATUS_SESSION" \
    "export SKILL_SP_STATUS_POLL_SECONDS=5; exec bash '$RUNTIME/watch_status.sh' '$SESSION' '$RUN_LOG' '$STATUS_PATH' '$STATUS_LOG' '$GUARD_LOG' '$EXIT_CODE_PATH'"

tmux has-session -t "=$GUARD_SESSION"
tmux has-session -t "=$STATUS_SESSION"
touch "$GATE"
trap - ERR

echo "Training session: $SESSION"
echo "Guard session: $GUARD_SESSION"
echo "Status session: $STATUS_SESSION"
echo "Run root: $RUN_ROOT"
echo "Method: original Skill-SP, Solver sampled-skill soft-worst selector only"
