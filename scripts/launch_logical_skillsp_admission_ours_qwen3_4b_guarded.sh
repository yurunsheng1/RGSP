#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/home/jovyan1/skill-self-play-lookahead
RUNTIME=/home/jovyan1/skillsp-official-runtime
MODEL_ROOT=/home/jovyan1/models/Qwen3-4B-Instruct-2507
RUN_ROOT="${SKILL_SP_RUN_ROOT:-/home/jovyan1/skillsp-official-runs/qwen3-4b-logical-skillsp-admission-ours-20260830-pilot}"
SESSION="${SKILL_SP_SESSION:-qwen3_4b_logical_skillsp_admission_ours_pilot}"
GUARD_SESSION="${SESSION}_memory_guard"
STATUS_SESSION="${SESSION}_status_watcher"
RUN_SCRIPT="$REPO_ROOT/scripts/run_logical_skillsp_admission_ours_qwen3_4b.sh"
RUN_LOG="$RUN_ROOT/run.log"
GUARD_LOG="$RUN_ROOT/memory_guard.log"
STATUS_PATH="$RUN_ROOT/status.json"
STATUS_LOG="$RUN_ROOT/status_watcher.log"
EXIT_CODE_PATH="$RUN_ROOT/exit_code"
GATE_DIR=$(mktemp -d /tmp/logical-skillsp-admission-gate-XXXXXX)
GATE="$GATE_DIR/start"

cleanup_failed_launch() {
    tmux kill-session -t "=$SESSION" 2>/dev/null || true
    tmux kill-session -t "=$GUARD_SESSION" 2>/dev/null || true
    tmux kill-session -t "=$STATUS_SESSION" 2>/dev/null || true
}
trap cleanup_failed_launch ERR

for required_path in "$MODEL_ROOT/config.json" "$MODEL_ROOT/tokenizer.json"; do
    if [[ ! -s "$required_path" ]]; then
        echo "Missing Qwen3-4B model file: $required_path" >&2
        exit 1
    fi
done
if [[ ! -x "$RUN_SCRIPT" ]]; then
    echo "Missing executable run script: $RUN_SCRIPT" >&2
    exit 1
fi
if tmux has-session -t "=$SESSION" 2>/dev/null || tmux has-session -t "=$GUARD_SESSION" 2>/dev/null || tmux has-session -t "=$STATUS_SESSION" 2>/dev/null; then
    echo "Refusing to reuse an active logical tmux session." >&2
    exit 1
fi
if [[ -e "$RUN_ROOT/Skill-SP" || -e "$RUN_LOG" || -e "$STATUS_PATH" ]]; then
    echo "Refusing to reuse non-empty run root: $RUN_ROOT" >&2
    exit 1
fi

current=$(< /sys/fs/cgroup/memory.current)
read -r anon inactive_file active_file shmem < <(
    awk '$1 == "anon" {anon=$2} $1 == "inactive_file" {inactive_file=$2} $1 == "active_file" {active_file=$2} $1 == "shmem" {shmem=$2} END {printf "%s %s %s %s\n", anon+0, inactive_file+0, active_file+0, shmem+0}' /sys/fs/cgroup/memory.stat
)
working_set=$((current - inactive_file - active_file))
(( working_set < 0 )) && working_set=0
if (( anon >= 17179869184 || working_set >= 34359738368 )); then
    echo "Refusing to start with anon=$anon working_set=$working_set current=$current" >&2
    exit 1
fi

mkdir -p "$RUN_ROOT"
tmux new-session -d -s "$SESSION" \
    "while [[ ! -e '$GATE' ]]; do sleep 0.1; done; cd '$REPO_ROOT'; export SKILL_SP_OUTPUT_DIR='$RUN_ROOT'; export SKILL_SP_MEMORY_GUARD_WORKING_SET_BYTES=118111600640; export SKILL_SP_MEMORY_GUARD_ANON_BYTES=103079215104; exec bash '$RUNTIME/run_with_exit_status.sh' '$RUN_SCRIPT' '$RUN_LOG' '$EXIT_CODE_PATH'"
tmux new-session -d -s "$GUARD_SESSION" \
    "export SKILL_SP_MEMORY_GUARD_WORKING_SET_BYTES=118111600640; export SKILL_SP_MEMORY_GUARD_ANON_BYTES=103079215104; exec bash '$RUNTIME/watch_memory_safe.sh' '$SESSION' '$GUARD_LOG' '$RUN_ROOT'"
tmux new-session -d -s "$STATUS_SESSION" \
    "exec bash '$RUNTIME/watch_status.sh' '$SESSION' '$RUN_LOG' '$STATUS_PATH' '$STATUS_LOG' '$GUARD_LOG' '$EXIT_CODE_PATH'"
tmux has-session -t "=$GUARD_SESSION"
tmux has-session -t "=$STATUS_SESSION"
touch "$GATE"
trap - ERR

echo "training_session=$SESSION"
echo "guard_session=$GUARD_SESSION"
echo "status_session=$STATUS_SESSION"
echo "run_root=$RUN_ROOT"
echo "method=skillsp_admission_exact_quota_retention_cagrad_size_gate_no_rollback"
