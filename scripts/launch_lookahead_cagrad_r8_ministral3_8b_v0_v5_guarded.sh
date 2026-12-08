#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/home/jovyan1/skill-self-play-lookahead
RUNTIME=/home/jovyan1/skillsp-official-runtime
MODEL_ROOT=/home/jovyan1/models/Ministral-3-8B-Instruct-2512-BF16
RUN_ROOT="${SKILL_SP_RUN_ROOT:-/home/jovyan1/skillsp-official-runs/ministral3-8b-lookahead-cagrad-r8-clean-v0-v5-20260827-r1}"
SESSION="${SKILL_SP_SESSION:-ministral3_8b_lookahead_cagrad_r8_v0_v5_r1}"
GUARD_SESSION="${SESSION}_memory_guard"
STATUS_SESSION="${SESSION}_status_watcher"
RUN_SCRIPT="$REPO_ROOT/scripts/run_lookahead_cagrad_r8_ministral3_8b_v0_v5.sh"
RUN_LOG="$RUN_ROOT/run.log"
GUARD_LOG="$RUN_ROOT/memory_guard.log"
STATUS_PATH="$RUN_ROOT/status.json"
STATUS_LOG="$RUN_ROOT/status_watcher.log"
EXIT_CODE_PATH="$RUN_ROOT/exit_code"
START_MAX_WORKING_SET="${SKILL_SP_START_MAX_WORKING_SET_BYTES:-34359738368}"
START_MAX_ANON="${SKILL_SP_START_MAX_ANON_BYTES:-17179869184}"
GATE_DIR=$(mktemp -d /tmp/ministral3-8b-r8-v0-v5-gate-XXXXXX)
GATE="$GATE_DIR/start"

cleanup_failed_launch() {
    tmux kill-session -t "=$SESSION" 2>/dev/null || true
    tmux kill-session -t "=$GUARD_SESSION" 2>/dev/null || true
    tmux kill-session -t "=$STATUS_SESSION" 2>/dev/null || true
}
trap cleanup_failed_launch ERR

required_model_paths=(
    "$MODEL_ROOT/config.json"
    "$MODEL_ROOT/model.safetensors.index.json"
    "$MODEL_ROOT/model-00001-of-00004.safetensors"
    "$MODEL_ROOT/model-00002-of-00004.safetensors"
    "$MODEL_ROOT/model-00003-of-00004.safetensors"
    "$MODEL_ROOT/model-00004-of-00004.safetensors"
    "$MODEL_ROOT/tokenizer.json"
)
for required_path in "${required_model_paths[@]}"; do
    if [[ ! -s "$required_path" ]]; then
        echo "Missing Ministral model file: $required_path" >&2
        exit 1
    fi
done
if [[ ! -x "$RUN_SCRIPT" ]]; then
    echo "Missing executable run script: $RUN_SCRIPT" >&2
    exit 1
fi
if tmux has-session -t "=$SESSION" 2>/dev/null || tmux has-session -t "=$GUARD_SESSION" 2>/dev/null || tmux has-session -t "=$STATUS_SESSION" 2>/dev/null; then
    echo "Refusing to reuse an active Ministral r8 session." >&2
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
if (( anon >= START_MAX_ANON || working_set >= START_MAX_WORKING_SET )); then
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
echo "profile=r8_clean_lineage ministral3_8b_bf16 base_v0_to_solver_v5 full_eval_each_version"
echo "method=retention_8x32 cagrad_112x16 sample_frontier_0.8 exploration_fallback no_gain_rollback"
