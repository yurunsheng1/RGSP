#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/home/jovyan1/skill-self-play-lookahead
RUNTIME=/home/jovyan1/skillsp-official-runtime
RUN_ROOT=/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-cagrad-predictive-v0-v3-20260831-r1
SESSION=lookahead_cagrad_predictive_v0_v3_r1_resume1
GUARD_SESSION="${SESSION}_memory_guard"
STATUS_SESSION="${SESSION}_status_watcher"
RUN_LOG="$RUN_ROOT/resume1.log"
GUARD_LOG="$RUN_ROOT/resume1_memory_guard.log"
STATUS_PATH="$RUN_ROOT/resume1_status.json"
STATUS_LOG="$RUN_ROOT/resume1_status_watcher.log"
EXIT_CODE_PATH="$RUN_ROOT/resume1_exit_code"
SOURCE_SNAPSHOT="$RUN_ROOT/source_snapshot_resume1"
START_MAX_WORKING_SET="${SKILL_SP_START_MAX_WORKING_SET_BYTES:-34359738368}"
START_MAX_ANON="${SKILL_SP_START_MAX_ANON_BYTES:-17179869184}"
GATE_DIR=$(mktemp -d /tmp/lookahead-cagrad-predictive-resume-gate-XXXXXX)
GATE="$GATE_DIR/start"

cleanup_failed_launch() {
    tmux kill-session -t "=$SESSION" 2>/dev/null || true
    tmux kill-session -t "=$GUARD_SESSION" 2>/dev/null || true
    tmux kill-session -t "=$STATUS_SESSION" 2>/dev/null || true
}
trap cleanup_failed_launch ERR

if [[ ! -d "$RUN_ROOT/Skill-SP" ]]; then
    echo "Missing failed-run artifacts: $RUN_ROOT/Skill-SP" >&2
    exit 1
fi
for required_path in \
    "$RUN_ROOT/Skill-SP/models/qwen3-4b-ins_questioner_v1/global_step_5/actor/huggingface/model.safetensors" \
    "$RUN_ROOT/Skill-SP/generated_question/qwen3-4b-ins_solver_v1_verified.json" \
    "$RUN_ROOT/Skill-SP/generated_question/qwen3-4b-ins_solver_v1_skill_verified.json" \
    "$RUN_ROOT/Skill-SP/generated_question/qwen3-4b-ins_solver_v1_explore_verified.json" \
    "$RUN_ROOT/Skill-SP/generated_question/skill_solver_training_pool.json" \
    "$RUN_ROOT/Skill-SP/datasets/qwen3-4b-ins_solver_v1/train"; do
    if [[ ! -e "$required_path" ]]; then
        echo "Prepared Solver-v1 resume artifact is missing: $required_path" >&2
        exit 1
    fi
done
if [[ -e "$RUN_ROOT/Skill-SP/models/qwen3-4b-ins_solver_v1_predictive_shadow" ]]; then
    echo "Refusing resume with a partial or pre-existing shadow directory." >&2
    exit 1
fi
if tmux has-session -t "=$SESSION" 2>/dev/null || tmux has-session -t "=$GUARD_SESSION" 2>/dev/null || tmux has-session -t "=$STATUS_SESSION" 2>/dev/null; then
    echo "Refusing to reuse an active resume tmux session." >&2
    exit 1
fi
for fresh_path in "$SOURCE_SNAPSHOT" "$RUN_LOG" "$GUARD_LOG" "$STATUS_PATH" "$STATUS_LOG" "$EXIT_CODE_PATH"; do
    if [[ -e "$fresh_path" ]]; then
        echo "Refusing to overwrite resume artifact: $fresh_path" >&2
        exit 1
    fi
done

current=$(< /sys/fs/cgroup/memory.current)
read -r anon inactive_file active_file shmem < <(
    awk '$1 == "anon" {anon=$2} $1 == "inactive_file" {inactive_file=$2} $1 == "active_file" {active_file=$2} $1 == "shmem" {shmem=$2} END {printf "%s %s %s %s\n", anon+0, inactive_file+0, active_file+0, shmem+0}' /sys/fs/cgroup/memory.stat
)
working_set=$((current - inactive_file - active_file))
(( working_set < 0 )) && working_set=0
if (( anon >= START_MAX_ANON || working_set >= START_MAX_WORKING_SET )); then
    echo "Refusing to resume with anon=$anon working_set=$working_set current=$current" >&2
    exit 1
fi

mkdir -p "$SOURCE_SNAPSHOT"
cp -a \
    "$REPO_ROOT/assets" \
    "$REPO_ROOT/benchmarks" \
    "$REPO_ROOT/docs" \
    "$REPO_ROOT/evaluation" \
    "$REPO_ROOT/examples" \
    "$REPO_ROOT/logical_reasoning" \
    "$REPO_ROOT/question_evaluate" \
    "$REPO_ROOT/question_generate" \
    "$REPO_ROOT/scripts" \
    "$REPO_ROOT/skill_library" \
    "$REPO_ROOT/tests" \
    "$REPO_ROOT/tool_call" \
    "$REPO_ROOT/utils" \
    "$REPO_ROOT/verl" \
    "$REPO_ROOT/vllm_service_init" \
    "$SOURCE_SNAPSHOT/"
find "$REPO_ROOT" -maxdepth 1 -type f ! -name .git -exec cp -p {} "$SOURCE_SNAPSHOT/" \;
git -C "$REPO_ROOT" rev-parse HEAD > "$RUN_ROOT/resume1_source_git_head.txt"
git -C "$REPO_ROOT" status --short > "$RUN_ROOT/resume1_source_git_status.txt"
RUN_SCRIPT="$SOURCE_SNAPSHOT/scripts/run_lookahead_cagrad_predictive_v0_v3.sh"

tmux new-session -d -s "$SESSION" \
    "while [[ ! -e '$GATE' ]]; do sleep 0.1; done; cd '$SOURCE_SNAPSHOT'; export SKILL_SP_OUTPUT_DIR='$RUN_ROOT'; export SKILL_SP_RESUME_FROM_SOLVER_V1=1; export SKILL_SP_LOCAL_LOCK_DIR='/tmp/lookahead-cagrad-predictive-v0-v3-resume1-locks'; export SKILL_SP_MEMORY_GUARD_WORKING_SET_BYTES=118111600640; export SKILL_SP_MEMORY_GUARD_ANON_BYTES=103079215104; exec bash '$RUNTIME/run_with_exit_status.sh' '$RUN_SCRIPT' '$RUN_LOG' '$EXIT_CODE_PATH'"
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
echo "resume=prepared Solver-v1 data after pre-shadow configuration failure"
