#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/home/jovyan1/skill-self-play-lookahead
RUNTIME=/home/jovyan1/skillsp-official-runtime
MODEL_ROOT=/home/jovyan1/models/Qwen3-4B-Instruct-2507
RESUME_SOURCE_ROOT="${SKILL_SP_RESUME_SOURCE_ROOT:-}"
resume_from_q1=0
reuse_solver_v1_pool=0
RUN_ROOT="${SKILL_SP_RUN_ROOT:-/home/jovyan1/skillsp-official-runs/qwen3-4b-logical-skillsp-paper-cagrad-3inv-v0-v5-20260908-r1}"
SESSION="${SKILL_SP_SESSION:-logical_skillsp_paper_cagrad_3inv_20260908_r1}"
GUARD_SESSION="${SESSION}_memory_guard"
STATUS_SESSION="${SESSION}_status_watcher"
MONITOR_SESSION="${SESSION}_logical_monitor"
RUN_LOG="$RUN_ROOT/run.log"
GUARD_LOG="$RUN_ROOT/memory_guard.log"
STATUS_PATH="$RUN_ROOT/status.json"
STATUS_LOG="$RUN_ROOT/status_watcher.log"
EXIT_CODE_PATH="$RUN_ROOT/exit_code"
START_MAX_WORKING_SET="${SKILL_SP_START_MAX_WORKING_SET_BYTES:-34359738368}"
START_MAX_ANON="${SKILL_SP_START_MAX_ANON_BYTES:-17179869184}"
GATE_DIR=$(mktemp -d /tmp/logical-cagrad-3inv-gate-XXXXXX)
GATE="$GATE_DIR/start"

cleanup_failed_launch() {
    tmux kill-session -t "=$SESSION" 2>/dev/null || true
    tmux kill-session -t "=$GUARD_SESSION" 2>/dev/null || true
    tmux kill-session -t "=$STATUS_SESSION" 2>/dev/null || true
    tmux kill-session -t "=$MONITOR_SESSION" 2>/dev/null || true
}
trap cleanup_failed_launch ERR

for required_path in "$MODEL_ROOT/config.json" "$MODEL_ROOT/tokenizer.json"; do
    if [[ ! -s "$required_path" ]]; then
        echo "Missing Qwen3-4B model file: $required_path" >&2
        exit 1
    fi
done
if [[ ! -x "$REPO_ROOT/scripts/run_logical_cagrad_3inv_paper_qwen3_4b.sh" ]]; then
    echo "Missing executable Logical run script." >&2
    exit 1
fi
for candidate in "$SESSION" "$GUARD_SESSION" "$STATUS_SESSION" "$MONITOR_SESSION"; do
    if tmux has-session -t "=$candidate" 2>/dev/null; then
        echo "Refusing to reuse active tmux session: $candidate" >&2
        exit 1
    fi
done
if [[ -e "$RUN_ROOT" ]]; then
    echo "Refusing to reuse existing run root: $RUN_ROOT" >&2
    exit 1
fi

if [[ -n "$RESUME_SOURCE_ROOT" ]]; then
    resume_q1_model="$RESUME_SOURCE_ROOT/Skill-SP/models/qwen3-4b-ins_skill_logical_questioner_v1"
    resume_v1_pool="$RESUME_SOURCE_ROOT/Skill-SP/generated_question/qwen3-4b-ins_skill_logical_solver_v1_filtered.json"
    resume_v1_dataset="$RESUME_SOURCE_ROOT/Skill-SP/datasets/qwen3-4b-ins_skill_logical_solver_v1"
    resume_skill_library="$RESUME_SOURCE_ROOT/Skill-SP/logical_skill_library/skills.json"
    for required_resume_path in "$resume_q1_model/global_step_3/actor/huggingface/model.safetensors" "$resume_v1_pool" "$resume_v1_dataset/dataset_dict.json" "$resume_skill_library"; do
        if [[ ! -s "$required_resume_path" ]]; then
            echo "Missing Q1 resume artifact: $required_resume_path" >&2
            exit 1
        fi
    done
    resume_from_q1=1
    reuse_solver_v1_pool=1
fi

active_gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' | sort -u || true)
if [[ -n "$active_gpu_pids" ]]; then
    echo "Refusing to start while GPU compute processes are active: $active_gpu_pids" >&2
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
if [[ "$resume_from_q1" == "1" ]]; then
    mkdir -p "$RUN_ROOT/Skill-SP/models" "$RUN_ROOT/Skill-SP/generated_question" "$RUN_ROOT/Skill-SP/datasets" "$RUN_ROOT/Skill-SP/logical_skill_library"
    ln -s "$resume_q1_model" "$RUN_ROOT/Skill-SP/models/qwen3-4b-ins_skill_logical_questioner_v1"
    ln -s "$resume_v1_pool" "$RUN_ROOT/Skill-SP/generated_question/qwen3-4b-ins_skill_logical_solver_v1_filtered.json"
    ln -s "$resume_v1_dataset" "$RUN_ROOT/Skill-SP/datasets/qwen3-4b-ins_skill_logical_solver_v1"
    cp -p "$resume_skill_library" "$RUN_ROOT/Skill-SP/logical_skill_library/skills.json"
fi
SOURCE_SNAPSHOT="$RUN_ROOT/source_snapshot"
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
find "$REPO_ROOT" -maxdepth 1 -type f -exec cp -p {} "$SOURCE_SNAPSHOT/" \;
git -C "$REPO_ROOT" rev-parse HEAD > "$RUN_ROOT/source_git_head.txt"
git -C "$REPO_ROOT" status --short > "$RUN_ROOT/source_git_status.txt"
sha256sum \
    "$SOURCE_SNAPSHOT/logical_reasoning/retention.py" \
    "$SOURCE_SNAPSHOT/scripts/logical_solver_train.sh" \
    "$SOURCE_SNAPSHOT/question_generate/logical_question_generate.py" \
    "$SOURCE_SNAPSHOT/scripts/check_logical_table2_protocol.py" \
    "$SOURCE_SNAPSHOT/scripts/run_logical_cagrad_3inv_paper_qwen3_4b.sh" \
    > "$RUN_ROOT/source_method_sha256.txt"

RUN_SCRIPT="$SOURCE_SNAPSHOT/scripts/run_logical_cagrad_3inv_paper_qwen3_4b.sh"
tmux new-session -d -s "$SESSION" \
    "while [[ ! -e '$GATE' ]]; do sleep 0.1; done; cd '$SOURCE_SNAPSHOT'; export SKILL_SP_OUTPUT_DIR='$RUN_ROOT'; export LOGICAL_SKILL_SP_RESUME_FROM_Q1='$resume_from_q1'; export LOGICAL_SKILL_SP_REUSE_SOLVER_V1_POOL='$reuse_solver_v1_pool'; exec bash '$RUNTIME/run_with_exit_status.sh' '$RUN_SCRIPT' '$RUN_LOG' '$EXIT_CODE_PATH'"
tmux new-session -d -s "$GUARD_SESSION" \
    "export SKILL_SP_MEMORY_GUARD_WORKING_SET_BYTES=118111600640; export SKILL_SP_MEMORY_GUARD_ANON_BYTES=103079215104; exec bash '$RUNTIME/watch_memory_safe.sh' '$SESSION' '$GUARD_LOG' '$RUN_ROOT'"
tmux new-session -d -s "$STATUS_SESSION" \
    "exec bash '$RUNTIME/watch_status.sh' '$SESSION' '$RUN_LOG' '$STATUS_PATH' '$STATUS_LOG' '$GUARD_LOG' '$EXIT_CODE_PATH'"
tmux new-session -d -s "$MONITOR_SESSION" \
    "exec bash '$SOURCE_SNAPSHOT/scripts/monitor_logical_run.sh' '$RUN_ROOT' '$SESSION' 604800 60"
tmux has-session -t "=$GUARD_SESSION"
tmux has-session -t "=$STATUS_SESSION"
tmux has-session -t "=$MONITOR_SESSION"
touch "$GATE"
trap - ERR

echo "training_session=$SESSION"
echo "guard_session=$GUARD_SESSION"
echo "status_session=$STATUS_SESSION"
echo "monitor_session=$MONITOR_SESSION"
echo "run_root=$RUN_ROOT"
echo "source_snapshot=$SOURCE_SNAPSHOT"
echo "resume_source_root=${RESUME_SOURCE_ROOT:-none}"
echo "method=official_logical_qwen3_4b_plus_solver_cagrad_and_256_protocol_grounding_representation_anchors"
