#!/usr/bin/env bash
set -euo pipefail

# Clean, fully on-policy Skill-SP v0 -> v5 experiment.  Questioner training,
# data generation, admission, and evaluation are the source-snapshot Skill-SP
# procedures.  The only algorithmic change is the Solver's sampled-skill
# soft-worst gradient selector.

RUN_ROOT="${SKILL_SP_OUTPUT_DIR:?SKILL_SP_OUTPUT_DIR must be set}"
SOURCE_RUN=/home/jovyan1/skillsp-official-runs/qwen3-4b-skillsp-v1-solver-pcgrad-skills-20260905-r1
SRC_ROOT="$SOURCE_RUN/source_snapshot"
BASE_MODEL=/home/jovyan1/models/Qwen3-4B-Instruct-2507
STORAGE_PATH="$RUN_ROOT/Skill-SP"
MODEL_ABBR=qwen3-4b-ins

resume_from_q1="${SKILL_SP_RESUME_FROM_Q1:-0}"
if [[ "$resume_from_q1" != "0" && "$resume_from_q1" != "1" ]]; then
    echo "SKILL_SP_RESUME_FROM_Q1 must be 0 or 1, got: $resume_from_q1" >&2
    exit 1
fi

resume_from_solver_v1="${SKILL_SP_RESUME_FROM_SOLVER_V1:-0}"
if [[ "$resume_from_solver_v1" != "0" && "$resume_from_solver_v1" != "1" ]]; then
    echo "SKILL_SP_RESUME_FROM_SOLVER_V1 must be 0 or 1, got: $resume_from_solver_v1" >&2
    exit 1
fi
if [[ "$resume_from_q1" == "1" && "$resume_from_solver_v1" == "1" ]]; then
    echo "Choose at most one resume point: Q1 or Solver v1" >&2
    exit 1
fi

checkpoint_ready() {
    local checkpoint_path="$1"
    [[ -f "$checkpoint_path/config.json" ]] && compgen -G "$checkpoint_path/*.safetensors" > /dev/null
}

for required_path in \
    "$SRC_ROOT/examples/config.yaml" \
    "$SRC_ROOT/scripts/skill_questioner_train_penalty.sh" \
    "$SRC_ROOT/scripts/skill_solver_train.sh" \
    "$SRC_ROOT/benchmarks/API-Bank"; do
    if [[ ! -e "$required_path" ]]; then
        echo "Missing required full-lineage artifact: $required_path" >&2
        exit 1
    fi
done
if ! checkpoint_ready "$BASE_MODEL"; then
    echo "Base model is missing config.json or safetensors weights: $BASE_MODEL" >&2
    exit 1
fi

if [[ -e "$STORAGE_PATH" && "$resume_from_q1" != "1" && "$resume_from_solver_v1" != "1" ]]; then
    echo "Refusing to reuse non-clean output: $STORAGE_PATH" >&2
    exit 1
fi

mkdir -p \
    "$STORAGE_PATH/evaluation" \
    "$STORAGE_PATH/models" \
    "$STORAGE_PATH/datasets" \
    "$STORAGE_PATH/generated_question" \
    "$STORAGE_PATH/temp_results"

cd "$SRC_ROOT"
export PATH=/home/jovyan1/skill-self-play/.conda-env/bin:"$PATH"
export PYTHONPATH="$SRC_ROOT"
export STORAGE_PATH
export API_BANK_DATA_DIR="$SRC_ROOT/benchmarks/API-Bank"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# This must be set before every reward-service process imports vLLM.  Omitting
# it was the direct cause of the previous Q4 launch failure.
export VLLM_DEEP_GEMM_WARMUP=skip
export VLLM_DISABLE_COMPILE_CACHE=1

# Original Skill-SP data and training protocol.
export SKILL_SP_NUM_ITERATIONS=5
export SKILL_SP_PROGRESS_BARS=0
export SKILL_SP_CHECKPOINT_MODEL_ONLY=1
export SKILL_SP_CHECKPOINT_RANKS_PER_BATCH=1
export SKILL_SP_CHECKPOINT_DROP_FILE_CACHE=1
export SKILL_SP_ROLLOUT_SEED=1
export SKILL_SP_DYNAMIC_SAMPLING=1
export SKILL_SP_DYNAMIC_TARGET_GROUPS=128
export SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES="${SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES:-64}"
export SKILL_SP_DYNAMIC_REMOVE_ALL_WRONG=1
export SKILL_SP_SOLVER_DATASET_SIZE=8000
export SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD=4000
export SKILL_SP_EXPLORE_GENERATE_SAMPLES_PER_SHARD=4000
export SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS=10
export SKILL_SP_SOLVER_SKILL_DATA_RATIO=0.5
export SKILL_SP_SOLVER_EXPLORE_DATA_RATIO=0.5
export SKILL_SP_SOLVER_ROLLOUT_N=5
export SKILL_SP_SOLVER_MAX_STEPS=15
export SKILL_SP_QUESTIONER_MAX_STEPS=5
export SKILL_SP_RUN_INDUCTION=1
export SKILL_SP_REFINEMENT_ENABLED=0
export SKILL_SP_EXPLORE_QUESTIONER_MODEL_PATH="$BASE_MODEL"
export SKILL_SP_MAX_PROMPT_LENGTH=8192
export SKILL_SP_MAX_RESPONSE_LENGTH=8192
export SKILL_SP_GENERATE_MAX_TOKENS=8192
export SKILL_SP_EVALUATE_MAX_TOKENS=8192
export SKILL_SP_REWARD_MAX_TOKENS=8192
export SKILL_SP_BENCHMARK_MAX_TOKENS=8192
export SKILL_SP_MAX_NUM_BATCHED_TOKENS=16384

# The Questioner follows the original protocol.  The Solver receives exactly
# the previously validated sampled-skill soft-worst selector and no other
# proposed module (no router, retention, frontier gate, rollback, or Q-MOO).
QUESTIONER_EXTRA_ARGS="worker.rollout.deep_gemm_warmup=skip"
SOLVER_EXTRA_ARGS="worker.rollout.deep_gemm_warmup=skip worker.rollout.enable_chunked_prefill=true worker.rollout.enforce_eager=true worker.actor.use_torch_compile=false worker.ref.use_torch_compile=false worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false worker.ref.offload.offload_params=false worker.ref.fsdp.enable_cpu_offload=false worker.actor.enable_reward_pcgrad=true worker.actor.pcgrad_grouping=skill_id worker.actor.pcgrad_max_tasks=4 worker.actor.pcgrad_soft_worst_tau=10.0"

export SKILL_SP_ENABLED=1
skill_library_path=$(python3 -c 'import sys; from skill_library.library import ensure_skill_library; print(ensure_skill_library(sys.argv[1]))' "$STORAGE_PATH/skill_library/skills.json")
export SKILL_SP_LIBRARY_PATH="$skill_library_path"

echo "Self-play schedule: iterations=5 questioner_steps=5 solver_steps=15"
echo "Lineage: base Qwen3-4B-Instruct-2507 -> Q1/S1 -> Q2/S2 -> Q3/S3 -> Q4/S4 -> Q5/S5"
echo "Method: original Skill-SP except Solver sampled-skill soft-worst selector (k=4, tau=10.0)"
echo "Disabled by construction: lookahead retention frontier_gate rollback q_moo r8"
echo "DeepGEMM warmup: $VLLM_DEEP_GEMM_WARMUP"
python3 -m skill_library.library --path "$SKILL_SP_LIBRARY_PATH" --list

if [[ "$resume_from_solver_v1" == "1" ]]; then
    resumed_questioner="$STORAGE_PATH/models/${MODEL_ABBR}_questioner_v1/global_step_${SKILL_SP_QUESTIONER_MAX_STEPS}/actor/huggingface"
    resumed_solver="$STORAGE_PATH/models/${MODEL_ABBR}_solver_v1/global_step_${SKILL_SP_SOLVER_MAX_STEPS}/actor/huggingface"
    if ! checkpoint_ready "$resumed_questioner" || ! checkpoint_ready "$resumed_solver"; then
        echo "Cannot resume from Solver v1: completed Q1 or S1 checkpoint is missing" >&2
        exit 1
    fi
    echo "RESUME_FROM_SOLVER_V1: reusing completed Q1/S1 checkpoints; continuing at Q2."
    previous_solver="$resumed_solver"
    previous_questioner="$resumed_questioner"
    first_version_id=2
elif [[ "$resume_from_q1" == "1" ]]; then
    resumed_questioner="$STORAGE_PATH/models/${MODEL_ABBR}_questioner_v1/global_step_${SKILL_SP_QUESTIONER_MAX_STEPS}/actor/huggingface"
    if ! checkpoint_ready "$resumed_questioner"; then
        echo "Cannot resume: completed Q1 checkpoint is missing: $resumed_questioner" >&2
        exit 1
    fi
    echo "RESUME_FROM_Q1: reusing completed Questioner v1; Solver v1 will restart from base."
    previous_solver="$BASE_MODEL"
    previous_questioner="$resumed_questioner"
    first_version_id=1
else
    echo "Running base model evaluation before clean self-play"
    bash evaluation/evaluate.bash "$BASE_MODEL" "$SKILL_SP_BENCHMARK_MAX_TOKENS"
    previous_solver="$BASE_MODEL"
    previous_questioner="$BASE_MODEL"
    first_version_id=1
fi
for version_id in $(seq "$first_version_id" 5); do
    current_iteration=$((version_id - 1))
    questioner_name="${MODEL_ABBR}_questioner_v${version_id}"
    solver_name="${MODEL_ABBR}_solver_v${version_id}"

    if [[ "$resume_from_q1" == "1" && "$version_id" -eq 1 ]]; then
        echo "ROUND_REUSE version=1 stage=questioner checkpoint=$previous_questioner"
    else
    echo "ROUND_START version=${version_id} stage=questioner iteration=${current_iteration}"
    SKILL_SP_TRAINER_EXTRA_ARGS="$QUESTIONER_EXTRA_ARGS" \
        bash scripts/skill_questioner_train_penalty.sh \
        "$previous_solver" \
        "$previous_questioner" \
        "$questioner_name" \
        "$current_iteration" \
        "$SKILL_SP_MAX_PROMPT_LENGTH" \
        "$SKILL_SP_MAX_RESPONSE_LENGTH" \
        "$SKILL_SP_REWARD_MAX_TOKENS" \
        "$SKILL_SP_MAX_NUM_BATCHED_TOKENS"
    fi

    current_questioner="$STORAGE_PATH/models/$questioner_name/global_step_${SKILL_SP_QUESTIONER_MAX_STEPS}/actor/huggingface"
    if ! checkpoint_ready "$current_questioner"; then
        echo "Questioner checkpoint missing after successful command: $current_questioner" >&2
        exit 1
    fi

    echo "ROUND_START version=${version_id} stage=solver iteration=${current_iteration}"
    SKILL_SP_TRAINER_EXTRA_ARGS="$SOLVER_EXTRA_ARGS" \
        bash scripts/skill_solver_train.sh \
        "$previous_solver" \
        "$current_questioner" \
        "$solver_name" \
        "$current_iteration" \
        "$BASE_MODEL" \
        "$SKILL_SP_MAX_PROMPT_LENGTH" \
        "$SKILL_SP_MAX_RESPONSE_LENGTH" \
        "$SKILL_SP_GENERATE_MAX_TOKENS" \
        "$SKILL_SP_EVALUATE_MAX_TOKENS" \
        "$SKILL_SP_MAX_NUM_BATCHED_TOKENS"

    current_solver="$STORAGE_PATH/models/$solver_name/global_step_${SKILL_SP_SOLVER_MAX_STEPS}/actor/huggingface"
    if ! checkpoint_ready "$current_solver"; then
        echo "Solver checkpoint missing after successful command: $current_solver" >&2
        exit 1
    fi
    echo "ROUND_COMPLETE version=${version_id}"

    previous_solver="$current_solver"
    previous_questioner="$current_questioner"
done

echo "SOFT_WORST_SKILLSP_V0_V5_COMPLETE"
