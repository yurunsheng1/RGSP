#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/jovyan1/skill-self-play-lookahead"
OUTPUT_DIR="${REPO_ROOT}/outputs/qwen3-4b-hybrid-lookahead-formal-fullstate-20260819"
STORAGE_PATH="${OUTPUT_DIR}/Skill-SP"
BASE_MODEL="/home/jovyan1/models/Qwen3-4B-Instruct-2507"
SOLVER_V1="${STORAGE_PATH}/models/qwen3-4b-ins_solver_v1/global_step_15/actor/huggingface"
QUESTIONER_V2="${STORAGE_PATH}/models/qwen3-4b-ins_questioner_v2/global_step_5/actor/huggingface"
SOLVER_V2_DIR="${STORAGE_PATH}/models/qwen3-4b-ins_solver_v2"
continue_at_iteration=${SKILL_SP_CONTINUE_AT_ITERATION:-2}

cd "$REPO_ROOT"
source "$REPO_ROOT/activate_env.sh"

export STORAGE_PATH
export SKILL_SP_OUTPUT_DIR="$OUTPUT_DIR"
export SKILL_SP_MODEL_ROOT="/home/jovyan1/models"
export API_BANK_DATA_DIR="$REPO_ROOT/benchmarks/API-Bank"
export WANDB_MODE=offline
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
export VLLM_DEEP_GEMM_WARMUP=skip

export SKILL_SP_PAPER_PROTOCOL=1
export SKILL_SP_VALIDATORS_ENABLED=1
export SKILL_SP_REFINEMENT_ENABLED=1
export SKILL_SP_REFINEMENT_APPLY=1
export SKILL_SP_QUESTIONER_DENSE_REWARD=0

export SKILL_SP_ROUTER_MODE=lookahead
export SKILL_SP_ROUTER_STATE_PATH="${STORAGE_PATH}/skill_library/router_state.json"
export SKILL_SP_LIBRARY_PATH="${STORAGE_PATH}/skill_library/skills.json"
export SKILL_SP_ROUTER_ETA=2.0
export SKILL_SP_ROUTER_UTILITY_CLIP=0.5
export SKILL_SP_ROUTER_MIN_PROBABILITY=0.005
export SKILL_SP_ROUTER_HEURISTIC_MIX=0.25
export SKILL_SP_LOOKAHEAD_PRIOR_STRENGTH=2.0
export SKILL_SP_USE_QUALITY=1
export SKILL_SP_USE_EXPLORATION=1
export SKILL_SP_USE_DECAY=0

export SKILL_SP_NUM_ITERATIONS=5
export SKILL_SP_QUESTIONER_MAX_STEPS=5
export SKILL_SP_SOLVER_MAX_STEPS=15
export SKILL_SP_MAX_PROMPT_LENGTH=8192
export SKILL_SP_MAX_RESPONSE_LENGTH=8192
export SKILL_SP_GENERATE_MAX_TOKENS=8192
export SKILL_SP_EVALUATE_MAX_TOKENS=8192
export SKILL_SP_REWARD_MAX_TOKENS=8192
export SKILL_SP_BENCHMARK_MAX_TOKENS=8192
export SKILL_SP_MAX_NUM_BATCHED_TOKENS=16384
export SKILL_SP_QUESTIONER_MAX_RESPONSE_LENGTH=8192
export SKILL_SP_QUESTIONER_MAX_NUM_BATCHED_TOKENS=16384

export SKILL_SP_QUESTIONER_N_GPUS_PER_NODE=4
export SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE=128
export SKILL_SP_QUESTIONER_ROLLOUT_BATCH_SIZE=512
export SKILL_SP_QUESTIONER_ROLLOUT_N=4

export SKILL_SP_DYNAMIC_TARGET_GROUPS=128
export SKILL_SP_SOLVER_DATASET_SIZE=8000
export SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD=4000
export SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS=10
export SKILL_SP_SOLVER_SKILL_DATA_RATIO=0.5
export SKILL_SP_SOLVER_EXPLORE_DATA_RATIO=0.5
export SKILL_SP_SOLVER_SAVE_FREQ=5
export SKILL_SP_SOLVER_SAVE_LIMIT=1
export SKILL_SP_SOLVER_ROLLOUT_N=5
export SKILL_SP_SOLVER_PROBE_SAMPLES=10
export SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE=128

# Keep full optimizer state, but serialize one rank at a time and evict each
# completed shard from the cgroup page cache before the next rank writes.
export SKILL_SP_CHECKPOINT_MODEL_ONLY=0
export SKILL_SP_CHECKPOINT_RANKS_PER_BATCH=1
export SKILL_SP_CHECKPOINT_DROP_FILE_CACHE=1
export SKILL_SP_CHECKPOINT_OPTIMIZER_CPU_OFFLOAD=0

export SKILL_SP_LOOKAHEAD_PROBES_PER_SKILL=20
export SKILL_SP_LOOKAHEAD_NUM_SAMPLES=10
export SKILL_SP_LOOKAHEAD_NUM_SHARDS=2
export SKILL_SP_LOOKAHEAD_HOLDOUT=1

export SKILL_SP_EXPLORE_QUESTIONER_MODEL_PATH="$BASE_MODEL"
export SKILL_SP_SOLVER_REMOVED_PATH="${STORAGE_PATH}/generated_question/skill_solver_removed_problems.jsonl"
export SKILL_SP_SOLVER_POOL_PATH="${STORAGE_PATH}/generated_question/skill_solver_training_pool.json"
export SKILL_SP_SKILL_SOLVER_POOL_PATH="${STORAGE_PATH}/generated_question/skill_solver_skill_pool.json"
export SKILL_SP_EXPLORE_SOLVER_POOL_PATH="${STORAGE_PATH}/generated_question/skill_solver_explore_pool.json"
export SKILL_SP_TRAINER_EXTRA_ARGS="worker.rollout.deep_gemm_warmup=skip worker.rollout.enable_chunked_prefill=true worker.rollout.enforce_eager=true worker.actor.use_torch_compile=false worker.ref.use_torch_compile=false worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false worker.ref.offload.offload_params=false worker.ref.fsdp.enable_cpu_offload=false"

if ! [[ "$continue_at_iteration" =~ ^[2-5]$ ]]; then
    echo "SKILL_SP_CONTINUE_AT_ITERATION must be an integer from 2 through 5, got: $continue_at_iteration" >&2
    exit 1
fi

if [[ "$continue_at_iteration" -eq 2 ]]; then
required_paths=(
    "${SOLVER_V1}/model.safetensors"
    "${QUESTIONER_V2}/model.safetensors"
    "${STORAGE_PATH}/datasets/qwen3-4b-ins_solver_v2/train/state.json"
    "${STORAGE_PATH}/generated_question/qwen3-4b-ins_solver_v2_verified.json"
    "${STORAGE_PATH}/generated_question/qwen3-4b-ins_solver_v2_skill_verified.json"
    "${STORAGE_PATH}/generated_question/qwen3-4b-ins_solver_v2_explore_verified.json"
    "${STORAGE_PATH}/generated_question/skill_solver_training_pool.json"
    "${STORAGE_PATH}/generated_question/qwen3-4b-ins_solver_v2_lookahead_manifest.json"
    "${STORAGE_PATH}/generated_question/qwen3-4b-ins_solver_v2_lookahead_probe_0.json"
    "${STORAGE_PATH}/generated_question/qwen3-4b-ins_solver_v2_lookahead_probe_1.json"
)
for required_path in "${required_paths[@]}"; do
    if [[ ! -s "$required_path" ]]; then
        echo "Refusing clean restart; required input is missing: $required_path" >&2
        exit 1
    fi
done
if compgen -G "${SOLVER_V2_DIR}/global_step_*" >/dev/null; then
    echo "Refusing clean restart while Solver v2 checkpoint directories exist in $SOLVER_V2_DIR" >&2
    exit 1
fi


echo "Cleanly restarting Solver v2 from Solver v1 weights and the preserved 8000-row v2 dataset."
export SKILL_SP_REUSE_PREPARED_SOLVER_DATA=1
unset SKILL_SP_SOLVER_LOAD_CHECKPOINT_PATH SKILL_SP_ALLOW_INCOMPLETE_SOLVER_DATASET
bash scripts/skill_solver_train.sh \
    "$SOLVER_V1" \
    "$QUESTIONER_V2" \
    qwen3-4b-ins_solver_v2 \
    1 \
    "$BASE_MODEL" \
    8192 8192 8192 8192 16384 \
    "$BASE_MODEL"

unset SKILL_SP_REUSE_PREPARED_SOLVER_DATA SKILL_SP_SOLVER_LOAD_CHECKPOINT_PATH
questioner_start_iteration=3
else
    previous_iteration=$((continue_at_iteration - 1))
    previous_solver="${STORAGE_PATH}/models/qwen3-4b-ins_solver_v${previous_iteration}/global_step_15/actor/huggingface/model.safetensors"
    previous_questioner="${STORAGE_PATH}/models/qwen3-4b-ins_questioner_v${previous_iteration}/global_step_5/actor/huggingface/model.safetensors"
    current_questioner_dir="${STORAGE_PATH}/models/qwen3-4b-ins_questioner_v${continue_at_iteration}"
    for required_path in "$previous_solver" "$previous_questioner"; do
        if [[ ! -s "$required_path" ]]; then
            echo "Refusing continuation; required complete model is missing: $required_path" >&2
            exit 1
        fi
    done
    if compgen -G "${current_questioner_dir}/global_step_*" >/dev/null; then
        echo "Refusing clean Questioner continuation while checkpoint directories exist in $current_questioner_dir" >&2
        exit 1
    fi
    unset SKILL_SP_REUSE_PREPARED_SOLVER_DATA SKILL_SP_SOLVER_LOAD_CHECKPOINT_PATH
    questioner_start_iteration="$continue_at_iteration"
    echo "Continuing from Questioner v${questioner_start_iteration}; completed earlier iterations will not be rerun."
fi

for ((iteration = questioner_start_iteration; iteration <= SKILL_SP_NUM_ITERATIONS; iteration++)); do
    previous=$((iteration - 1))
    bash scripts/skill_questioner_train_penalty.sh \
        "${STORAGE_PATH}/models/qwen3-4b-ins_solver_v${previous}/global_step_15/actor/huggingface" \
        "${STORAGE_PATH}/models/qwen3-4b-ins_questioner_v${previous}/global_step_5/actor/huggingface" \
        "qwen3-4b-ins_questioner_v${iteration}" \
        "$previous" \
        8192 8192 8192 16384

    bash scripts/skill_solver_train.sh \
        "${STORAGE_PATH}/models/qwen3-4b-ins_solver_v${previous}/global_step_15/actor/huggingface" \
        "${STORAGE_PATH}/models/qwen3-4b-ins_questioner_v${iteration}/global_step_5/actor/huggingface" \
        "qwen3-4b-ins_solver_v${iteration}" \
        "$previous" \
        "$BASE_MODEL" \
        8192 8192 8192 8192 16384 \
        "$BASE_MODEL"
done
