#!/usr/bin/env bash
set -euo pipefail

# Continue a fresh Lookahead-Lite run from the released r3 Q1/Solver-v1
# model-only artifacts.  The seed models are read-only; all Q2+ artifacts are
# written to SKILL_SP_OUTPUT_DIR.
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/activate_env.sh"

BASE_MODEL="${QWEN3_4B_MODEL_PATH:-/home/jovyan1/models/Qwen3-4B-Instruct-2507}"
SEED_ROOT="${SKILL_SP_OFFICIAL_V1_ROOT:-/home/jovyan1/skillsp-official-runs/qwen3-4b-skillsp-official-bb693c8-20260821-r3/Skill-SP}"
OUTPUT_DIR="${SKILL_SP_OUTPUT_DIR:?SKILL_SP_OUTPUT_DIR must be set by the guarded launcher}"
STORAGE_PATH="${STORAGE_PATH:-$OUTPUT_DIR/Skill-SP}"
SEED_Q1="$SEED_ROOT/models/qwen3-4b-ins_questioner_v1/global_step_5/actor/huggingface"
SEED_S1="$SEED_ROOT/models/qwen3-4b-ins_solver_v1/global_step_15/actor/huggingface"
SEED_LIBRARY="$SEED_ROOT/skill_library/skills.json"

for required_path in "$BASE_MODEL/config.json" "$SEED_Q1/config.json" "$SEED_Q1/model.safetensors" "$SEED_S1/config.json" "$SEED_S1/model.safetensors" "$SEED_LIBRARY"; do
    if [[ ! -s "$required_path" ]]; then
        echo "Missing required inherited-v1 artifact: $required_path" >&2
        exit 1
    fi
done

if [[ -e "$STORAGE_PATH" ]]; then
    echo "Refusing to reuse non-empty continuation storage: $STORAGE_PATH" >&2
    exit 1
fi
mkdir -p "$STORAGE_PATH/skill_library" "$STORAGE_PATH/models" "$STORAGE_PATH/generated_question"
cp -p "$SEED_LIBRARY" "$STORAGE_PATH/skill_library/skills.json"
if [[ -s "$SEED_ROOT/skill_library/retired_skills.jsonl" ]]; then
    cp -p "$SEED_ROOT/skill_library/retired_skills.jsonl" "$STORAGE_PATH/skill_library/retired_skills.jsonl"
fi

export SKILL_SP_OUTPUT_DIR="$OUTPUT_DIR"
export STORAGE_PATH
export SKILL_SP_MODEL_ROOT="${SKILL_SP_MODEL_ROOT:-/home/jovyan1/models}"
export API_BANK_DATA_DIR="${API_BANK_DATA_DIR:-$REPO_ROOT/benchmarks/API-Bank}"
export SKILL_SP_LIBRARY_PATH="$STORAGE_PATH/skill_library/skills.json"
export SKILL_SP_ROUTER_STATE_PATH="$STORAGE_PATH/skill_library/router_state.json"
export SKILL_SP_EXPLORE_QUESTIONER_MODEL_PATH="$BASE_MODEL"
export WANDB_MODE="${WANDB_MODE:-offline}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION="${RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION:-0.03}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

export SKILL_SP_PAPER_PROTOCOL="${SKILL_SP_PAPER_PROTOCOL:-1}"
export SKILL_SP_VALIDATORS_ENABLED="${SKILL_SP_VALIDATORS_ENABLED:-1}"
export SKILL_SP_REFINEMENT_ENABLED="${SKILL_SP_REFINEMENT_ENABLED:-1}"
export SKILL_SP_REFINEMENT_APPLY="${SKILL_SP_REFINEMENT_APPLY:-1}"
export SKILL_SP_ROUTER_MODE="${SKILL_SP_ROUTER_MODE:-lookahead}"
export SKILL_SP_ROUTER_ETA="${SKILL_SP_ROUTER_ETA:-0.5}"
export SKILL_SP_ROUTER_UTILITY_CLIP="${SKILL_SP_ROUTER_UTILITY_CLIP:-0.4}"
export SKILL_SP_ROUTER_MIN_PROBABILITY="${SKILL_SP_ROUTER_MIN_PROBABILITY:-0.005}"
export SKILL_SP_ROUTER_HEURISTIC_MIX="${SKILL_SP_ROUTER_HEURISTIC_MIX:-0.25}"
export SKILL_SP_USE_QUALITY="${SKILL_SP_USE_QUALITY:-1}"
export SKILL_SP_USE_EXPLORATION="${SKILL_SP_USE_EXPLORATION:-1}"
export SKILL_SP_USE_DECAY="${SKILL_SP_USE_DECAY:-0}"
export SKILL_SP_LOOKAHEAD_PROBES_PER_SKILL="${SKILL_SP_LOOKAHEAD_PROBES_PER_SKILL:-5}"
export SKILL_SP_LOOKAHEAD_NUM_SAMPLES="${SKILL_SP_LOOKAHEAD_NUM_SAMPLES:-10}"
export SKILL_SP_LOOKAHEAD_NUM_SHARDS="${SKILL_SP_LOOKAHEAD_NUM_SHARDS:-2}"
export SKILL_SP_LOOKAHEAD_HOLDOUT="${SKILL_SP_LOOKAHEAD_HOLDOUT:-1}"
export SKILL_SP_LOOKAHEAD_PRIOR_STRENGTH="${SKILL_SP_LOOKAHEAD_PRIOR_STRENGTH:-2.0}"
export SKILL_SP_LOOKAHEAD_MAX_SKILLS="${SKILL_SP_LOOKAHEAD_MAX_SKILLS:-10}"
export SKILL_SP_LOOKAHEAD_SEMANTIC_GATE="${SKILL_SP_LOOKAHEAD_SEMANTIC_GATE:-conservative}"

export SKILL_SP_MAX_PROMPT_LENGTH="${SKILL_SP_MAX_PROMPT_LENGTH:-8192}"
export SKILL_SP_MAX_RESPONSE_LENGTH="${SKILL_SP_MAX_RESPONSE_LENGTH:-8192}"
export SKILL_SP_GENERATE_MAX_TOKENS="${SKILL_SP_GENERATE_MAX_TOKENS:-8192}"
export SKILL_SP_EVALUATE_MAX_TOKENS="${SKILL_SP_EVALUATE_MAX_TOKENS:-8192}"
export SKILL_SP_REWARD_MAX_TOKENS="${SKILL_SP_REWARD_MAX_TOKENS:-8192}"
export SKILL_SP_BENCHMARK_MAX_TOKENS="${SKILL_SP_BENCHMARK_MAX_TOKENS:-8192}"
# Resource-safe execution: chunk the same max-length requests with the required full context budget.
# This keeps the required prompt plus response budget.
export SKILL_SP_MAX_NUM_BATCHED_TOKENS="${SKILL_SP_MAX_NUM_BATCHED_TOKENS:-16384}"
export SKILL_SP_QUESTIONER_MAX_RESPONSE_LENGTH="${SKILL_SP_QUESTIONER_MAX_RESPONSE_LENGTH:-8192}"
export SKILL_SP_QUESTIONER_MAX_NUM_BATCHED_TOKENS="${SKILL_SP_QUESTIONER_MAX_NUM_BATCHED_TOKENS:-16384}"

export SKILL_SP_QUESTIONER_N_GPUS_PER_NODE="${SKILL_SP_QUESTIONER_N_GPUS_PER_NODE:-4}"
export SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE="${SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE:-128}"
export SKILL_SP_QUESTIONER_ROLLOUT_BATCH_SIZE="${SKILL_SP_QUESTIONER_ROLLOUT_BATCH_SIZE:-512}"
export SKILL_SP_QUESTIONER_ROLLOUT_N="${SKILL_SP_QUESTIONER_ROLLOUT_N:-4}"
export SKILL_SP_QUESTIONER_MAX_STEPS="${SKILL_SP_QUESTIONER_MAX_STEPS:-5}"
export SKILL_SP_DYNAMIC_TARGET_GROUPS="${SKILL_SP_DYNAMIC_TARGET_GROUPS:-128}"
export SKILL_SP_SOLVER_DATASET_SIZE="${SKILL_SP_SOLVER_DATASET_SIZE:-8000}"
# Keep the fixed 4k-per-source target, but collect in smaller shard batches
# so a single question-generation call cannot create a large RAM spike.
export SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD="${SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD:-2000}"
export SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS="${SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS:-10}"
export SKILL_SP_SOLVER_SKILL_DATA_RATIO="${SKILL_SP_SOLVER_SKILL_DATA_RATIO:-0.5}"
export SKILL_SP_SOLVER_EXPLORE_DATA_RATIO="${SKILL_SP_SOLVER_EXPLORE_DATA_RATIO:-0.5}"
export SKILL_SP_SOLVER_MAX_STEPS="${SKILL_SP_SOLVER_MAX_STEPS:-15}"
export SKILL_SP_SOLVER_SAVE_FREQ="${SKILL_SP_SOLVER_SAVE_FREQ:-5}"
export SKILL_SP_SOLVER_SAVE_LIMIT="${SKILL_SP_SOLVER_SAVE_LIMIT:-1}"
export SKILL_SP_SOLVER_ROLLOUT_N="${SKILL_SP_SOLVER_ROLLOUT_N:-5}"
export SKILL_SP_SOLVER_PROBE_SAMPLES="${SKILL_SP_SOLVER_PROBE_SAMPLES:-10}"
export SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE="${SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE:-128}"
export SKILL_SP_CHECKPOINT_MODEL_ONLY="${SKILL_SP_CHECKPOINT_MODEL_ONLY:-1}"
export SKILL_SP_CHECKPOINT_RANKS_PER_BATCH="${SKILL_SP_CHECKPOINT_RANKS_PER_BATCH:-1}"
export SKILL_SP_CHECKPOINT_DROP_FILE_CACHE="${SKILL_SP_CHECKPOINT_DROP_FILE_CACHE:-1}"
export SKILL_SP_CHECKPOINT_OPTIMIZER_CPU_OFFLOAD="${SKILL_SP_CHECKPOINT_OPTIMIZER_CPU_OFFLOAD:-0}"
export SKILL_SP_TRAINER_EXTRA_ARGS="${SKILL_SP_TRAINER_EXTRA_ARGS:-worker.rollout.deep_gemm_warmup=skip worker.rollout.enable_chunked_prefill=true worker.rollout.enforce_eager=true worker.actor.use_torch_compile=false worker.ref.use_torch_compile=false worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false worker.ref.offload.offload_params=false worker.ref.fsdp.enable_cpu_offload=false}"

echo "Inherited v1 continuation: Q1=$SEED_Q1"
echo "Inherited v1 continuation: Solver1=$SEED_S1"
echo "Lookahead-Lite: probes=$SKILL_SP_LOOKAHEAD_PROBES_PER_SKILL max_skills=$SKILL_SP_LOOKAHEAD_MAX_SKILLS semantic_gate=$SKILL_SP_LOOKAHEAD_SEMANTIC_GATE"
echo "Self-play schedule: iterations=4 questioner_steps=$SKILL_SP_QUESTIONER_MAX_STEPS solver_steps=$SKILL_SP_SOLVER_MAX_STEPS (continuation Q2 through Q5)"
echo "Resource-safe profile: questioner_rollout_batch=$SKILL_SP_QUESTIONER_ROLLOUT_BATCH_SIZE questioner_max_num_batched_tokens=$SKILL_SP_QUESTIONER_MAX_NUM_BATCHED_TOKENS solver_max_num_batched_tokens=$SKILL_SP_MAX_NUM_BATCHED_TOKENS solver_generate_samples_per_shard=$SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD"

run_questioner() {
    local iteration="$1" solver_model="$2" questioner_model="$3" save_name="$4"
    bash scripts/skill_questioner_train_penalty.sh \
        "$solver_model" "$questioner_model" "$save_name" "$iteration" \
        "$SKILL_SP_MAX_PROMPT_LENGTH" "$SKILL_SP_QUESTIONER_MAX_RESPONSE_LENGTH" \
        "$SKILL_SP_REWARD_MAX_TOKENS" "$SKILL_SP_QUESTIONER_MAX_NUM_BATCHED_TOKENS"
}

run_solver() {
    local iteration="$1" solver_model="$2" questioner_model="$3" save_name="$4"
    bash scripts/skill_solver_train.sh \
        "$solver_model" "$questioner_model" "$save_name" "$iteration" \
        "$BASE_MODEL" "$SKILL_SP_MAX_PROMPT_LENGTH" "$SKILL_SP_MAX_RESPONSE_LENGTH" \
        "$SKILL_SP_GENERATE_MAX_TOKENS" "$SKILL_SP_EVALUATE_MAX_TOKENS" \
        "$SKILL_SP_MAX_NUM_BATCHED_TOKENS" "$BASE_MODEL"
}

solver_model="$SEED_S1"
questioner_model="$SEED_Q1"
for ((iteration = 2; iteration <= ${SKILL_SP_NUM_ITERATIONS:-5}; iteration++)); do
    previous=$((iteration - 1))
    questioner_name="qwen3-4b-ins_questioner_v${iteration}"
    solver_name="qwen3-4b-ins_solver_v${iteration}"
    run_questioner "$previous" "$solver_model" "$questioner_model" "$questioner_name"
    questioner_model="$STORAGE_PATH/models/$questioner_name/global_step_${SKILL_SP_QUESTIONER_MAX_STEPS}/actor/huggingface"
    run_solver "$previous" "$solver_model" "$questioner_model" "$solver_name"
    solver_model="$STORAGE_PATH/models/$solver_name/global_step_${SKILL_SP_SOLVER_MAX_STEPS}/actor/huggingface"
done

echo "Lookahead-Lite inherited-v1 continuation finished through iteration ${SKILL_SP_NUM_ITERATIONS:-5}."
