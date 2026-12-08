#!/usr/bin/env bash
set -euo pipefail

# Continue the completed r4 lookahead lineage from Solver v2 through v5.
# The preceding Questioner v2 was produced by the r3 run; all new artifacts
# are written to a fresh run root while the r4 skill library is advanced in
# place by the official induction/refinement steps.

REPO_ROOT="/home/jovyan1/skill-self-play-lookahead"
RUN_ROOT="${SKILL_SP_RUN_ROOT:?SKILL_SP_RUN_ROOT must identify the continuation run}"
STORAGE_PATH="$RUN_ROOT/Skill-SP"
BASE_MODEL="/home/jovyan1/models/Qwen3-4B-Instruct-2507"
SOURCE_R4="/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-full-original-20260822-r4-solverv2-5000/Skill-SP"
SOURCE_R3="/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-full-original-20260822-r3/Skill-SP"
MODEL_ABBR="qwen3-4b-ins"

cd "$REPO_ROOT"
source "$REPO_ROOT/activate_env.sh"

export STORAGE_PATH
export SKILL_SP_OUTPUT_DIR="$RUN_ROOT"
export SKILL_SP_MODEL_ROOT="/home/jovyan1/models"
export API_BANK_DATA_DIR="$REPO_ROOT/benchmarks/API-Bank"
export WANDB_MODE="${WANDB_MODE:-offline}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export VLLM_DEEP_GEMM_WARMUP="${VLLM_DEEP_GEMM_WARMUP:-skip}"

# Keep the exact paper-protocol/lookahead settings used by the completed r4
# Solver v2 run, with the 5000-per-shard recovery ceiling that yielded the
# verified 4817/4700 skill pool.
export SKILL_SP_PAPER_PROTOCOL=1
export SKILL_SP_VALIDATORS_ENABLED=1
export SKILL_SP_REFINEMENT_ENABLED=1
export SKILL_SP_REFINEMENT_APPLY=1
export SKILL_SP_MATERIALIZE_PACKAGES=1
export SKILL_SP_RUN_INDUCTION=1
export SKILL_SP_QUESTIONER_DENSE_REWARD=0
export SKILL_SP_ROUTER_MODE=lookahead
export SKILL_SP_LIBRARY_PATH="$SOURCE_R4/skill_library/skills.json"
export SKILL_SP_ROUTER_STATE_PATH="$SOURCE_R4/skill_library/router_state.json"
export SKILL_SP_ROUTER_ETA="${SKILL_SP_ROUTER_ETA:-4.0}"
export SKILL_SP_ROUTER_UTILITY_CLIP="${SKILL_SP_ROUTER_UTILITY_CLIP:-0.5}"
export SKILL_SP_ROUTER_MIN_PROBABILITY="${SKILL_SP_ROUTER_MIN_PROBABILITY:-0.005}"
export SKILL_SP_ROUTER_HEURISTIC_MIX=0.25
export SKILL_SP_LOOKAHEAD_PRIOR_STRENGTH="${SKILL_SP_LOOKAHEAD_PRIOR_STRENGTH:-2.0}"
export SKILL_SP_USE_QUALITY=1
export SKILL_SP_USE_EXPLORATION=1
export SKILL_SP_USE_DECAY=0

export SKILL_SP_NUM_ITERATIONS=3
export SKILL_SP_QUESTIONER_MAX_STEPS=5
export SKILL_SP_SOLVER_MAX_STEPS=15
export SKILL_SP_MAX_PROMPT_LENGTH=8192
export SKILL_SP_MAX_RESPONSE_LENGTH=8192
export SKILL_SP_GENERATE_MAX_TOKENS=8192
export SKILL_SP_EVALUATE_MAX_TOKENS=8192
export SKILL_SP_REWARD_MAX_TOKENS=8192
export SKILL_SP_BENCHMARK_MAX_TOKENS=8192
export SKILL_SP_MAX_NUM_BATCHED_TOKENS=16384

export SKILL_SP_DYNAMIC_TARGET_GROUPS=128
export SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES="${SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES:-256}"
export SKILL_SP_SOLVER_DATASET_SIZE=8000
export SKILL_SP_SOLVER_SKILL_DATA_RATIO=0.5
export SKILL_SP_SOLVER_EXPLORE_DATA_RATIO=0.5
export SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD=5000
export SKILL_SP_EXPLORE_GENERATE_SAMPLES_PER_SHARD=5000
export SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS="${SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS:-10}"
export SKILL_SP_SOLVER_ROLLOUT_N=5
export SKILL_SP_SOLVER_PROBE_SAMPLES=10
export SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE=128
export SKILL_SP_SOLVER_SAVE_FREQ=15
export SKILL_SP_SOLVER_SAVE_LIMIT=1
export SKILL_SP_LOOKAHEAD_PROBES_PER_SKILL=20
export SKILL_SP_LOOKAHEAD_NUM_SAMPLES=10
export SKILL_SP_LOOKAHEAD_NUM_SHARDS=2
export SKILL_SP_LOOKAHEAD_MAX_SKILLS=0
export SKILL_SP_LOOKAHEAD_HOLDOUT=1
export SKILL_SP_LOOKAHEAD_SEMANTIC_GATE=off
export SKILL_SP_EXPLORE_QUESTIONER_MODEL_PATH="$BASE_MODEL"
export SKILL_SP_SOLVER_REMOVED_PATH="$STORAGE_PATH/generated_question/skill_solver_removed_problems.jsonl"
export SKILL_SP_SOLVER_POOL_PATH="$STORAGE_PATH/generated_question/skill_solver_training_pool.json"
export SKILL_SP_SKILL_SOLVER_POOL_PATH="$STORAGE_PATH/generated_question/skill_solver_skill_pool.json"
export SKILL_SP_EXPLORE_SOLVER_POOL_PATH="$STORAGE_PATH/generated_question/skill_solver_explore_pool.json"

# Resource protections used by the reliable r4 run.
export SKILL_SP_RAY_NUM_CPUS="${SKILL_SP_RAY_NUM_CPUS:-64}"
export RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION="${RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION:-0.03}"
export SKILL_SP_RAY_SPILL_DIR="${SKILL_SP_RAY_SPILL_DIR:-$RUN_ROOT/ray_spill}"
mkdir -p "$SKILL_SP_RAY_SPILL_DIR"
export RAY_object_spilling_config="{\"type\":\"filesystem\",\"params\":{\"directory_path\":\"$SKILL_SP_RAY_SPILL_DIR\"}}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-1}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export SKILL_SP_CHECKPOINT_MODEL_ONLY=1
export SKILL_SP_CHECKPOINT_RANKS_PER_BATCH=1
export SKILL_SP_CHECKPOINT_DROP_FILE_CACHE=1
export SKILL_SP_CHECKPOINT_OPTIMIZER_CPU_OFFLOAD=0
export SKILL_SP_TRAINER_EXTRA_ARGS="${SKILL_SP_TRAINER_EXTRA_ARGS:-worker.rollout.deep_gemm_warmup=skip worker.rollout.enable_chunked_prefill=true worker.rollout.enforce_eager=true worker.actor.use_torch_compile=false worker.ref.use_torch_compile=false worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false worker.ref.offload.offload_params=false worker.ref.fsdp.enable_cpu_offload=false}"

Q_STEPS="$SKILL_SP_QUESTIONER_MAX_STEPS"
S_STEPS="$SKILL_SP_SOLVER_MAX_STEPS"
Q2="$SOURCE_R3/models/${MODEL_ABBR}_questioner_v2/global_step_${Q_STEPS}/actor/huggingface"
S2="$SOURCE_R4/models/${MODEL_ABBR}_solver_v2/global_step_${S_STEPS}/actor/huggingface"

for required_path in \
    "$BASE_MODEL" \
    "$Q2/model.safetensors" \
    "$S2/model.safetensors" \
    "$SKILL_SP_LIBRARY_PATH" \
    "$SKILL_SP_ROUTER_STATE_PATH"; do
    if [[ ! -e "$required_path" ]]; then
        echo "Missing continuation input: $required_path" >&2
        exit 1
    fi
done

mkdir -p "$STORAGE_PATH"/{models,datasets,generated_question,evaluation,temp_results,skill_library}

echo "Self-play schedule: iterations=3 (v3,v4,v5)"
echo "Continuation inputs: solver_v2=$S2 questioner_v2=$Q2"
echo "Output root: $RUN_ROOT"
echo "Skill library (advanced in place): $SKILL_SP_LIBRARY_PATH"

prev_solver="$S2"
prev_questioner="$Q2"
for i in 3 4 5; do
    prev=$((i - 1))
    q_name="${MODEL_ABBR}_questioner_v${i}"
    s_name="${MODEL_ABBR}_solver_v${i}"
    q_path="$STORAGE_PATH/models/${q_name}/global_step_${Q_STEPS}/actor/huggingface"
    s_path="$STORAGE_PATH/models/${s_name}/global_step_${S_STEPS}/actor/huggingface"

    if [[ ! -s "$q_path/model.safetensors" ]]; then
        echo "Starting Questioner v${i} (iteration ${prev} -> ${i})"
        bash scripts/skill_questioner_train_penalty.sh \
            "$prev_solver" \
            "$prev_questioner" \
            "$q_name" \
            "$prev" \
            8192 8192 8192 16384
    else
        echo "Reusing completed Questioner v${i}: $q_path"
    fi

    if [[ ! -s "$s_path/model.safetensors" ]]; then
        echo "Starting Solver v${i} (iteration ${prev} -> ${i})"
        bash scripts/skill_solver_train.sh \
            "$prev_solver" \
            "$q_path" \
            "$s_name" \
            "$prev" \
            "$BASE_MODEL" \
            8192 8192 8192 8192 16384 \
            "$BASE_MODEL"
    else
        echo "Reusing completed Solver v${i}: $s_path"
    fi

    prev_solver="$s_path"
    prev_questioner="$q_path"
done

echo "All v3-v5 self-play iterations completed. Final solver: $prev_solver"
