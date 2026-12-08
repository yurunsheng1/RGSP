#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/jovyan1/skill-self-play-lookahead"
RUN_ROOT="${SKILL_SP_RUN_ROOT:?SKILL_SP_RUN_ROOT must identify the isolated recovery run}"
STORAGE_PATH="$RUN_ROOT/Skill-SP"
BASE_MODEL="/home/jovyan1/models/Qwen3-4B-Instruct-2507"
SOLVER_V1="$STORAGE_PATH/models/qwen3-4b-ins_solver_v1/global_step_15/actor/huggingface"
QUESTIONER_V2="$STORAGE_PATH/models/qwen3-4b-ins_questioner_v2/global_step_5/actor/huggingface"
SOLVER_V2="$STORAGE_PATH/models/qwen3-4b-ins_solver_v2/global_step_15/actor/huggingface"

cd "$REPO_ROOT"
source "$REPO_ROOT/activate_env.sh"

export STORAGE_PATH
export SKILL_SP_OUTPUT_DIR="$RUN_ROOT"
export SKILL_SP_MODEL_ROOT="/home/jovyan1/models"
export API_BANK_DATA_DIR="$REPO_ROOT/benchmarks/API-Bank"
export WANDB_MODE="${WANDB_MODE:-offline}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export VLLM_DEEP_GEMM_WARMUP="${VLLM_DEEP_GEMM_WARMUP:-skip}"

export SKILL_SP_PAPER_PROTOCOL=1
export SKILL_SP_VALIDATORS_ENABLED=1
export SKILL_SP_REFINEMENT_ENABLED=1
export SKILL_SP_REFINEMENT_APPLY=1
export SKILL_SP_MATERIALIZE_PACKAGES=1
export SKILL_SP_RUN_INDUCTION=1
export SKILL_SP_QUESTIONER_DENSE_REWARD=0

export SKILL_SP_ROUTER_MODE=lookahead
export SKILL_SP_ROUTER_STATE_PATH="$STORAGE_PATH/skill_library/router_state.json"
export SKILL_SP_LIBRARY_PATH="$STORAGE_PATH/skill_library/skills.json"
export SKILL_SP_ROUTER_ETA="${SKILL_SP_ROUTER_ETA:-4.0}"
export SKILL_SP_ROUTER_UTILITY_CLIP="${SKILL_SP_ROUTER_UTILITY_CLIP:-0.5}"
export SKILL_SP_ROUTER_MIN_PROBABILITY="${SKILL_SP_ROUTER_MIN_PROBABILITY:-0.005}"
export SKILL_SP_ROUTER_HEURISTIC_MIX=0.25
export SKILL_SP_LOOKAHEAD_PRIOR_STRENGTH="${SKILL_SP_LOOKAHEAD_PRIOR_STRENGTH:-2.0}"
export SKILL_SP_USE_QUALITY=1
export SKILL_SP_USE_EXPLORATION=1
export SKILL_SP_USE_DECAY=0

export SKILL_SP_NUM_ITERATIONS=1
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

unset SKILL_SP_ALLOW_INCOMPLETE_SOLVER_DATASET SKILL_SP_REUSE_PREPARED_SOLVER_DATA SKILL_SP_SOLVER_LOAD_CHECKPOINT_PATH

for required_path in \
    "$SOLVER_V1/model.safetensors" \
    "$QUESTIONER_V2/model.safetensors" \
    "$SKILL_SP_LIBRARY_PATH" \
    "$SKILL_SP_ROUTER_STATE_PATH"; do
    if [[ ! -s "$required_path" ]]; then
        echo "Missing recovery input: $required_path" >&2
        exit 1
    fi
done
if [[ -e "$STORAGE_PATH/models/qwen3-4b-ins_solver_v2" ]]; then
    echo "Refusing to overwrite an existing Solver v2 directory." >&2
    exit 1
fi

echo "Recovery schedule: solver_v2_only=1 solver_steps=15 evaluation_samples=8"
echo "Recovery boundary: completed Questioner v2 + Solver v1; rerunning Solver v2 data and training only"
echo "Recovery protocol: generation_per_shard=5000 final_mix=4000_skill+4000_explore allow_incomplete=unset"
echo "Recovery resources: ray_num_cpus=$SKILL_SP_RAY_NUM_CPUS cgroup_cpu_max=$(< /sys/fs/cgroup/cpu.max) cgroup_memory_max=$(< /sys/fs/cgroup/memory.max)"

bash scripts/skill_solver_train.sh \
    "$SOLVER_V1" \
    "$QUESTIONER_V2" \
    qwen3-4b-ins_solver_v2 \
    1 \
    "$BASE_MODEL" \
    8192 8192 8192 8192 16384 \
    "$BASE_MODEL"

if [[ ! -s "$SOLVER_V2/model.safetensors" ]]; then
    echo "Solver v2 training returned without a complete checkpoint: $SOLVER_V2" >&2
    exit 1
fi

export SKILL_SP_BENCHMARK_NUM_SAMPLES=8
export SKILL_SP_BENCHMARK_DATASETS="api_bank,bfcl_simple_python,bfcl_simple_java,bfcl_simple_javascript,bfcl_multiple,bfcl_live_simple,bfcl_live_multiple"
echo "Starting Solver v2 test-set evaluation: datasets=$SKILL_SP_BENCHMARK_DATASETS samples=$SKILL_SP_BENCHMARK_NUM_SAMPLES"
SKILL_SP_EVAL_GPU="${SKILL_SP_EVAL_GPU:-0}" bash "$REPO_ROOT/evaluation/evaluate.bash" "$SOLVER_V2" 8192
