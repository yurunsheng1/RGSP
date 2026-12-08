#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN_ROOT="${SKILL_SP_RUN_ROOT:?SKILL_SP_RUN_ROOT must point to the completed r8 v0-v3 run}"
STORAGE_PATH="${RUN_ROOT}/Skill-SP"
BASE_MODEL="${SKILL_SP_MODEL_ROOT:-/home/jovyan1/models}/Qwen3-4B-Instruct-2507"

cd "$REPO_ROOT"
source "$REPO_ROOT/activate_env.sh"

export SKILL_SP_OUTPUT_DIR="$RUN_ROOT"
export STORAGE_PATH
export SKILL_SP_MODEL_ROOT="${SKILL_SP_MODEL_ROOT:-/home/jovyan1/models}"
export API_BANK_DATA_DIR="${API_BANK_DATA_DIR:-$REPO_ROOT/benchmarks/API-Bank}"
export WANDB_MODE=offline
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_DEEP_GEMM_WARMUP=skip

# Exact r8 clean-lineage policy used by v0-v3.
export SKILL_SP_PAPER_PROTOCOL=0
export SKILL_SP_VALIDATORS_ENABLED=0
export SKILL_SP_MATERIALIZE_PACKAGES=1
export SKILL_SP_REFINEMENT_OBSERVE_VALIDATORS=0
export SKILL_SP_REFINEMENT_ENABLED=0
export SKILL_SP_REFINEMENT_APPLY=0
export SKILL_SP_RUN_INDUCTION=1
export SKILL_SP_ROUTER_MODE=lookahead_cagrad
export SKILL_SP_ROUTER_STATE_PATH="$STORAGE_PATH/skill_library/router_state.json"
export SKILL_SP_LIBRARY_PATH="$STORAGE_PATH/skill_library/skills.json"
export SKILL_SP_ROUTER_ETA=4.0
export SKILL_SP_ROUTER_UTILITY_CLIP=1.0
export SKILL_SP_ROUTER_MIN_PROBABILITY=0.005
export SKILL_SP_ROUTER_EMA_BETA=0.0
export SKILL_SP_ROUTER_HEURISTIC_MIX=0.0
export SKILL_SP_ENABLE_QUESTIONER_LOOKAHEAD_WEIGHTING=false
export SKILL_SP_LOOKAHEAD_PROBES_PER_SKILL=20
export SKILL_SP_LOOKAHEAD_NUM_SAMPLES=10
export SKILL_SP_LOOKAHEAD_NUM_SHARDS=2
export SKILL_SP_LOOKAHEAD_HOLDOUT=1
export SKILL_SP_LOOKAHEAD_PRIOR_STRENGTH=0.0
export SKILL_SP_LOOKAHEAD_MAX_SKILLS=0
export SKILL_SP_LOOKAHEAD_SEMANTIC_GATE=off
export SKILL_SP_SOLVER_CAGRAD_ENABLED=1
export SKILL_SP_RETENTION_SIZE=256
export SKILL_SP_RETENTION_BATCH_SIZE=16
export SKILL_SP_CAGRAD_CONFLICT_AVERSION=0.4
export SKILL_SP_LOOKAHEAD_MIN_OBJECTIVE_GAIN=-1000000000.0
export SKILL_SP_LOOKAHEAD_MIN_FRONTIER_SUPPORT=0.25
export SKILL_SP_LOOKAHEAD_MIN_FRONTIER_SKILLS=1
export SKILL_SP_MIN_FRONTIER_SUPPORT_MEAN=0.70
export SKILL_SP_MIN_SKILL_FRONTIER_SUPPORT_MEAN=0.60
export SKILL_SP_MIN_EXPLORE_FRONTIER_SUPPORT_MEAN=0.70
export SKILL_SP_MIN_SKILL_RECORD_FRONTIER_SUPPORT=0.80
export SKILL_SP_EXPLORATION_FALLBACK=1
export SKILL_SP_CAGRAD_STABLE_LOSS_COEF=1.0
export SKILL_SP_CAGRAD_RESCALE=true
export SKILL_SP_CAGRAD_NORMALIZE_GRADIENTS=true

export SKILL_SP_NUM_ITERATIONS=5
export SKILL_SP_QUESTIONER_MAX_STEPS=5
export SKILL_SP_SOLVER_MAX_STEPS=15
export SKILL_SP_SOLVER_DATASET_SIZE=8000
export SKILL_SP_SOLVER_SKILL_DATA_RATIO=0.5
export SKILL_SP_SOLVER_EXPLORE_DATA_RATIO=0.5
export SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD=4000
export SKILL_SP_EXPLORE_GENERATE_SAMPLES_PER_SHARD=4000
export SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS=10
export SKILL_SP_DYNAMIC_TARGET_GROUPS=128
export SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES=256
export SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE=128
export SKILL_SP_SOLVER_ROLLOUT_N=5
export SKILL_SP_SOLVER_PROBE_SAMPLES=10
export SKILL_SP_QUESTIONER_N_GPUS_PER_NODE=4
export SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE=128
export SKILL_SP_QUESTIONER_ROLLOUT_BATCH_SIZE=512
export SKILL_SP_QUESTIONER_ROLLOUT_N=4

export SKILL_SP_MAX_PROMPT_LENGTH=8192
export SKILL_SP_MAX_RESPONSE_LENGTH=8192
export SKILL_SP_GENERATE_MAX_TOKENS=8192
export SKILL_SP_EVALUATE_MAX_TOKENS=8192
export SKILL_SP_REWARD_MAX_TOKENS=8192
export SKILL_SP_BENCHMARK_MAX_TOKENS=8192
export SKILL_SP_MAX_NUM_BATCHED_TOKENS=16384
export SKILL_SP_QUESTIONER_MAX_RESPONSE_LENGTH=8192
export SKILL_SP_QUESTIONER_MAX_NUM_BATCHED_TOKENS=16384
export SKILL_SP_BENCHMARK_DATASETS=api_bank,bfcl_simple_python,bfcl_simple_java,bfcl_simple_javascript,bfcl_multiple,bfcl_live_simple,bfcl_live_multiple

export SKILL_SP_LOCAL_LOCK_DIR="${SKILL_SP_LOCAL_LOCK_DIR:-/tmp/lookahead-cagrad-r8-clean-v0-v5-locks}"
export SKILL_SP_CHECKPOINT_MODEL_ONLY=1
export SKILL_SP_CHECKPOINT_RANKS_PER_BATCH=1
export SKILL_SP_CHECKPOINT_DROP_FILE_CACHE=1
export SKILL_SP_CHECKPOINT_OPTIMIZER_CPU_OFFLOAD=0
export SKILL_SP_TRAINER_EXTRA_ARGS="${SKILL_SP_TRAINER_EXTRA_ARGS:-worker.rollout.deep_gemm_warmup=skip worker.rollout.enable_chunked_prefill=true worker.rollout.enforce_eager=true worker.actor.use_torch_compile=false worker.ref.use_torch_compile=false worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false worker.ref.offload.offload_params=false worker.ref.fsdp.enable_cpu_offload=false}"
export SKILL_SP_RAY_SPILL_DIR="${SKILL_SP_RAY_SPILL_DIR:-$RUN_ROOT/ray_spill_v4_v5}"
export RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION="${RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION:-0.03}"
export RAY_object_spilling_config="${RAY_object_spilling_config:-{\"type\":\"filesystem\",\"params\":{\"directory_path\":\"$SKILL_SP_RAY_SPILL_DIR\"}}}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-1}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
export TOKENIZERS_PARALLELISM=false

mkdir -p "$SKILL_SP_RAY_SPILL_DIR"
mkdir -p "$STORAGE_PATH/evaluation" "$STORAGE_PATH/models" "$STORAGE_PATH/datasets" "$STORAGE_PATH/generated_question" "$STORAGE_PATH/temp_results"

previous_solver="$(< "$STORAGE_PATH/models/qwen3-4b-ins_solver_v3/accepted_model_path.txt")"
previous_questioner="$STORAGE_PATH/models/qwen3-4b-ins_questioner_v3/global_step_5/actor/huggingface"
if [[ ! -s "$previous_solver/model.safetensors" || ! -s "$previous_questioner/model.safetensors" ]]; then
    echo "Missing v3 accepted model or Questioner checkpoint" >&2
    exit 1
fi
if [[ ! -s "$SKILL_SP_LIBRARY_PATH" ]]; then
    echo "Missing v3 skill library: $SKILL_SP_LIBRARY_PATH" >&2
    exit 1
fi

bash -n scripts/skill_questioner_train_penalty.sh
bash -n scripts/skill_solver_train.sh
echo "Self-play schedule: iterations=5 questioner_steps=5 solver_steps=15"
echo "Continuing accepted r8 lineage from Solver v3: v4 and v5 only"

resolve_accepted_solver_model() {
    local experiment_name="$1"
    local fallback_path="$2"
    local marker="$STORAGE_PATH/models/$experiment_name/accepted_model_path.txt"
    if [[ -s "$marker" ]]; then
        local selected
        selected="$(< "$marker")"
        [[ -n "$selected" ]] && { printf '%s\n' "$selected"; return; }
    fi
    printf '%s\n' "$fallback_path"
}

for iteration in 4 5; do
    previous=$((iteration - 1))
    previous_questioner="$STORAGE_PATH/models/qwen3-4b-ins_questioner_v${previous}/global_step_5/actor/huggingface"
    if [[ "$iteration" -eq 4 ]]; then
        previous_solver="$(< "$STORAGE_PATH/models/qwen3-4b-ins_solver_v3/accepted_model_path.txt")"
    else
        previous_solver="$(< "$STORAGE_PATH/models/qwen3-4b-ins_solver_v4/accepted_model_path.txt")"
    fi
    [[ -s "$previous_solver/model.safetensors" ]] || { echo "Missing accepted Solver v${previous}" >&2; exit 1; }
    [[ -s "$previous_questioner/model.safetensors" ]] || { echo "Missing Questioner v${previous}" >&2; exit 1; }

    bash scripts/skill_questioner_train_penalty.sh \
        "$previous_solver" \
        "$previous_questioner" \
        "qwen3-4b-ins_questioner_v${iteration}" \
        "$previous" \
        8192 8192 8192 16384

    bash scripts/skill_solver_train.sh \
        "$previous_solver" \
        "$STORAGE_PATH/models/qwen3-4b-ins_questioner_v${iteration}/global_step_5/actor/huggingface" \
        "qwen3-4b-ins_solver_v${iteration}" \
        "$previous" \
        "$BASE_MODEL" \
        8192 8192 8192 8192 16384 \
        "$BASE_MODEL"

    candidate="$STORAGE_PATH/models/qwen3-4b-ins_solver_v${iteration}/global_step_15/actor/huggingface"
    accepted="$(resolve_accepted_solver_model "qwen3-4b-ins_solver_v${iteration}" "$candidate")"
    [[ -s "$accepted/model.safetensors" ]] || { echo "No accepted Solver v${iteration} model" >&2; exit 1; }
    echo "Accepted Solver after v${iteration}: $accepted"
done

echo "Continuation v4-v5 finished successfully"
