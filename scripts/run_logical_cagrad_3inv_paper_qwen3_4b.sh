#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# Isolate this run from all historical Skill-SP/Logical experiment state.
requested_output="${SKILL_SP_OUTPUT_DIR:?launcher must set SKILL_SP_OUTPUT_DIR}"
requested_resume_from_q1="${LOGICAL_SKILL_SP_RESUME_FROM_Q1:-0}"
requested_reuse_solver_v1_pool="${LOGICAL_SKILL_SP_REUSE_SOLVER_V1_POOL:-0}"
for env_name in $(compgen -e); do
    case "$env_name" in
        SKILL_SP_*|LOGICAL_SKILL_SP_*|LOGICAL_QUESTIONER_*|QWEN3_4B_MODEL_PATH)
            unset "$env_name"
            ;;
    esac
done
unset PYTHONPATH STORAGE_PATH HUGGINGFACENAME WANDB_PROJECT RAY_ADDRESS
export SKILL_SP_OUTPUT_DIR="$requested_output"
export LOGICAL_SKILL_SP_RESUME_FROM_Q1="$requested_resume_from_q1"
export LOGICAL_SKILL_SP_REUSE_SOLVER_V1_POOL="$requested_reuse_solver_v1_pool"
export SKILL_SP_ENV_ROOT=/home/jovyan1/skill-self-play
source "$REPO_ROOT/activate_env.sh"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SKILL_SP_EVAL_GPU=0
export SKILL_SP_MODEL_ROOT=/home/jovyan1/models
export WANDB_MODE=offline
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [[ -e "$SKILL_SP_OUTPUT_DIR/Skill-SP" && "$requested_resume_from_q1" != "1" ]]; then
    echo "Refusing to reuse a non-clean logical output: $SKILL_SP_OUTPUT_DIR" >&2
    exit 1
fi

# Skill-SP paper protocol for Qwen3-4B Logical/ZebraLogic.
export LOGICAL_SKILL_SP_NUM_ITERATIONS=5
export LOGICAL_SKILL_SP_QUESTIONER_ROLLOUT_N=4
export LOGICAL_SKILL_SP_QUESTIONER_MAX_STEPS=3
export LOGICAL_SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE=32
export LOGICAL_QUESTIONER_SEED_MAX_RECORDS=250
export LOGICAL_SKILL_SP_QUESTIONER_SKILL_PROMPT_RATIO=1.0
export LOGICAL_SKILL_SP_SOLVER_MAX_STEPS=10
export LOGICAL_SKILL_SP_SOLVER_ROLLOUT_BATCH_SIZE=128
export LOGICAL_SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE=128
export LOGICAL_SKILL_SP_SOLVER_ROLLOUT_N=5
export LOGICAL_SKILL_SP_SOLVER_DATASET_SIZE=1920
export LOGICAL_SKILL_SP_GENERATE_SAMPLES_PER_SHARD=500
export LOGICAL_SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS=10
export LOGICAL_SKILL_SP_DYNAMIC_SAMPLING=1
export LOGICAL_SKILL_SP_DYNAMIC_TARGET_GROUPS=128
export LOGICAL_SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES=16
export LOGICAL_SKILL_SP_DYNAMIC_REMOVE_ALL_WRONG=0
export LOGICAL_SKILL_SP_RUN_SOLVER_PREFILTER=0
export LOGICAL_SKILL_SP_RUN_INDUCTION=1
export LOGICAL_SKILL_SP_MIN_NEW_SKILLS=10
export LOGICAL_SKILL_SP_CURRICULUM_STAGE=full-mix
export LOGICAL_SKILL_SP_PAPER_TRAIN_VAL=1
export LOGICAL_SKILL_SP_SOLVER_DEV_DATASET_SIZE=0
export LOGICAL_SKILL_SP_ENABLE_EXPLORATION_REPAIR=0

# Treatment only: Solver CAGrad with 256 balanced interface-invariant anchors.
export LOGICAL_SKILL_SP_SOLVER_CAGRAD_ENABLED=1
export LOGICAL_SKILL_SP_RETENTION_SIZE=256
export LOGICAL_SKILL_SP_RETENTION_COLD_START_SIZE=256
export LOGICAL_SKILL_SP_RETENTION_NATURAL_PROMPT_RATIO=0.5
export LOGICAL_SKILL_SP_RETENTION_BATCH_SIZE=16
export LOGICAL_SKILL_SP_CAGRAD_CONFLICT_AVERSION=0.4
export LOGICAL_SKILL_SP_CAGRAD_STABLE_LOSS_COEF=1.0
export LOGICAL_SKILL_SP_CAGRAD_RESCALE=true
export LOGICAL_SKILL_SP_CAGRAD_NORMALIZE_GRADIENTS=true

# Explicitly exclude earlier API-Bank/Logical experimental variants.
export LOGICAL_SKILL_SP_API_BANK_FILTER=0
export LOGICAL_SKILL_SP_SIZE_FRONTIER_GATE=0
export LOGICAL_SKILL_SP_SIZE_FRONTIER_FILTER=0
export LOGICAL_SKILL_SP_RUN_REFINEMENT=0
unset LOGICAL_SKILL_SP_EXPLORE_TARGET_SIZE
unset LOGICAL_SKILL_SP_RETENTION_PER_SKILL_QUOTA
unset LOGICAL_SKILL_SP_REQUIRED_GRID_SIZES
unset SKILL_SP_ROUTER_MODE SKILL_SP_EXPLORATION_FALLBACK
unset SKILL_SP_LOOKAHEAD_MIN_OBJECTIVE_GAIN SKILL_SP_MIN_SKILL_RECORD_FRONTIER_SUPPORT
unset SKILL_SP_ENABLE_QUESTIONER_LOOKAHEAD_WEIGHTING
unset SKILL_SP_ROLLBACK_ENABLED SKILL_SP_FRONTIER_GATE_ENABLED

# Table 2 evaluation protocol (avg@8).
export SKILL_SP_MAX_PROMPT_LENGTH=8192
export SKILL_SP_MAX_RESPONSE_LENGTH=8192
export LOGICAL_SKILL_SP_GENERATE_MAX_TOKENS=8192
export LOGICAL_SKILL_SP_EVALUATE_MAX_TOKENS=8192
export LOGICAL_SKILL_SP_BENCHMARK_MAX_TOKENS=8192
export LOGICAL_SKILL_SP_BENCHMARK_NUM_SAMPLES=8
export LOGICAL_SKILL_SP_BENCHMARK_TEMPERATURE=1.0
export LOGICAL_SKILL_SP_BENCHMARK_TOP_P=1.0
export LOGICAL_SKILL_SP_BENCHMARK_TOP_K=40
export LOGICAL_SKILL_SP_BENCHMARK_SEED=0
export LOGICAL_SKILL_SP_SKIP_BASELINE_EVAL="$requested_resume_from_q1"
export SKILL_SP_MAX_NUM_BATCHED_TOKENS=16384

python3 scripts/check_logical_table2_protocol.py \
    --manifest "$SKILL_SP_OUTPUT_DIR/table2_protocol_manifest.json"
if [[ "${LOGICAL_PROTOCOL_CHECK_ONLY:-0}" == "1" ]]; then
    exit 0
fi

# Runtime-only safeguards; these do not change data, objectives, or sampling.
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_DEEP_GEMM_WARMUP=skip
export RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION="${RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION:-0.03}"
export SKILL_SP_RAY_SPILL_DIR="${SKILL_SP_RAY_SPILL_DIR:-$SKILL_SP_OUTPUT_DIR/ray_spill}"
mkdir -p "$SKILL_SP_RAY_SPILL_DIR"
export RAY_object_spilling_config="${RAY_object_spilling_config:-{\"type\":\"filesystem\",\"params\":{\"directory_path\":\"$SKILL_SP_RAY_SPILL_DIR\"}}}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-1}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
export TOKENIZERS_PARALLELISM=false
export SKILL_SP_TRAINER_EXTRA_ARGS="worker.rollout.deep_gemm_warmup=skip worker.rollout.enable_chunked_prefill=true worker.rollout.enforce_eager=true worker.actor.use_torch_compile=false worker.ref.use_torch_compile=false worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false worker.ref.offload.offload_params=false worker.ref.fsdp.enable_cpu_offload=false"

echo "Starting Qwen3-4B Logical Skill-SP paper protocol + Solver CAGrad"
echo "Treatment: 256 fixed synthetic anchors over Protocol/Grounding/Representation"
echo "Base method: official Skill-SP mixed-reward filtering/refill"
echo "Excluded: prefilter, repair, API filter, size gate, router, lookahead, rollback, replay capacity"
echo "Output: $SKILL_SP_OUTPUT_DIR"

exec bash "$REPO_ROOT/train-logical-skill-qwen3-4b.sh"
