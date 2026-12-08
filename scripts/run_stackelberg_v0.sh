#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/activate_env.sh"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SKILL_SP_OUTPUT_DIR="${SKILL_SP_OUTPUT_DIR:?guarded launcher must set SKILL_SP_OUTPUT_DIR}"
export SKILL_SP_MODEL_ROOT="${SKILL_SP_MODEL_ROOT:-/home/jovyan1/models}"
export API_BANK_DATA_DIR="${API_BANK_DATA_DIR:-$REPO_ROOT/benchmarks/API-Bank}"
export WANDB_MODE="${WANDB_MODE:-offline}"

if [[ -e "$SKILL_SP_OUTPUT_DIR/Skill-SP" ]]; then
    echo "Refusing to reuse a non-clean Skill-SP output: $SKILL_SP_OUTPUT_DIR" >&2
    exit 1
fi

# Fresh v0/base run with the released five-round Skill-SP schedule.
unset SKILL_SP_SOLVER_LOAD_CHECKPOINT_PATH SKILL_SP_RESUME_FROM_SOLVER_V1
export SKILL_SP_REUSE_PREPARED_SOLVER_DATA=0
export SKILL_SP_NUM_ITERATIONS=5
export SKILL_SP_QUESTIONER_MAX_STEPS=5
export SKILL_SP_SOLVER_MAX_STEPS=15
export SKILL_SP_PAPER_PROTOCOL=1
export SKILL_SP_ROUTER_MODE=stackelberg
export SKILL_SP_ROUTER_HEURISTIC_MIX=0.0
export SKILL_SP_ENABLE_QUESTIONER_LOOKAHEAD_WEIGHTING=false
export SKILL_SP_LOOKAHEAD_HOLDOUT=0

export SKILL_SP_VALIDATORS_ENABLED=1
export SKILL_SP_MATERIALIZE_PACKAGES=1
export SKILL_SP_REFINEMENT_ENABLED=1
export SKILL_SP_REFINEMENT_APPLY=1
export SKILL_SP_RUN_INDUCTION=1

# Formal Solver budget is unchanged from Skill-SP.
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

# Short-lived follower simulations. Every candidate starts from the same S_r.
export SKILL_SP_STACKELBERG_CANDIDATES=skillsp,frontier,retention,semantic_balanced,exploration
export SKILL_SP_STACKELBERG_PILOT_SIZE=384
export SKILL_SP_STACKELBERG_PILOT_TARGET_GROUPS=128
export SKILL_SP_STACKELBERG_PILOT_SKILL_RATIO=0.5
export SKILL_SP_STACKELBERG_PILOT_STEPS=1
export SKILL_SP_STACKELBERG_ACTOR_GLOBAL_BATCH_SIZE=128
export SKILL_SP_STACKELBERG_PROBE_COUNT=96
export SKILL_SP_STACKELBERG_MIN_PROBES=32
export SKILL_SP_STACKELBERG_PROBE_SAMPLES=3
export SKILL_SP_STACKELBERG_NUM_SHARDS=2
export SKILL_SP_STACKELBERG_PRIOR_MIX=0.5
export SKILL_SP_STACKELBERG_MAX_KL=0.12
export SKILL_SP_STACKELBERG_RETENTION_LAMBDA=0.5
export SKILL_SP_STACKELBERG_KL_BETA=0.1
export SKILL_SP_STACKELBERG_MIN_IMPROVEMENT=0.005
export SKILL_SP_STACKELBERG_BOOTSTRAP_SAMPLES=2000
export SKILL_SP_STACKELBERG_CONFIDENCE_LEVEL=0.95
export SKILL_SP_STACKELBERG_SEED=1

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

# Resource-only protections used by the prior stable v0 runs.
export RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION="${RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION:-0.03}"
export SKILL_SP_RAY_SPILL_DIR="${SKILL_SP_RAY_SPILL_DIR:-$SKILL_SP_OUTPUT_DIR/ray_spill}"
mkdir -p "$SKILL_SP_RAY_SPILL_DIR"
export RAY_object_spilling_config="${RAY_object_spilling_config:-{\"type\":\"filesystem\",\"params\":{\"directory_path\":\"$SKILL_SP_RAY_SPILL_DIR\"}}}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-1}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
export TOKENIZERS_PARALLELISM=false
export SKILL_SP_CHECKPOINT_MODEL_ONLY=1
export SKILL_SP_CHECKPOINT_RANKS_PER_BATCH=1
export SKILL_SP_CHECKPOINT_DROP_FILE_CACHE=1
export SKILL_SP_CHECKPOINT_OPTIMIZER_CPU_OFFLOAD=0
export VLLM_DEEP_GEMM_WARMUP=skip
export SKILL_SP_TRAINER_EXTRA_ARGS="${SKILL_SP_TRAINER_EXTRA_ARGS:-worker.rollout.deep_gemm_warmup=skip worker.rollout.enable_chunked_prefill=true worker.rollout.enforce_eager=true worker.actor.use_torch_compile=false worker.ref.use_torch_compile=false worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false worker.ref.offload.offload_params=false worker.ref.fsdp.enable_cpu_offload=false}"

mkdir -p "$SKILL_SP_OUTPUT_DIR"
bash -n "$REPO_ROOT/scripts/skill_solver_train.sh"
echo "Starting black-box Stackelberg v0/base run"
echo "Output: $SKILL_SP_OUTPUT_DIR"
echo "Schedule: 5 rounds, Questioner 5 steps, Solver 15 steps"
echo "Formal data: 4000 skill + 4000 explore, dynamic target 128, actor batch 128, rollout n=5"
echo "Pilots: five candidates, pool 384, dynamic target 128, one step, actor batch 128, rollout n=5"
echo "Selection: 96 held-out probes x3, paired bootstrap 2000 at 95%, min improvement 0.005"

exec bash "$REPO_ROOT/train-tool-call-skill-qwen3-4b.sh"
