#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/activate_env.sh"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SKILL_SP_OUTPUT_DIR="${SKILL_SP_OUTPUT_DIR:?launcher must set SKILL_SP_OUTPUT_DIR}"
export SKILL_SP_MODEL_ROOT="${SKILL_SP_MODEL_ROOT:-/home/jovyan1/models}"
export API_BANK_DATA_DIR="${API_BANK_DATA_DIR:-$REPO_ROOT/benchmarks/API-Bank}"
export WANDB_MODE="${WANDB_MODE:-offline}"

resume_from_solver_v1=${SKILL_SP_RESUME_FROM_SOLVER_V1:-0}
if [[ "$resume_from_solver_v1" != "0" && "$resume_from_solver_v1" != "1" ]]; then
    echo "SKILL_SP_RESUME_FROM_SOLVER_V1 must be 0 or 1, got: $resume_from_solver_v1" >&2
    exit 1
fi
if [[ -e "$SKILL_SP_OUTPUT_DIR/Skill-SP" && "$resume_from_solver_v1" != "1" ]]; then
    echo "Refusing to reuse a non-clean Skill-SP output: $SKILL_SP_OUTPUT_DIR" >&2
    exit 1
fi

# Fresh v0/base comparison.  Keep the historical Skill-SP data and training
# budgets fixed; only the aggressive Lookahead router and Solver optimizer
# protection are changed.
unset SKILL_SP_SOLVER_LOAD_CHECKPOINT_PATH
if [[ "$resume_from_solver_v1" == "1" ]]; then
    export SKILL_SP_RESUME_FROM_SOLVER_V1=1
    export SKILL_SP_REUSE_PREPARED_SOLVER_DATA=1
else
    unset SKILL_SP_RESUME_FROM_SOLVER_V1
    export SKILL_SP_REUSE_PREPARED_SOLVER_DATA=0
fi
export SKILL_SP_NUM_ITERATIONS="${SKILL_SP_NUM_ITERATIONS:-5}"
export SKILL_SP_QUESTIONER_MAX_STEPS="${SKILL_SP_QUESTIONER_MAX_STEPS:-5}"
export SKILL_SP_SOLVER_MAX_STEPS="${SKILL_SP_SOLVER_MAX_STEPS:-15}"
export SKILL_SP_PAPER_PROTOCOL=0
export SKILL_SP_VALIDATORS_ENABLED=0
export SKILL_SP_MATERIALIZE_PACKAGES=1
export SKILL_SP_REFINEMENT_OBSERVE_VALIDATORS=0
export SKILL_SP_REFINEMENT_ENABLED=0
export SKILL_SP_REFINEMENT_APPLY=0
export SKILL_SP_RUN_INDUCTION=1

# q_i = softmax(beta * Delta_i).  No heuristic mixture, delayed-utility EMA,
# or Questioner advantage multiplier is allowed in this router mode.
export SKILL_SP_ROUTER_MODE=lookahead_cagrad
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

# Independent capability protection. API_BANK_TRAIN_DATA_DIR may point to a
# disjoint train split; the held-out API-Bank/BFCL prompts are always excluded.
# The 8000-example formal curriculum remains unchanged.
export SKILL_SP_SOLVER_CAGRAD_ENABLED=1
export SKILL_SP_RETENTION_SIZE=256
export SKILL_SP_RETENTION_BATCH_SIZE=16
export SKILL_SP_RETENTION_MODE="${SKILL_SP_RETENTION_MODE:-static_capability}"
export SKILL_SP_CAGRAD_CONFLICT_AVERSION=0.4
# Route only capabilities that remain close enough to the learning frontier,
# and never commit a candidate Solver with negative held-out gain.
export SKILL_SP_LOOKAHEAD_MIN_OBJECTIVE_GAIN="${SKILL_SP_LOOKAHEAD_MIN_OBJECTIVE_GAIN:-0.0}"
export SKILL_SP_LOOKAHEAD_MIN_FRONTIER_SUPPORT=0.25
export SKILL_SP_LOOKAHEAD_MIN_FRONTIER_SKILLS=1
export SKILL_SP_MIN_FRONTIER_SUPPORT_MEAN=0.70
export SKILL_SP_MIN_SKILL_FRONTIER_SUPPORT_MEAN=0.60
export SKILL_SP_MIN_EXPLORE_FRONTIER_SUPPORT_MEAN=0.70
export SKILL_SP_MIN_SKILL_RECORD_FRONTIER_SUPPORT="${SKILL_SP_MIN_SKILL_RECORD_FRONTIER_SUPPORT:-0.0}"
# If the mixed skill/explore curriculum fails the frontier-support gate, keep
# the round alive with the independently generated exploration pool. The
# post-training held-out-gain gate still decides whether the candidate model
# is committed or rolled back.
export SKILL_SP_EXPLORATION_FALLBACK=1
# Do not spend hours on an incompatible questioner output format.  The
# question_generate parser has a Ministral-compatible envelope fallback, and
# this gate records a hard failure if a future model drops below 25% parseable.
export SKILL_SP_MIN_QUESTION_PARSE_RATE="${SKILL_SP_MIN_QUESTION_PARSE_RATE:-0.25}"
export SKILL_SP_WRITE_QUESTION_DIAGNOSTICS="${SKILL_SP_WRITE_QUESTION_DIAGNOSTICS:-1}"
export SKILL_SP_QUESTION_DIAGNOSTICS_EXAMPLES="${SKILL_SP_QUESTION_DIAGNOSTICS_EXAMPLES:-4}"

export SKILL_SP_CAGRAD_STABLE_LOSS_COEF=1.0
export SKILL_SP_CAGRAD_RESCALE=true
export SKILL_SP_CAGRAD_NORMALIZE_GRADIENTS=true

export SKILL_SP_SOLVER_DATASET_SIZE=8000
export SKILL_SP_SOLVER_SKILL_DATA_RATIO=0.5
export SKILL_SP_SOLVER_EXPLORE_DATA_RATIO=0.5
export SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD=4000
export SKILL_SP_EXPLORE_GENERATE_SAMPLES_PER_SHARD=4000
export SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS=10
export SKILL_SP_EXPLORE_DATA_MAX_ATTEMPTS="${SKILL_SP_EXPLORE_DATA_MAX_ATTEMPTS:-64}"
export SKILL_SP_DYNAMIC_TARGET_GROUPS=128
export SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES=256
export SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE=128
export SKILL_SP_SOLVER_ROLLOUT_N=5
export SKILL_SP_SOLVER_PROBE_SAMPLES=10

export SKILL_SP_QUESTIONER_N_GPUS_PER_NODE=4
export SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE=128
export SKILL_SP_QUESTIONER_ROLLOUT_BATCH_SIZE=512
export SKILL_SP_QUESTIONER_ROLLOUT_N=4

export SKILL_SP_MAX_PROMPT_LENGTH="${SKILL_SP_MAX_PROMPT_LENGTH:-8192}"
export SKILL_SP_MAX_RESPONSE_LENGTH="${SKILL_SP_MAX_RESPONSE_LENGTH:-8192}"
export SKILL_SP_GENERATE_MAX_TOKENS="${SKILL_SP_GENERATE_MAX_TOKENS:-8192}"
export SKILL_SP_EVALUATE_MAX_TOKENS="${SKILL_SP_EVALUATE_MAX_TOKENS:-8192}"
export SKILL_SP_REWARD_MAX_TOKENS="${SKILL_SP_REWARD_MAX_TOKENS:-8192}"
export SKILL_SP_BENCHMARK_MAX_TOKENS="${SKILL_SP_BENCHMARK_MAX_TOKENS:-8192}"
export SKILL_SP_BENCHMARK_DATASETS="${SKILL_SP_BENCHMARK_DATASETS:-api_bank,bfcl_simple_python,bfcl_simple_java,bfcl_simple_javascript,bfcl_multiple,bfcl_live_simple,bfcl_live_multiple}"
export SKILL_SP_MAX_NUM_BATCHED_TOKENS="${SKILL_SP_MAX_NUM_BATCHED_TOKENS:-16384}"
export SKILL_SP_QUESTIONER_MAX_RESPONSE_LENGTH="${SKILL_SP_QUESTIONER_MAX_RESPONSE_LENGTH:-8192}"
export SKILL_SP_QUESTIONER_MAX_NUM_BATCHED_TOKENS="${SKILL_SP_QUESTIONER_MAX_NUM_BATCHED_TOKENS:-16384}"

# Resource-only safeguards used by the stable v0 launchers.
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
echo "Starting aggressive Lookahead + Solver CAGrad v0/base run"
echo "Output: $SKILL_SP_OUTPUT_DIR"
echo "Schedule: ${SKILL_SP_NUM_ITERATIONS} rounds, Questioner ${SKILL_SP_QUESTIONER_MAX_STEPS} steps, Solver ${SKILL_SP_SOLVER_MAX_STEPS} steps"
echo "Formal data: 4000 skill + 4000 explore; Q rollout batch 512"
echo "Lookahead: all active skills, probes_per_skill=20, samples=10, beta=4, no memory/heuristic mix"
echo "Solver CAGrad: 112 plastic + 16 retention groups, rollout n=5, c=0.4, retention=${SKILL_SP_RETENTION_MODE}"
echo "Safety: sample frontier min=${SKILL_SP_MIN_SKILL_RECORD_FRONTIER_SUPPORT}; exploration fallback; held-out min gain=${SKILL_SP_LOOKAHEAD_MIN_OBJECTIVE_GAIN}"

train_entry="${SKILL_SP_TRAIN_ENTRY:-$REPO_ROOT/train-tool-call-skill-qwen3-4b.sh}"
if [[ ! -x "$train_entry" ]]; then
    echo "Missing executable training entry: $train_entry" >&2
    exit 1
fi
exec bash "$train_entry"
