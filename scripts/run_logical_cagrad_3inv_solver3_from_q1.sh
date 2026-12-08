#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

requested_output="${SKILL_SP_OUTPUT_DIR:?launcher must set SKILL_SP_OUTPUT_DIR}"
for env_name in $(compgen -e); do
    case "$env_name" in
        SKILL_SP_*|LOGICAL_SKILL_SP_*|LOGICAL_QUESTIONER_*|QWEN3_4B_MODEL_PATH)
            unset "$env_name"
            ;;
    esac
done
unset PYTHONPATH STORAGE_PATH HUGGINGFACENAME WANDB_PROJECT RAY_ADDRESS

export SKILL_SP_OUTPUT_DIR="$requested_output"
export SKILL_SP_ENV_ROOT=/home/jovyan1/skill-self-play
source "$REPO_ROOT/activate_env.sh"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SKILL_SP_EVAL_GPU=0
export SKILL_SP_MODEL_ROOT=/home/jovyan1/models
export WANDB_MODE=offline
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# Resume exactly at Q1.  S1 is retrained from the base Solver on the frozen
# V1 pool, after which every Questioner and Solver follows the new lineage.
export LOGICAL_SKILL_SP_RESUME_FROM_Q1=1
export LOGICAL_SKILL_SP_REUSE_SOLVER_V1_POOL=1
export LOGICAL_SKILL_SP_SKIP_BASELINE_EVAL=1

# Skill-SP logical protocol.  The sole optimization-budget treatment is three
# Solver steps in every round; Questioner training remains three steps.
export LOGICAL_SKILL_SP_NUM_ITERATIONS=5
export LOGICAL_SKILL_SP_QUESTIONER_ROLLOUT_N=4
export LOGICAL_SKILL_SP_QUESTIONER_MAX_STEPS=3
export LOGICAL_SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE=32
export LOGICAL_QUESTIONER_SEED_MAX_RECORDS=250
export LOGICAL_SKILL_SP_QUESTIONER_SKILL_PROMPT_RATIO=1.0
export LOGICAL_SKILL_SP_SOLVER_MAX_STEPS=3
export LOGICAL_SKILL_SP_SOLVER_ROLLOUT_BATCH_SIZE=128
export LOGICAL_SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE=128
export LOGICAL_SKILL_SP_SOLVER_ROLLOUT_N=5
export LOGICAL_SKILL_SP_SOLVER_PROBE_SAMPLES=10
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

# Treatment: the archived three-invariant retention implementation plus
# normalized two-objective Solver CAGrad.  No other routing/filtering variant.
export LOGICAL_SKILL_SP_SOLVER_CAGRAD_ENABLED=1
export LOGICAL_SKILL_SP_RETENTION_SIZE=256
export LOGICAL_SKILL_SP_RETENTION_COLD_START_SIZE=256
export LOGICAL_SKILL_SP_RETENTION_NATURAL_PROMPT_RATIO=0.5
export LOGICAL_SKILL_SP_RETENTION_BATCH_SIZE=16
export LOGICAL_SKILL_SP_CAGRAD_CONFLICT_AVERSION=0.4
export LOGICAL_SKILL_SP_CAGRAD_STABLE_LOSS_COEF=1.0
export LOGICAL_SKILL_SP_CAGRAD_RESCALE=true
export LOGICAL_SKILL_SP_CAGRAD_NORMALIZE_GRADIENTS=true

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

# 12K generation/reward/training; paper-aligned Table-2 reporting remains 8K.
export SKILL_SP_MAX_PROMPT_LENGTH=8192
export SKILL_SP_MAX_RESPONSE_LENGTH=12288
export LOGICAL_SKILL_SP_GENERATE_MAX_TOKENS=12288
export LOGICAL_SKILL_SP_EVALUATE_MAX_TOKENS=12288
export SKILL_SP_REWARD_MAX_TOKENS=12288
export SKILL_SP_MAX_NUM_BATCHED_TOKENS=20480
export SKILL_SP_MAX_MODEL_LEN=20480
export LOGICAL_SKILL_SP_BENCHMARK_MAX_TOKENS=8192
export LOGICAL_SKILL_SP_BENCHMARK_NUM_SAMPLES=8
export LOGICAL_SKILL_SP_BENCHMARK_TEMPERATURE=1.0
export LOGICAL_SKILL_SP_BENCHMARK_TOP_P=1.0
export LOGICAL_SKILL_SP_BENCHMARK_TOP_K=40
export LOGICAL_SKILL_SP_BENCHMARK_SEED=0

# Fail closed if the launcher accidentally supplied a future library or the
# source snapshot is not the archived three-invariant implementation.
python3 - <<'PY'
import json
import os
from logical_reasoning.retention import RETENTION_FAMILIES

expected = (
    "protocol_compliance",
    "reference_grounding",
    "representation_fidelity",
)
if tuple(RETENTION_FAMILIES) != expected:
    raise SystemExit(f"Expected archived three-invariant retention, got {RETENTION_FAMILIES!r}")
path = os.path.join(os.environ["SKILL_SP_OUTPUT_DIR"], "Skill-SP", "logical_skill_library", "skills.json")
with open(path, "r", encoding="utf-8") as handle:
    skills = json.load(handle)
if len(skills) != 8 or any(int(skill.get("added_iteration", -1)) != 0 for skill in skills):
    raise SystemExit("Q1 start must contain exactly the 8 canonical iteration-0 skills")
PY

export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_DEEP_GEMM_WARMUP=skip
export RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION=0.03
export SKILL_SP_RAY_SPILL_DIR="$SKILL_SP_OUTPUT_DIR/ray_spill"
export RAY_object_spilling_config="{\"type\":\"filesystem\",\"params\":{\"directory_path\":\"$SKILL_SP_RAY_SPILL_DIR\"}}"
export MALLOC_ARENA_MAX=1
export MALLOC_TRIM_THRESHOLD_=131072
export SKILL_SP_TRAINER_EXTRA_ARGS="worker.rollout.deep_gemm_warmup=skip worker.rollout.enable_chunked_prefill=true worker.rollout.enforce_eager=true worker.actor.use_torch_compile=false worker.ref.use_torch_compile=false worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false worker.ref.offload.offload_params=false worker.ref.fsdp.enable_cpu_offload=false"
mkdir -p "$SKILL_SP_RAY_SPILL_DIR"

echo "Starting clean Q1 -> S1..S5 three-step logical lineage"
echo "method=official_skillsp_pool+solver_cagrad+256_three_invariant_anchors"
echo "solver_steps=3 questioner_steps=3 train_tokens=12288 table2_eval_tokens=8192"
echo "initial_library=8 canonical iteration-0 skills; no inherited Solver or future skills"

exec bash "$REPO_ROOT/train-logical-skill-qwen3-4b.sh"
