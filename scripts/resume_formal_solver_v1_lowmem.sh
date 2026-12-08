#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/jovyan1/skill-self-play-lookahead"
OUTPUT_DIR="${REPO_ROOT}/outputs/qwen3-4b-hybrid-lookahead-formal-fullstate-20260819"
STORAGE_DIR="${OUTPUT_DIR}/Skill-SP"

cd "$REPO_ROOT"
source "$REPO_ROOT/activate_env.sh"

export SKILL_SP_OUTPUT_DIR="$OUTPUT_DIR"
export STORAGE_PATH="$STORAGE_DIR"
export SKILL_SP_LIBRARY_PATH="$STORAGE_DIR/skill_library/skills.json"
export SKILL_SP_ROUTER_STATE_PATH="$STORAGE_DIR/skill_library/router_state.json"
export SKILL_SP_RESUME_FROM_SOLVER_V1=1
export SKILL_SP_REUSE_PREPARED_SOLVER_DATA=1
unset SKILL_SP_SOLVER_LOAD_CHECKPOINT_PATH

export SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES=256
export SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS=20
export SKILL_SP_ROUTER_MODE=lookahead
export SKILL_SP_ROUTER_HEURISTIC_MIX=0.25
export SKILL_SP_PAPER_PROTOCOL=1
export SKILL_SP_VALIDATORS_ENABLED=1
export SKILL_SP_REFINEMENT_ENABLED=1
export SKILL_SP_REFINEMENT_APPLY=1
export SKILL_SP_NUM_ITERATIONS=5
export SKILL_SP_QUESTIONER_MAX_STEPS=5
export SKILL_SP_SOLVER_MAX_STEPS=15
export SKILL_SP_SOLVER_SAVE_FREQ=5
export SKILL_SP_SOLVER_SAVE_LIMIT=1
export SKILL_SP_SOLVER_DATASET_SIZE=8000
export SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE=128
export SKILL_SP_DYNAMIC_TARGET_GROUPS=128
export SKILL_SP_LOOKAHEAD_PROBES_PER_SKILL=20
export SKILL_SP_LOOKAHEAD_NUM_SAMPLES=10
export SKILL_SP_LOOKAHEAD_NUM_SHARDS=2
export SKILL_SP_LOOKAHEAD_HOLDOUT=1
export SKILL_SP_USE_QUALITY=1
export SKILL_SP_USE_EXPLORATION=1
export SKILL_SP_USE_DECAY=0
export SKILL_SP_CHECKPOINT_MODEL_ONLY=0
export SKILL_SP_BENCHMARK_DATASETS=api_bank,bfcl_simple_python,bfcl_simple_java,bfcl_simple_javascript,bfcl_live_simple
export WANDB_MODE=offline
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MALLOC_ARENA_MAX=2
export TOKENIZERS_PARALLELISM=false

echo "Resuming the formal run at Solver v1 Step 0 with prepared data."
echo "Checkpoint mode: full optimizer, sequential low-memory save/load."
exec bash "$REPO_ROOT/run-lookahead-ram-safe.sh"
