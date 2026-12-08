#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/jovyan1/skill-self-play-lookahead"
STORAGE_PATH="${REPO_ROOT}/outputs/qwen3-4b-lookahead-paper-aligned-20260818/Skill-SP"
BASE_MODEL="/home/jovyan1/models/Qwen3-4B-Instruct-2507"
SOLVER_MODEL="${STORAGE_PATH}/models/qwen3-4b-ins_solver_v1/global_step_15/actor/huggingface"
QUESTIONER_MODEL="${STORAGE_PATH}/models/qwen3-4b-ins_questioner_v2/global_step_5/actor/huggingface"

cd "$REPO_ROOT"
source "$REPO_ROOT/activate_env.sh"
export STORAGE_PATH
export WANDB_MODE=offline
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
export SKILL_SP_PAPER_PROTOCOL=1
export SKILL_SP_VALIDATORS_ENABLED=1
export SKILL_SP_REFINEMENT_ENABLED=1
export SKILL_SP_REFINEMENT_APPLY=1
export SKILL_SP_ROUTER_MODE=lookahead
export SKILL_SP_ROUTER_STATE_PATH="${STORAGE_PATH}/skill_library/router_state.json"
export SKILL_SP_LIBRARY_PATH="${STORAGE_PATH}/skill_library/skills.json"
export SKILL_SP_SOLVER_REMOVED_PATH="${STORAGE_PATH}/generated_question/skill_solver_removed_problems.jsonl"
export SKILL_SP_SOLVER_POOL_PATH="${STORAGE_PATH}/generated_question/skill_solver_training_pool.json"
export SKILL_SP_SKILL_SOLVER_POOL_PATH="${STORAGE_PATH}/generated_question/skill_solver_skill_pool.json"
export SKILL_SP_EXPLORE_SOLVER_POOL_PATH="${STORAGE_PATH}/generated_question/skill_solver_explore_pool.json"
export SKILL_SP_REUSE_PREPARED_SOLVER_DATA=1
export SKILL_SP_SOLVER_DATASET_SIZE=8000
export SKILL_SP_DYNAMIC_TARGET_GROUPS=128
export SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES=256
export SKILL_SP_SOLVER_MAX_STEPS=15
export SKILL_SP_SOLVER_SAVE_FREQ=5
export SKILL_SP_SOLVER_SAVE_LIMIT=1
export SKILL_SP_SOLVER_ROLLOUT_N=5
export SKILL_SP_SOLVER_PROBE_SAMPLES=10
export SKILL_SP_SOLVER_ACTOR_GLOBAL_BATCH_SIZE=128
export SKILL_SP_CHECKPOINT_MODEL_ONLY=1
export SKILL_SP_LOOKAHEAD_PROBES_PER_SKILL=20
export SKILL_SP_LOOKAHEAD_NUM_SAMPLES=10
export SKILL_SP_LOOKAHEAD_NUM_SHARDS=2
export SKILL_SP_LOOKAHEAD_HOLDOUT=1
export SKILL_SP_MAX_PROMPT_LENGTH=8192
export SKILL_SP_MAX_RESPONSE_LENGTH=8192
export SKILL_SP_GENERATE_MAX_TOKENS=8192
export SKILL_SP_EVALUATE_MAX_TOKENS=8192
export SKILL_SP_MAX_NUM_BATCHED_TOKENS=16384
export SKILL_SP_TRAINER_EXTRA_ARGS="worker.rollout.deep_gemm_warmup=skip worker.rollout.enable_chunked_prefill=true worker.rollout.enforce_eager=true worker.actor.use_torch_compile=false worker.ref.use_torch_compile=false worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false worker.ref.offload.offload_params=false worker.ref.fsdp.enable_cpu_offload=false"
unset SKILL_SP_ALLOW_INCOMPLETE_SOLVER_DATASET SKILL_SP_SOLVER_LOAD_CHECKPOINT_PATH

exec bash scripts/skill_solver_train.sh \
  "$SOLVER_MODEL" \
  "$QUESTIONER_MODEL" \
  qwen3-4b-ins_solver_v2 \
  1 \
  "$BASE_MODEL" \
  8192 8192 8192 8192 16384 \
  "$BASE_MODEL"
