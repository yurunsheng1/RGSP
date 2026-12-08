#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/jovyan1/skill-self-play-lookahead"
OUTPUT_DIR="$REPO_ROOT/outputs/qwen3-4b-skillsp-heuristic-paper-clean-20260821-r2"
STORAGE_DIR="$OUTPUT_DIR/Skill-SP"
QUESTIONER="$STORAGE_DIR/models/qwen3-4b-ins_questioner_v1/global_step_5/actor/huggingface/model.safetensors"
DATASET="$STORAGE_DIR/datasets/qwen3-4b-ins_solver_v1"

cd "$REPO_ROOT"
source "$REPO_ROOT/activate_env.sh"

[[ -s "$QUESTIONER" ]] || { echo "Missing Q1 model: $QUESTIONER" >&2; exit 1; }
[[ -d "$DATASET" ]] || { echo "Missing prepared Solver v1 dataset: $DATASET" >&2; exit 1; }
[[ ! -d "$STORAGE_DIR/models/qwen3-4b-ins_solver_v1" ]] || {
    echo "Refusing to overwrite an existing Solver v1 model directory." >&2
    exit 1
}

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SKILL_SP_MODEL_ROOT="/home/jovyan1/models"
export SKILL_SP_OUTPUT_DIR="$OUTPUT_DIR"
export STORAGE_PATH="$STORAGE_DIR"
export SKILL_SP_LIBRARY_PATH="$STORAGE_DIR/skill_library/skills.json"
export SKILL_SP_RESUME_FROM_SOLVER_V1=1
export SKILL_SP_REUSE_PREPARED_SOLVER_DATA=1
unset SKILL_SP_SOLVER_LOAD_CHECKPOINT_PATH

export SKILL_SP_NUM_ITERATIONS=5
export SKILL_SP_QUESTIONER_MAX_STEPS=5
export SKILL_SP_SOLVER_MAX_STEPS=15
export SKILL_SP_PAPER_PROTOCOL=1
export SKILL_SP_ROUTER_MODE=heuristic
export SKILL_SP_ROUTER_HEURISTIC_MIX=0.0
export SKILL_SP_ENABLE_QUESTIONER_LOOKAHEAD_WEIGHTING=false
export SKILL_SP_LOOKAHEAD_HOLDOUT=0
export SKILL_SP_VALIDATORS_ENABLED=1
export SKILL_SP_MATERIALIZE_PACKAGES=1
export SKILL_SP_REFINEMENT_ENABLED=1
export SKILL_SP_REFINEMENT_APPLY=1
export SKILL_SP_RUN_INDUCTION=1

export SKILL_SP_SOLVER_DATASET_SIZE=8000
export SKILL_SP_SOLVER_SKILL_DATA_RATIO=0.5
export SKILL_SP_SOLVER_EXPLORE_DATA_RATIO=0.5
export SKILL_SP_SOLVER_GENERATE_SAMPLES_PER_SHARD=4000
export SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS=10
export SKILL_SP_DYNAMIC_TARGET_GROUPS=128
export SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES=256
export SKILL_SP_SOLVER_ROLLOUT_N=5
export SKILL_SP_SOLVER_PROBE_SAMPLES=10
export SKILL_SP_CHECKPOINT_MODEL_ONLY=1

export SKILL_SP_MAX_PROMPT_LENGTH=8192
export SKILL_SP_MAX_RESPONSE_LENGTH=8192
export SKILL_SP_GENERATE_MAX_TOKENS=8192
export SKILL_SP_EVALUATE_MAX_TOKENS=8192
export SKILL_SP_REWARD_MAX_TOKENS=8192
export SKILL_SP_BENCHMARK_MAX_TOKENS=8192
export SKILL_SP_MAX_NUM_BATCHED_TOKENS=16384
export SKILL_SP_QUESTIONER_N_GPUS_PER_NODE=4
export SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE=128
export SKILL_SP_QUESTIONER_ROLLOUT_BATCH_SIZE=512
export SKILL_SP_QUESTIONER_ROLLOUT_N=4

export SKILL_SP_TRAINER_EXTRA_ARGS="worker.rollout.deep_gemm_warmup=skip worker.rollout.enable_chunked_prefill=true worker.rollout.enforce_eager=true worker.actor.use_torch_compile=false worker.ref.use_torch_compile=false worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false worker.ref.offload.offload_params=false worker.ref.fsdp.enable_cpu_offload=false"
export VLLM_DEEP_GEMM_WARMUP=skip
export WANDB_MODE=offline
export MALLOC_ARENA_MAX=2
export TOKENIZERS_PARALLELISM=false

echo "Cleanly rerunning Solver v1 from Step 0 with the existing fixed 8000-sample dataset."
echo "Dynamic refill batches: 256"
exec bash "$REPO_ROOT/train-tool-call-skill-qwen3-4b.sh"
