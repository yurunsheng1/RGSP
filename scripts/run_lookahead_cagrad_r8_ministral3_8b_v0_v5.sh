#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# Exact r8 policy from the completed Qwen run, with only backbone-specific
# runtime settings changed for Ministral-3-8B BF16.
export SKILL_SP_NUM_ITERATIONS=5
export SKILL_SP_MIN_SKILL_RECORD_FRONTIER_SUPPORT=0.80
export SKILL_SP_LOOKAHEAD_MIN_OBJECTIVE_GAIN=-1000000000.0
export SKILL_SP_TRAIN_ENTRY="$REPO_ROOT/train-tool-call-skill-ministral3-8b-bf16.sh"
export MINISTRAL3_MODEL_PATH="${MINISTRAL3_MODEL_PATH:-/home/jovyan1/models/Ministral-3-8B-Instruct-2512-BF16}"

export SKILL_SP_MAX_PROMPT_LENGTH=8192
export SKILL_SP_MAX_RESPONSE_LENGTH=8192
export SKILL_SP_GENERATE_MAX_TOKENS=4096
export SKILL_SP_EVALUATE_MAX_TOKENS=8192
export SKILL_SP_REWARD_MAX_TOKENS=8192
export SKILL_SP_BENCHMARK_MAX_TOKENS=8192
export SKILL_SP_MAX_NUM_BATCHED_TOKENS=16384
export SKILL_SP_MAX_MODEL_LEN=16384
export SKILL_SP_QUESTIONER_MAX_RESPONSE_LENGTH=4096
export SKILL_SP_QUESTIONER_MAX_NUM_BATCHED_TOKENS=12288
export SKILL_SP_QUESTIONER_TEMPERATURE=0.8
export SKILL_SP_QUESTIONER_TOP_P=0.95
export SKILL_SP_QUESTIONER_VAL_TEMPERATURE=0.8
export SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT=1
export MINISTRAL3_ROLLOUT_TENSOR_PARALLEL_SIZE=2
# Keep the single-GPU benchmark evaluator off GPU0, which was the device on
# which the abandoned r4 V1 EngineCore initialization wedged.
export SKILL_SP_EVAL_GPU="${SKILL_SP_EVAL_GPU:-1}"
export SKILL_SP_EVAL_TIMEOUT_SECONDS="${SKILL_SP_EVAL_TIMEOUT_SECONDS:-1800}"

export SKILL_SP_TRAINER_PROJECT_NAME="${SKILL_SP_TRAINER_PROJECT_NAME:-Skill-SP-ministral3-8b-r8}"
export SKILL_SP_TRAINER_EXTRA_ARGS="${SKILL_SP_TRAINER_EXTRA_ARGS:-trainer.project_name=${SKILL_SP_TRAINER_PROJECT_NAME} worker.actor.model.freeze_vision_tower=true worker.actor.padding_free=false worker.actor.ulysses_sequence_parallel_size=1 worker.actor.use_torch_compile=false worker.actor.fsdp.torch_dtype=bf16 worker.rollout.dtype=bf16 worker.rollout.tensor_parallel_size=${MINISTRAL3_ROLLOUT_TENSOR_PARALLEL_SIZE} worker.rollout.enforce_eager=true worker.rollout.enable_chunked_prefill=true worker.rollout.deep_gemm_warmup=skip worker.rollout.limit_images=0 worker.rollout.max_model_len=${SKILL_SP_MAX_MODEL_LEN} worker.actor.offload.offload_params=false worker.actor.offload.offload_optimizer=false worker.ref.offload.offload_params=false worker.ref.fsdp.enable_cpu_offload=false}"

exec bash "$REPO_ROOT/scripts/run_lookahead_cagrad_v0.sh"
