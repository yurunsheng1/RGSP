#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

base_model=${1:-${QWEN3_4B_MODEL_PATH:-${SKILL_SP_MODEL_ROOT:?SKILL_SP_MODEL_ROOT must be set}/Qwen3-4B-Instruct-2507}}
model_abbr=${2:-qwen3-4b-ins}

export STORAGE_PATH="${STORAGE_PATH:-${SKILL_SP_OUTPUT_DIR:?SKILL_SP_OUTPUT_DIR must be set}/Skill-SP}"
export HUGGINGFACENAME="${HUGGINGFACENAME:-skill-sp}"
export WANDB_PROJECT="${WANDB_PROJECT:-Skill-SP-logical-${model_abbr}}"
export SKILL_SP_TRAINER_PROJECT_NAME="${SKILL_SP_TRAINER_PROJECT_NAME:-$WANDB_PROJECT}"
export VLLM_DEEP_GEMM_WARMUP=${VLLM_DEEP_GEMM_WARMUP:-skip}
export SKILL_SP_TRAINER_EXTRA_ARGS="${SKILL_SP_TRAINER_EXTRA_ARGS:-trainer.project_name=${SKILL_SP_TRAINER_PROJECT_NAME} worker.rollout.deep_gemm_warmup=${VLLM_DEEP_GEMM_WARMUP}}"

unset SKILL_SP_ENABLED SKILL_SP_LIBRARY_PATH
unset SKILL_SP_DYNAMIC_SAMPLING SKILL_SP_SOLVER_POOL_PATH SKILL_SP_SOLVER_REMOVED_PATH

export SKILL_SP_MAX_PROMPT_LENGTH=${SKILL_SP_MAX_PROMPT_LENGTH:-8192}
export SKILL_SP_MAX_RESPONSE_LENGTH=${SKILL_SP_MAX_RESPONSE_LENGTH:-8192}
export LOGICAL_SKILL_SP_GENERATE_MAX_TOKENS=${LOGICAL_SKILL_SP_GENERATE_MAX_TOKENS:-$SKILL_SP_MAX_RESPONSE_LENGTH}
export LOGICAL_SKILL_SP_EVALUATE_MAX_TOKENS=${LOGICAL_SKILL_SP_EVALUATE_MAX_TOKENS:-$SKILL_SP_MAX_RESPONSE_LENGTH}
export SKILL_SP_REWARD_MAX_TOKENS=${SKILL_SP_REWARD_MAX_TOKENS:-$SKILL_SP_MAX_RESPONSE_LENGTH}
export LOGICAL_SKILL_SP_BENCHMARK_MAX_TOKENS=${LOGICAL_SKILL_SP_BENCHMARK_MAX_TOKENS:-$LOGICAL_SKILL_SP_EVALUATE_MAX_TOKENS}
export SKILL_SP_MAX_NUM_BATCHED_TOKENS=${SKILL_SP_MAX_NUM_BATCHED_TOKENS:-$((SKILL_SP_MAX_PROMPT_LENGTH + SKILL_SP_MAX_RESPONSE_LENGTH))}
export SKILL_SP_MAX_MODEL_LEN=${SKILL_SP_MAX_MODEL_LEN:-$((SKILL_SP_MAX_PROMPT_LENGTH + SKILL_SP_MAX_RESPONSE_LENGTH))}
export SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT=${SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT:-1}
export LOGICAL_QUESTIONER_SEED_MAX_RECORDS=${LOGICAL_QUESTIONER_SEED_MAX_RECORDS:-250}
export LOGICAL_SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE=${LOGICAL_SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE:-32}
export LOGICAL_SKILL_SP_QUESTIONER_MAX_STEPS=${LOGICAL_SKILL_SP_QUESTIONER_MAX_STEPS:-3}
export LOGICAL_SKILL_SP_SOLVER_ROLLOUT_BATCH_SIZE=${LOGICAL_SKILL_SP_SOLVER_ROLLOUT_BATCH_SIZE:-128}
export LOGICAL_SKILL_SP_SOLVER_DATASET_SIZE=${LOGICAL_SKILL_SP_SOLVER_DATASET_SIZE:-1920}
export LOGICAL_SKILL_SP_GENERATE_SAMPLES_PER_SHARD=${LOGICAL_SKILL_SP_GENERATE_SAMPLES_PER_SHARD:-500}
export LOGICAL_SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS=${LOGICAL_SKILL_SP_SOLVER_DATA_MAX_ATTEMPTS:-10}
export LOGICAL_SKILL_SP_SOLVER_MAX_STEPS=${LOGICAL_SKILL_SP_SOLVER_MAX_STEPS:-10}
export LOGICAL_SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES=${LOGICAL_SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES:-5}
num_iterations=${LOGICAL_SKILL_SP_NUM_ITERATIONS:-5}
resume_from_q1=${LOGICAL_SKILL_SP_RESUME_FROM_Q1:-0}

if ! [[ "$num_iterations" =~ ^[1-9][0-9]*$ ]]; then
  echo "LOGICAL_SKILL_SP_NUM_ITERATIONS must be a positive integer, got: $num_iterations" >&2
  exit 1
fi
if ! [[ "$LOGICAL_SKILL_SP_QUESTIONER_MAX_STEPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "LOGICAL_SKILL_SP_QUESTIONER_MAX_STEPS must be a positive integer, got: $LOGICAL_SKILL_SP_QUESTIONER_MAX_STEPS" >&2
  exit 1
fi
if [[ "$resume_from_q1" != "0" && "$resume_from_q1" != "1" ]]; then
  echo "LOGICAL_SKILL_SP_RESUME_FROM_Q1 must be 0 or 1, got: $resume_from_q1" >&2
  exit 1
fi

export LOGICAL_SKILL_SP_ENABLED=1
export LOGICAL_SKILL_SP_LIBRARY_PATH="${LOGICAL_SKILL_SP_LIBRARY_PATH:-${STORAGE_PATH}/logical_skill_library/skills.json}"
export LOGICAL_SKILL_SP_MATERIALIZE_PACKAGES=${LOGICAL_SKILL_SP_MATERIALIZE_PACKAGES:-1}
export LOGICAL_SKILL_SP_QUESTIONER_SKILL_PROMPT_RATIO=${LOGICAL_SKILL_SP_QUESTIONER_SKILL_PROMPT_RATIO:-1.0}
export LOGICAL_SKILL_SP_RUN_INDUCTION=${LOGICAL_SKILL_SP_RUN_INDUCTION:-1}
export LOGICAL_SKILL_SP_CURRICULUM_STAGE=${LOGICAL_SKILL_SP_CURRICULUM_STAGE:-full-mix}
questioner_script=scripts/skill_logical_questioner_train_penalty.sh
solver_script=scripts/skill_logical_solver_train.sh
experiment_prefix="${model_abbr}_skill_logical"

mkdir -p \
  "$STORAGE_PATH/evaluation" \
  "$STORAGE_PATH/models" \
  "$STORAGE_PATH/datasets" \
  "$STORAGE_PATH/generated_question" \
  "$STORAGE_PATH/temp_results"

echo "Logical reasoning mode: skill"
echo "Model: $base_model"
echo "Experiment prefix: $experiment_prefix"
echo "Iterations: $num_iterations"
echo "Logical questioner seed max records: $LOGICAL_QUESTIONER_SEED_MAX_RECORDS"
echo "Logical questioner global batch size: $LOGICAL_SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE"
echo "Logical questioner max steps: $LOGICAL_SKILL_SP_QUESTIONER_MAX_STEPS"
echo "Logical solver rollout batch size: $LOGICAL_SKILL_SP_SOLVER_ROLLOUT_BATCH_SIZE"
echo "Logical solver dataset size: $LOGICAL_SKILL_SP_SOLVER_DATASET_SIZE"
echo "Logical generate samples per shard: $LOGICAL_SKILL_SP_GENERATE_SAMPLES_PER_SHARD"
echo "Logical solver max steps: $LOGICAL_SKILL_SP_SOLVER_MAX_STEPS"
echo "Logical dynamic max refill batches: $LOGICAL_SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES"

if [[ "${LOGICAL_SKILL_SP_SKIP_BASELINE_EVAL:-0}" == "1" ]]; then
  echo "Skipping known base/v0 ZebraLogic baseline evaluation"
else
  bash evaluation/zebra_evaluate.bash "$base_model" "$LOGICAL_SKILL_SP_BENCHMARK_MAX_TOKENS"
fi

solver_model="$base_model"
questioner_model="$base_model"
for ((iteration = 1; iteration <= num_iterations; iteration++)); do
  current_iteration=$((iteration - 1))
  export SKILL_SP_ITERATION="$current_iteration"
  questioner_name="${experiment_prefix}_questioner_v${iteration}"
  solver_name="${experiment_prefix}_solver_v${iteration}"

  if [[ "$resume_from_q1" == "1" && "$iteration" -eq 1 ]]; then
    questioner_model="${STORAGE_PATH}/models/${questioner_name}/global_step_${LOGICAL_SKILL_SP_QUESTIONER_MAX_STEPS}/actor/huggingface"
    if [[ ! -s "$questioner_model/config.json" ]] || ! find "$questioner_model" -maxdepth 1 -name '*.safetensors' -size +0c -print -quit | grep -q .; then
      echo "Cannot resume from Q1; checkpoint is incomplete: $questioner_model" >&2
      exit 1
    fi
    echo "Reusing completed Questioner v1 checkpoint: $questioner_model"
  else
    bash "$questioner_script" \
      "$solver_model" \
      "$questioner_model" \
      "$questioner_name" \
      "$SKILL_SP_MAX_PROMPT_LENGTH" \
      "$SKILL_SP_MAX_RESPONSE_LENGTH" \
      "$SKILL_SP_REWARD_MAX_TOKENS" \
      "$SKILL_SP_MAX_NUM_BATCHED_TOKENS"

    questioner_model="${STORAGE_PATH}/models/${questioner_name}/global_step_${LOGICAL_SKILL_SP_QUESTIONER_MAX_STEPS}/actor/huggingface"
  fi
  bash "$solver_script" \
    "$solver_model" \
    "$questioner_model" \
    "$solver_name" \
    "$SKILL_SP_MAX_PROMPT_LENGTH" \
    "$SKILL_SP_MAX_RESPONSE_LENGTH" \
    "$LOGICAL_SKILL_SP_GENERATE_MAX_TOKENS" \
    "$LOGICAL_SKILL_SP_EVALUATE_MAX_TOKENS" \
    "$SKILL_SP_MAX_NUM_BATCHED_TOKENS"

  solver_model="${STORAGE_PATH}/models/${solver_name}/global_step_${LOGICAL_SKILL_SP_SOLVER_MAX_STEPS}/actor/huggingface"
done
