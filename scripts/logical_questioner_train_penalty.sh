#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

solver_model_path=${1:?solver model path is required}
questioner_model_path=${2:?questioner model path is required}
save_path=${3:?save path is required}
max_prompt_length=${4:-${SKILL_SP_MAX_PROMPT_LENGTH:-8192}}
max_response_length=${5:-${SKILL_SP_MAX_RESPONSE_LENGTH:-8192}}
reward_max_tokens=${6:-${SKILL_SP_REWARD_MAX_TOKENS:-$max_response_length}}
max_num_batched_tokens=${7:-${SKILL_SP_MAX_NUM_BATCHED_TOKENS:-$((max_prompt_length + max_response_length))}}
questioner_data_dir=${LOGICAL_QUESTIONER_SEED_DATA_DIR:-${STORAGE_PATH}/datasets/zebra_logic_seed}
questioner_seed_max_records=${LOGICAL_QUESTIONER_SEED_MAX_RECORDS:-250}
questioner_global_batch_size=${LOGICAL_SKILL_SP_QUESTIONER_GLOBAL_BATCH_SIZE:-32}
questioner_max_steps=${LOGICAL_SKILL_SP_QUESTIONER_MAX_STEPS:-3}
questioner_rollout_n=${LOGICAL_SKILL_SP_QUESTIONER_ROLLOUT_N:-4}
questioner_val_before_train=${LOGICAL_SKILL_SP_QUESTIONER_VAL_BEFORE_TRAIN:-true}
train_gpus=${LOGICAL_SKILL_SP_TRAIN_GPUS:-0,1,2,3}
train_gpu_count=$(awk -F, '{print NF}' <<< "$train_gpus")

: "${STORAGE_PATH:?STORAGE_PATH must be set}"

source scripts/trainer_extra_args.sh

export SKILL_SP_LOCAL_LOCK_DIR="${SKILL_SP_LOCAL_LOCK_DIR:-${TMPDIR:-/tmp}/skill-sp-skill-library-locks}"
export SKILL_SP_JSON_WRITE_MODE="${SKILL_SP_JSON_WRITE_MODE:-direct}"
export SKILL_SP_LIBRARY_READ_ATTEMPTS="${SKILL_SP_LIBRARY_READ_ATTEMPTS:-10}"
export SKILL_SP_PACKAGE_READ_ATTEMPTS="${SKILL_SP_PACKAGE_READ_ATTEMPTS:-10}"

if ! [[ "$questioner_max_steps" =~ ^[1-9][0-9]*$ ]]; then
  echo "LOGICAL_SKILL_SP_QUESTIONER_MAX_STEPS must be a positive integer, got: $questioner_max_steps" >&2
  exit 1
fi
if ! [[ "$questioner_rollout_n" =~ ^[1-9][0-9]*$ ]]; then
  echo "LOGICAL_SKILL_SP_QUESTIONER_ROLLOUT_N must be a positive integer, got: $questioner_rollout_n" >&2
  exit 1
fi

if [[ ! -d "$questioner_data_dir" ]]; then
  if [[ "${LOGICAL_SKILL_SP_SYNTHETIC_QUESTIONER_SEED:-0}" == "1" ]]; then
    python3 - "$questioner_data_dir" "$questioner_seed_max_records" <<'SEED'
import sys
from datasets import Dataset, DatasetDict
n=int(sys.argv[2])
DatasetDict({'train':Dataset.from_dict({'system':['']*n,'user':['Generate a fresh synthetic logic-grid task.']*n,'answer':['']*n})}).save_to_disk(sys.argv[1])
SEED
  else
    python3 scripts/prepare_zebra_dataset.py --output "$questioner_data_dir" --allow_masked_solutions --max_records "$questioner_seed_max_records"
  fi
fi

export LOGICAL_SKILL_SP_CURRICULUM_STAGE="${LOGICAL_SKILL_SP_CURRICULUM_STAGE:-full-mix}"
export LOGICAL_SKILL_SP_LIBRARY_PATH=$(
  python3 -c 'import sys; from logical_reasoning.skills import ensure_logical_skill_library; print(ensure_logical_skill_library(sys.argv[1] or None))' \
    "${LOGICAL_SKILL_SP_LIBRARY_PATH:-}"
)
format_prompt=./examples/format_prompt/skill_logical_questioner.jinja

export RUN_ID=${RUN_ID:-$(date +%s%N)}
export SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT=1
export SKILL_SP_MAX_PROMPT_LENGTH="$max_prompt_length"
export SKILL_SP_MAX_RESPONSE_LENGTH="$max_response_length"
export SKILL_SP_MAX_NUM_BATCHED_TOKENS="$max_num_batched_tokens"
runtime_dir="${TMPDIR:-/tmp}/skill-sp-vllm-${RUN_ID}"

cleanup_vllm() {
  shopt -s nullglob
  for pid_file in "$runtime_dir"/service_*.pid; do
    pid=$(cat "$pid_file")
    kill -TERM -- "-${pid}" 2>/dev/null || true
    sleep 1
    kill -KILL -- "-${pid}" 2>/dev/null || true
  done
}
trap cleanup_vllm EXIT

bash vllm_service_init/start.sh "$solver_model_path" "$RUN_ID" "$reward_max_tokens"
print_trainer_extra_args

CUDA_VISIBLE_DEVICES="$train_gpus" python3 -m verl.trainer.main \
  config=examples/config.yaml \
  data.train_files="${questioner_data_dir}@train" \
  data.val_files="${questioner_data_dir}@train" \
  data.max_prompt_length="$max_prompt_length" \
  data.max_response_length="$max_response_length" \
  data.rollout_batch_size="$questioner_global_batch_size" \
  data.format_prompt="$format_prompt" \
  data.filter_overlong_prompts=false \
  worker.actor.model.model_path="$questioner_model_path" \
  worker.reward.reward_function=./examples/reward_function/logical_questioner.py:compute_score \
  worker.rollout.n="$questioner_rollout_n" \
  worker.rollout.max_num_batched_tokens="$max_num_batched_tokens" \
  worker.actor.global_batch_size="$questioner_global_batch_size" \
  worker.actor.micro_batch_size_per_device_for_update=1 \
  worker.actor.micro_batch_size_per_device_for_experience=1 \
  trainer.experiment_name="$save_path" \
  trainer.save_checkpoint_path="${STORAGE_PATH}/models/$save_path" \
  trainer.total_epochs=1000 \
  trainer.max_steps="$questioner_max_steps" \
  trainer.val_freq=-1 \
  trainer.val_before_train="$questioner_val_before_train" \
  trainer.n_gpus_per_node="$train_gpu_count" \
  trainer.save_freq="$questioner_max_steps" \
  trainer.save_limit=1 \
  "${SKILL_SP_TRAINER_EXTRA_ARGS_ARRAY[@]}" \
  trainer.val_generations_to_log=${WANDB_GENERATIONS_TO_LOG:-16}

python3 scripts/model_merger.py --local_dir "${STORAGE_PATH}/models/$save_path/global_step_${questioner_max_steps}/actor"
