#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

model_name=${1:?model_name is required}
save_name=${2:?save_name is required}
extra_args=("${@:3}")
gpu_list=${LOGICAL_SKILL_SP_SHARD_GPUS:-"0 1 2 3 4 5 6 7"}
read -r -a gpus <<< "$gpu_list"
max_attempts=${SKILL_SP_VLLM_SHARD_MAX_ATTEMPTS:-3}

: "${STORAGE_PATH:?STORAGE_PATH must be set}"
mkdir -p "$STORAGE_PATH/generated_question"

pids=()
for index in "${!gpus[@]}"; do
  (
    attempt=1
    while [[ "$attempt" -le "$max_attempts" ]]; do
      if CUDA_VISIBLE_DEVICES="${gpus[$index]}" python3 -m question_evaluate.logical_evaluate \
        --model "$model_name" \
        --suffix "$index" \
        --save_name "$save_name" \
        "${extra_args[@]}"; then
        exit 0
      fi
      if [[ "$attempt" -ge "$max_attempts" ]]; then
        exit 1
      fi
      sleep "${SKILL_SP_VLLM_RETRY_DELAY_SECONDS:-30}"
      attempt=$((attempt + 1))
    done
  ) &
  pids[$index]=$!
done

failed=0
for index in "${!gpus[@]}"; do
  if ! wait "${pids[$index]}"; then
    echo "Logical evaluation shard $index failed." >&2
    failed=1
  fi
done
exit "$failed"
