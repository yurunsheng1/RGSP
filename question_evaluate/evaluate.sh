#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

model_name=${1:?model_name is required}
save_name=${2:?save_name is required}
extra_args=("${@:3}")

: "${STORAGE_PATH:?STORAGE_PATH must be set}"
mkdir -p "$STORAGE_PATH/generated_question"

pids=()
max_attempts=${SKILL_SP_VLLM_SHARD_MAX_ATTEMPTS:-3}
retry_delay_seconds=${SKILL_SP_VLLM_RETRY_DELAY_SECONDS:-30}
retry_jitter_seconds=${SKILL_SP_VLLM_RETRY_JITTER_SECONDS:-10}
num_shards=${SKILL_SP_EVALUATE_NUM_SHARDS:-8}

for numeric_var in max_attempts retry_delay_seconds retry_jitter_seconds num_shards; do
  if ! [[ "${!numeric_var}" =~ ^[0-9]+$ ]]; then
    echo "$numeric_var must be a non-negative integer, got: ${!numeric_var}" >&2
    exit 1
  fi
done
if [[ "$max_attempts" -le 0 ]]; then
  echo "SKILL_SP_VLLM_SHARD_MAX_ATTEMPTS must be positive, got: $max_attempts" >&2
  exit 1
fi
if [[ "$num_shards" -le 0 || "$num_shards" -gt 8 ]]; then
  echo "SKILL_SP_EVALUATE_NUM_SHARDS must be between 1 and 8, got: $num_shards" >&2
  exit 1
fi

run_evaluation_shard() {
  local shard=$1
  local attempt=1
  local status=0
  local sleep_seconds=0

  while [[ "$attempt" -le "$max_attempts" ]]; do
    echo "Evaluation task $shard attempt $attempt/$max_attempts starting."
    set +e
    SKILL_SP_VLLM_SERIALIZE_ENGINE_INIT=0 VLLM_PORT="$((24000 + shard * 100))" CUDA_VISIBLE_DEVICES=$shard python3 question_evaluate/evaluate.py --model "$model_name" --suffix "$shard" --save_name "$save_name" "${extra_args[@]}"
    status=$?
    set -e
    if [[ "$status" -eq 0 ]]; then
      echo "Evaluation task $shard finished on attempt $attempt/$max_attempts."
      return 0
    fi

    echo "Evaluation task $shard attempt $attempt/$max_attempts failed with exit code $status." >&2
    if [[ "$attempt" -ge "$max_attempts" ]]; then
      return "$status"
    fi

    sleep_seconds="$retry_delay_seconds"
    if [[ "$retry_jitter_seconds" -gt 0 ]]; then
      sleep_seconds=$((sleep_seconds + RANDOM % (retry_jitter_seconds + 1)))
    fi
    echo "Retrying evaluation task $shard in ${sleep_seconds}s." >&2
    sleep "$sleep_seconds"
    attempt=$((attempt + 1))
  done

  return 1
}

# Keep every requested shard and its GPU/seed mapping; schedule in waves.
max_concurrent=${SKILL_SP_INFERENCE_MAX_CONCURRENT_SHARDS:-4}
[[ "$max_concurrent" =~ ^[1-8]$ ]] || { echo "Invalid inference concurrency: $max_concurrent" >&2; exit 1; }
failed=0
for ((i=0; i<num_shards; i++)); do
  run_evaluation_shard "$i" & pids+=("$!")
  if (( ${#pids[@]} >= max_concurrent )); then
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    pids=()
    [[ "$failed" -eq 0 ]] || exit 1
  fi
done
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[[ "$failed" -eq 0 ]] || exit 1
