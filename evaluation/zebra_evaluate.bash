#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

model_name=${1:?model_name is required}
max_tokens=${2:-${LOGICAL_SKILL_SP_BENCHMARK_MAX_TOKENS:-8192}}
num_samples=${LOGICAL_SKILL_SP_BENCHMARK_NUM_SAMPLES:-8}
temperature=${LOGICAL_SKILL_SP_BENCHMARK_TEMPERATURE:-1.0}
top_p=${LOGICAL_SKILL_SP_BENCHMARK_TOP_P:-1.0}
top_k=${LOGICAL_SKILL_SP_BENCHMARK_TOP_K:-40}
seed=${LOGICAL_SKILL_SP_BENCHMARK_SEED:-0}
dataset_args=()
if [[ -n "${LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH:-}" ]]; then
  dataset_args=(--dataset_path "$LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH")
fi
private_dataset_args=()
if [[ -n "${LOGICAL_SKILL_SP_ZEBRA_PRIVATE_DATASET_PATH:-}" ]]; then
  private_dataset_args=(--private_dataset_path "$LOGICAL_SKILL_SP_ZEBRA_PRIVATE_DATASET_PATH")
fi

CUDA_VISIBLE_DEVICES="${SKILL_SP_EVAL_GPU:-0}" \
python3 -m evaluation.zebra_generate \
  --model "$model_name" \
  --max_tokens "$max_tokens" \
  --num_samples "$num_samples" \
  --temperature "$temperature" \
  --top_p "$top_p" \
  --top_k "$top_k" \
  --seed "$seed" \
  "${dataset_args[@]}" \
  "${private_dataset_args[@]}"

python3 -m evaluation.zebra_accuracy_table --model_name "$model_name"
python3 -m evaluation.zebra_accuracy_table --all_models
python3 -m evaluation.zebra_accuracy_table --model_name "$model_name" --detail
python3 -m evaluation.zebra_accuracy_table --all_models --detail
python3 -m evaluation.zebra_accuracy_table --all_models --paper_table2
