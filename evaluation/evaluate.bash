#!/bin/bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT" || exit 1

export VLLM_DISABLE_COMPILE_CACHE=1
# Evaluation is a single-GPU library call.  vLLM 0.20's V1 multiprocessing
# path can leave a Mistral3 EngineCore waiting forever during initialization
# in this mode; keep the trainer's multiprocessing settings isolated from the
# benchmark evaluator.
export VLLM_DEEP_GEMM_WARMUP="${VLLM_DEEP_GEMM_WARMUP:-skip}"
export VLLM_ENABLE_V1_MULTIPROCESSING="${VLLM_ENABLE_V1_MULTIPROCESSING:-0}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
model_name=$1
benchmark_max_tokens=${2:-${SKILL_SP_BENCHMARK_MAX_TOKENS:-${SKILL_SP_EVALUATE_MAX_TOKENS:-16384}}}
benchmark_num_samples=${SKILL_SP_BENCHMARK_NUM_SAMPLES:-8}
benchmark_datasets=${SKILL_SP_BENCHMARK_DATASETS:-api_bank,bfcl_simple_python,bfcl_simple_java,bfcl_simple_javascript,bfcl_multiple,bfcl_live_simple,bfcl_live_multiple}
api_bank_data_dir="${API_BANK_DATA_DIR:-${REPO_ROOT}/benchmarks/API-Bank}"
eval_timeout_seconds=${SKILL_SP_EVAL_TIMEOUT_SECONDS:-1800}
if ! [[ "$eval_timeout_seconds" =~ ^[1-9][0-9]*$ ]]; then
    echo "SKILL_SP_EVAL_TIMEOUT_SECONDS must be a positive integer, got: $eval_timeout_seconds" >&2
    exit 1
fi

python -m tool_call.validate_api_bank --data_dir "$api_bank_data_dir"

CUDA_VISIBLE_DEVICES="${SKILL_SP_EVAL_GPU:-0}" \
timeout --signal=TERM --kill-after=60 "$eval_timeout_seconds" \
python -m evaluation.generate --model "$model_name" --dataset "$benchmark_datasets" --max_tokens "$benchmark_max_tokens" --num_samples "$benchmark_num_samples" --temperature "${SKILL_SP_BENCHMARK_TEMPERATURE:-1}" --seed "${SKILL_SP_BENCHMARK_SEED:-0}"

python -m evaluation.accuracy_table --model_name "$model_name"
python -m evaluation.accuracy_table --all_models
python -m evaluation.accuracy_table --model_name "$model_name" --raw
python -m evaluation.accuracy_table --all_models --raw

echo "==> All tasks have finished!"
