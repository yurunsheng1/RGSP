#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/home/jovyan1/skill-self-play-lookahead"
RUN_ROOT="${SKILL_SP_RUN_ROOT:-/home/jovyan1/skillsp-official-runs/qwen3-4b-lookahead-cagrad-20260826-r6-retention-quota-frontier-fallback-full-eval}"
STORAGE_PATH="$RUN_ROOT/Skill-SP"
BASELINE_ROOT="/home/jovyan1/skillsp-official-runs/qwen3-4b-skillsp-official-bb693c8-20260821-r3/Skill-SP"

cd "$REPO_ROOT"
source "$REPO_ROOT/activate_env.sh"

if [[ ! -s "$RUN_ROOT/final_accepted_solver.txt" ]]; then
    echo "Corrected CAGrad run has no final accepted Solver: $RUN_ROOT" >&2
    exit 1
fi
if [[ "$(<"$RUN_ROOT/exit_code")" != "0" ]]; then
    echo "Corrected CAGrad run did not finish successfully; refusing baseline comparison." >&2
    exit 1
fi

export STORAGE_PATH
export SKILL_SP_OUTPUT_DIR="$RUN_ROOT"
export API_BANK_DATA_DIR="$REPO_ROOT/benchmarks/API-Bank"
export SKILL_SP_BENCHMARK_MAX_TOKENS=8192
export SKILL_SP_BENCHMARK_NUM_SAMPLES=8
export SKILL_SP_BENCHMARK_DATASETS=api_bank,bfcl_simple_python,bfcl_simple_java,bfcl_simple_javascript,bfcl_multiple,bfcl_live_simple,bfcl_live_multiple
export SKILL_SP_EVAL_GPU="${SKILL_SP_EVAL_GPU:-0}"
export WANDB_MODE="${WANDB_MODE:-offline}"

echo "Re-evaluating Skill-SP baseline with the exact r6 evaluator and seven-task protocol"
for i in 1 2 3; do
    model="$BASELINE_ROOT/models/qwen3-4b-ins_solver_v${i}/global_step_15/actor/huggingface"
    if [[ ! -s "$model/model.safetensors" ]]; then
        echo "Missing Skill-SP baseline Solver v${i}: $model" >&2
        exit 1
    fi
    echo "Evaluating Skill-SP Solver v${i}: $model"
    bash evaluation/evaluate.bash "$model" 8192
done

echo "Fair comparison summary: $STORAGE_PATH/evaluation/accuracy_summary.md"
