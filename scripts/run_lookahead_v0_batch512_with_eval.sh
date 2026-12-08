#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Keep the training script unchanged and append the requested test evaluation
# after Solver v2 is merged.  The inner script's exec only replaces this
# child's shell; control returns here when training exits.
bash "$REPO_ROOT/scripts/run_lookahead_v0_batch512.sh"

SOLVER_V2_MODEL="$SKILL_SP_OUTPUT_DIR/Skill-SP/models/qwen3-4b-ins_solver_v2/global_step_${SKILL_SP_SOLVER_MAX_STEPS:-15}/actor/huggingface"
if [[ -s "$SOLVER_V2_MODEL/config.json" && -s "$SOLVER_V2_MODEL/model.safetensors" ]]; then
    export STORAGE_PATH="$SKILL_SP_OUTPUT_DIR/Skill-SP"
    export SKILL_SP_BENCHMARK_NUM_SAMPLES="${SKILL_SP_BENCHMARK_NUM_SAMPLES:-8}"
    export SKILL_SP_BENCHMARK_DATASETS="${SKILL_SP_BENCHMARK_DATASETS:-api_bank,bfcl_simple_python,bfcl_simple_java,bfcl_simple_javascript,bfcl_multiple,bfcl_live_simple,bfcl_live_multiple}"
    echo "Starting Solver v2 test-set evaluation: datasets=$SKILL_SP_BENCHMARK_DATASETS samples=$SKILL_SP_BENCHMARK_NUM_SAMPLES"
    SKILL_SP_EVAL_GPU="${SKILL_SP_EVAL_GPU:-0}" bash "$REPO_ROOT/evaluation/evaluate.bash" "$SOLVER_V2_MODEL" "${SKILL_SP_BENCHMARK_MAX_TOKENS:-8192}" || \
        echo "WARNING: Solver v2 test-set evaluation failed; training artifacts remain valid."
else
    echo "WARNING: Solver v2 checkpoint missing; skipping test-set evaluation."
fi
