#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Clean v0 -> v3 lineage using the exact policy of the successful r8 Solver v3:
# fixed capability retention, Solver CAGrad, sample-level frontier admission,
# exploration fallback, and effectively disabled post-training gain rollback.
export SKILL_SP_NUM_ITERATIONS=3
export SKILL_SP_QUESTIONER_MAX_STEPS=5
export SKILL_SP_SOLVER_MAX_STEPS=15
export SKILL_SP_MIN_SKILL_RECORD_FRONTIER_SUPPORT=0.80
export SKILL_SP_LOOKAHEAD_MIN_OBJECTIVE_GAIN=-1000000000.0
export SKILL_SP_QUESTIONER_DENSE_REWARD=0
export SKILL_SP_SOLVER_SAVE_FREQ=15
export SKILL_SP_SOLVER_SAVE_LIMIT=1
export SKILL_SP_RAY_NUM_CPUS=64
export SKILL_SP_LOCAL_LOCK_DIR="${SKILL_SP_LOCAL_LOCK_DIR:-/tmp/lookahead-cagrad-r8-clean-v0-v3-locks}"

echo "Clean lineage policy: r8 sample-frontier, threshold=0.8, post-training gain rollback disabled"
echo "Lineage source: original Qwen3-4B-Instruct-2507 (no inherited run artifacts)"
exec bash "$REPO_ROOT/scripts/run_lookahead_cagrad_v0.sh"
