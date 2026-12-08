#!/usr/bin/env bash
# Five-round nonthinking Qwen3-8B RSI: two-stage controller, async eval,
# skip Base evaluation, rolling accepted checkpoints. Requires --run/--control.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export LOGICAL_SKILL_SP_DIFFICULTY_MODE=controller
export LOGICAL_SKILL_SP_DIFFICULTY_INIT='[4,3,2]'
export LOGICAL_SKILL_SP_DIFFICULTY_TARGET_MIN_SHARE=0.5
export LOGICAL_SKILL_SP_DIFFICULTY_N_MIN=8
export LOGICAL_SKILL_SP_DIFFICULTY_PROB_CURRENT=0.6
export LOGICAL_SKILL_SP_DIFFICULTY_PROB_SAME_GRID_FIXED=0.1
export LOGICAL_SKILL_SP_DIFFICULTY_PROB_HARDER=0.3
export LOGICAL_SKILL_SP_DIFFICULTY_BASE_TOP_K=${LOGICAL_SKILL_SP_DIFFICULTY_BASE_TOP_K:-3}
export LOGICAL_SKILL_SP_DIFFICULTY_HARDER_GRID_WINDOW=${LOGICAL_SKILL_SP_DIFFICULTY_HARDER_GRID_WINDOW:-5}
export LOGICAL_SKILL_SP_CHECKPOINT_KEEP_LATEST_ONLY=1
export LOGICAL_SKILL_SP_SOLVER_MAX_STEPS=15
exec bash "$ROOT/scripts/launch_qwen3_8b_zebra_s_infra.sh" \
    --enable-thinking false --skip-base-eval "$@"
