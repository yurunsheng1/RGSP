#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# Keep the exact r8 clean-lineage policy, but run the requested v0 -> v5
# schedule. The base runner owns the common training/evaluation settings.
export SKILL_SP_NUM_ITERATIONS=5
export SKILL_SP_MIN_SKILL_RECORD_FRONTIER_SUPPORT=0.80
export SKILL_SP_LOOKAHEAD_MIN_OBJECTIVE_GAIN=-1000000000.0

exec bash "$REPO_ROOT/scripts/run_lookahead_cagrad_v0.sh"
