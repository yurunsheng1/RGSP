#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Keep the clean r8 v0 -> v3 treatment fixed except for retention construction.
# v0 bootstraps from capabilities the base model demonstrably solves; every
# later round selects training siblings of the 256 probes with greatest
# historical-best minus current p_hat.
export SKILL_SP_NUM_ITERATIONS=3
export SKILL_SP_QUESTIONER_MAX_STEPS=5
export SKILL_SP_SOLVER_MAX_STEPS=15
export SKILL_SP_MIN_SKILL_RECORD_FRONTIER_SUPPORT=0.80
export SKILL_SP_LOOKAHEAD_MIN_OBJECTIVE_GAIN=-1000000000.0
export SKILL_SP_QUESTIONER_DENSE_REWARD=0
export SKILL_SP_SOLVER_SAVE_FREQ=15
export SKILL_SP_SOLVER_SAVE_LIMIT=1
export SKILL_SP_RAY_NUM_CPUS=64
export SKILL_SP_LOCAL_LOCK_DIR="${SKILL_SP_LOCAL_LOCK_DIR:-/tmp/lookahead-cagrad-forgetting-v0-v3-locks}"

export SKILL_SP_RETENTION_MODE=forgetting_topk
export SKILL_SP_RETENTION_SIZE=256
export SKILL_SP_FORGETTING_BANK_SIZE="${SKILL_SP_FORGETTING_BANK_SIZE:-1024}"
export SKILL_SP_FORGETTING_PROBE_SAMPLES="${SKILL_SP_FORGETTING_PROBE_SAMPLES:-8}"
export SKILL_SP_FORGETTING_NUM_SHARDS="${SKILL_SP_FORGETTING_NUM_SHARDS:-8}"
export SKILL_SP_FORGETTING_EVALUATE_MAX_TOKENS="${SKILL_SP_FORGETTING_EVALUATE_MAX_TOKENS:-2048}"

echo "Clean adaptive-retention lineage: original Qwen3-4B-Instruct-2507 -> Solver v3"
echo "Retention: fixed independent sibling bank=${SKILL_SP_FORGETTING_BANK_SIZE}; observed-forgetting Top-K=${SKILL_SP_RETENTION_SIZE}; p_hat samples=${SKILL_SP_FORGETTING_PROBE_SAMPLES}"
exec bash "$REPO_ROOT/scripts/run_lookahead_cagrad_v0.sh"
