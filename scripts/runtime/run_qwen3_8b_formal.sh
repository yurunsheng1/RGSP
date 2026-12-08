#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/runtime/runtime_env.sh"

export SKILL_SP_OUTPUT_DIR="${SKILL_SP_FORMAL_OUTPUT_DIR:-$ROOT/runs/qwen3-8b-lookahead-cagrad-formal}"
export WANDB_PROJECT="${WANDB_PROJECT:-skill-rsi-qwen3-8b-formal}"
exec bash "$ROOT/scripts/runtime/run_qwen3_8b_method.sh"
