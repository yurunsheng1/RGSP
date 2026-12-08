#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

export SKILL_SP_TRAIN_ENTRY="$ROOT/train-tool-call-skill-qwen3-8b.sh"
export SKILL_SP_NUM_ITERATIONS="${SKILL_SP_NUM_ITERATIONS:-5}"
export SKILL_SP_MIN_SKILL_RECORD_FRONTIER_SUPPORT="${SKILL_SP_MIN_SKILL_RECORD_FRONTIER_SUPPORT:-0.80}"
export SKILL_SP_LOOKAHEAD_MIN_OBJECTIVE_GAIN="${SKILL_SP_LOOKAHEAD_MIN_OBJECTIVE_GAIN:--1000000000.0}"
# FlashAttention is optional on this cluster.  vLLM uses FlashInfer for
# rollout, while Transformers FSDP workers use SDPA when flash-attn is absent.
export SKILL_SP_TRAINER_EXTRA_ARGS="${SKILL_SP_TRAINER_EXTRA_ARGS:-} worker.actor.model.attn_implementation=sdpa"
exec bash "$ROOT/scripts/run_lookahead_cagrad_v0.sh"
