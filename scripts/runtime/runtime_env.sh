#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WANDB_ENV="$ROOT/.wandb.local.env"
if [[ ! -f "$WANDB_ENV" ]]; then
  echo "Missing private W&B environment: $WANDB_ENV" >&2
  exit 1
fi
set -a
source "$WANDB_ENV"
set +a

MODEL_CACHE=/data/hf/hub/models--Qwen--Qwen3-8B
MODEL_REVISION="$(tr -d '\n' < "$MODEL_CACHE/refs/main")"
export QWEN3_8B_MODEL_PATH="$MODEL_CACHE/snapshots/$MODEL_REVISION"
export API_BANK_DATA_DIR="$ROOT/benchmarks/API-Bank"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export WANDB_MODE="${WANDB_MODE:-online}"
export HF_HOME="${HF_HOME:-/data/hf}"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# The NCCL 2.21 wheel pulled in by torch 2.6 crashes in ncclTopoGetLocal on
# the H20Z nodes.  Keep the known-good NCCL build inside this repository so
# runs do not depend on a neighbouring checkout.
NCCL_OVERRIDE_LIB="$ROOT/vendor/nccl-2.27.7/lib/libnccl.so.2"
if [[ ! -f "$NCCL_OVERRIDE_LIB" ]]; then
  echo "Missing local NCCL compatibility library: $NCCL_OVERRIDE_LIB" >&2
  exit 1
fi
export NCCL_CUMEM_ENABLE=0
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export LD_PRELOAD="$NCCL_OVERRIDE_LIB${LD_PRELOAD:+:$LD_PRELOAD}"
