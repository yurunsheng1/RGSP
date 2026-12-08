#!/usr/bin/env bash
# Submit a fresh Qwen3-4B-Instruct-2507 ZebraLogic single-pass RSI experiment.
# Required: --run NEW_RUN --control NEW_CONTROL. Add --dry-run to preview only.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON_BIN=${SKILL_SP_PYTHON:-$ROOT/.pixi/envs/gpu/bin/python}
MODEL=${QWEN3_4B_MODEL_PATH:-/data/hf/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554}
export KUBECONFIG=${KUBECONFIG:-/etc/kubeconfig}
export KUBE_USER_NAMESPACE=${KUBE_USER_NAMESPACE:-user-sxzhuang}
export KUEUE_USER_QUEUE=${KUEUE_USER_QUEUE:-user-queue-sxzhuang}
exec "$PYTHON_BIN" -u "$ROOT/scripts/runtime/launch_zebra_s_infra.py" \
    --model "$MODEL" --model-label Qwen3-4B-Instruct-2507 \
    --solver-max-steps "${LOGICAL_SKILL_SP_SOLVER_MAX_STEPS:-15}" \
    --dataset "${LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH:-$ROOT/benchmarks/ZebraLogicBench-private/grid_mode}" \
    "$@"
