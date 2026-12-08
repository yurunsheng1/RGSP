#!/usr/bin/env bash
# Submit a fresh Qwen3-8B ZebraLogic single-pass RSI experiment.
# Required: --run NEW_RUN --control NEW_CONTROL. Add --dry-run to preview only.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON_BIN=${SKILL_SP_PYTHON:-$ROOT/.pixi/envs/gpu/bin/python}
MODEL=${QWEN3_8B_MODEL_PATH:-/data/hf/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218}
export KUBECONFIG=${KUBECONFIG:-/etc/kubeconfig}
export KUBE_USER_NAMESPACE=${KUBE_USER_NAMESPACE:-user-sxzhuang}
export KUEUE_USER_QUEUE=${KUEUE_USER_QUEUE:-user-queue-sxzhuang}
exec "$PYTHON_BIN" -u "$ROOT/scripts/runtime/launch_zebra_s_infra.py" \
    --model "$MODEL" --model-label Qwen3-8B \
    --solver-max-steps "${LOGICAL_SKILL_SP_SOLVER_MAX_STEPS:-15}" \
    --dataset "${LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH:-$ROOT/benchmarks/ZebraLogicBench-private/grid_mode}" \
    "$@"
