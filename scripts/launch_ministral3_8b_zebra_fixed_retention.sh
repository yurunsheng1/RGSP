#!/usr/bin/env bash
# Ministral-only reasoning + last-table answers; original fixed-family proposals.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON_BIN=${SKILL_SP_PYTHON:-$ROOT/.pixi/envs/default/bin/python}
MODEL=${MINISTRAL3_MODEL_PATH:-$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["snapshot"])' "$ROOT/.runtime/ministral_model.json")}
export KUBECONFIG=${KUBECONFIG:-/etc/kubeconfig}
export KUBE_USER_NAMESPACE=${KUBE_USER_NAMESPACE:-user-sxzhuang}
export KUEUE_USER_QUEUE=${KUEUE_USER_QUEUE:-user-queue-sxzhuang}
export LOGICAL_SKILL_SP_RETENTION_GENERATION=fixed_family
export LOGICAL_SKILL_SP_SKIP_BASELINE_EVAL=0
export LOGICAL_SKILL_SP_CHECKPOINT_KEEP_LATEST_ONLY=1
exec "$PYTHON_BIN" -u "$ROOT/scripts/runtime/launch_zebra_s_infra.py" \
    --runtime-python "$PYTHON_BIN" --model "$MODEL" \
    --model-label Ministral-3-8B-Instruct-2512-BF16-fixed-retention \
    --solver-max-steps 15 --solver-max-tokens 16384 "$@"
