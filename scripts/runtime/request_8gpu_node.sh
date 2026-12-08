#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
STATE="$ROOT/.runtime"
export KUBE_USER_NAMESPACE="${KUBE_USER_NAMESPACE:-user-sxzhuang}"
mkdir -p "$STATE" "$ROOT/runs"
JOB="$(pixi run python "$ROOT/scripts/runtime/submit_kjob.py" "$ROOT/scripts/runtime/hold_8gpu_node.sh" --output "$STATE/skill-rsi-__KJOB_NAME__.out" --error "$STATE/skill-rsi-__KJOB_NAME__.err" | tail -n1)"
printf '%s\n' "$JOB" > "$STATE/active_job"
echo "job=$JOB"
while true; do
  POD="$(kubectl get pods -n "$KUBE_USER_NAMESPACE" -l "job-name=$JOB" -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)"
  if [[ -n "$POD" ]]; then
    READY="$(kubectl get pod "$POD" -n "$KUBE_USER_NAMESPACE" -o jsonpath='{.status.containerStatuses[0].ready}' 2>/dev/null || true)"
    if [[ "$READY" == true ]]; then printf '%s\n' "$POD" > "$STATE/active_pod"; echo "pod=$POD"; break; fi
  fi
  sleep 5
done
