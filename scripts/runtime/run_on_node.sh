#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
STATE="$ROOT/.runtime"
POD="$(cat "$STATE/active_pod")"
NAMESPACE="${KUBE_USER_NAMESPACE:-user-sxzhuang}"
MODE="${1:?usage: run_on_node.sh smoke|formal}"
LOG="$STATE/${MODE}.log"
kubectl exec -n "$NAMESPACE" "$POD" -- bash -lc "cd '$ROOT' && exec pixi run -e gpu '$MODE'" 2>&1 | tee "$LOG"
