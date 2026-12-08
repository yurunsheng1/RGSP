#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
STATE="$ROOT/.runtime"
POD="$(tr -d '\n' < "$STATE/active_pod")"
NAMESPACE="${KUBE_USER_NAMESPACE:-user-sxzhuang}"
RUN_DIR="${SKILL_SP_OUTPUT_DIR:?Set a new experiment directory}"
RESUME="${SKILL_SP_RUNTIME_RESUME_SOLVER_V1:-0}"
RESUME_Q2="${SKILL_SP_RUNTIME_RESUME_QUESTIONER_V2:-0}"
if [[ "$RESUME" != "0" && "$RESUME" != "1" ]]; then
    echo "SKILL_SP_RUNTIME_RESUME_SOLVER_V1 must be 0 or 1" >&2
    exit 1
fi
if [[ "$RESUME_Q2" != 0 && "$RESUME_Q2" != 1 ]] || [[ "$RESUME_Q2" == 1 && "$RESUME" == 1 ]]; then
    echo "Select a single valid resume point." >&2
    exit 1
fi
kubectl exec -n "$NAMESPACE" "$POD" -- bash -lc \
    "set -e; cd '$ROOT'; export SKILL_SP_OUTPUT_DIR='$RUN_DIR'; export SKILL_SP_RUNTIME_RESUME_SOLVER_V1='$RESUME'; export SKILL_SP_RUNTIME_RESUME_QUESTIONER_V2='$RESUME_Q2'; export SKILL_SP_REUSE_BASE_EVAL_FROM='${SKILL_SP_REUSE_BASE_EVAL_FROM:-}'; export SKILL_SP_RUNTIME_CANDIDATE_RESUME_MANIFEST='${SKILL_SP_RUNTIME_CANDIDATE_RESUME_MANIFEST:-}'; bash scripts/runtime/start_ministral_on_node.sh"
echo "run_dir=$RUN_DIR"
