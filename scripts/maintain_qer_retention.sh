#!/usr/bin/env bash
set -euo pipefail
qer=$1
solver=$2
output=$3
round=$4
size=${5:-256}
previous=${6:-}
plastic=${7:-}
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
args=()
[[ -z "$previous" ]] || args+=(--previous "$previous")
[[ -z "$plastic" ]] || args+=(--plastic "$plastic")
python3 full_run_audit.py phase --phase "retention_s${round}"
CUDA_VISIBLE_DEVICES="${SKILL_SP_RETENTION_GPU:-0}" python -m skill_library.qer_retention_maintenance \
 "$qer" "$solver" "$output" "$round" "$size" "${args[@]}"
