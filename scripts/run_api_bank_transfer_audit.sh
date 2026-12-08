#!/usr/bin/env bash
# CPU replay only: requires an existing completed run's raw outputs and pools.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/.." && pwd)
python_bin=${SKILL_SP_PYTHON:-python}
if [[ $# -ne 2 ]]; then
    echo "Usage: $0 /path/to/completed-run /path/to/new-audit-output" >&2
    exit 2
fi
if [[ -e $2 ]]; then
    echo "Choose a new audit output directory: $2" >&2
    exit 1
fi
exec "$python_bin" -u "$repo_dir/evaluation/api_bank_transfer_audit.py" --run "$1" --output "$2"
