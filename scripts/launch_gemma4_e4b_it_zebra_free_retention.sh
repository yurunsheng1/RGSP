#!/usr/bin/env bash
# This branch fixes its answer format in run_full.py and run_gemma4_workspace.py.
# Run on an existing eight-GPU machine/Workspace; never submit or release a job.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -n ${SKILL_SP_PYTHON:-} ]]; then
    PYTHON_BIN=$SKILL_SP_PYTHON
elif [[ -x $ROOT/.pixi/envs/default/bin/python ]]; then
    PYTHON_BIN=$ROOT/.pixi/envs/default/bin/python
else
    PYTHON_BIN=$(command -v python3)
fi
exec "$PYTHON_BIN" -u "$ROOT/scripts/runtime/run_gemma4_workspace.py" "$@"
