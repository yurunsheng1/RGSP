#!/usr/bin/env bash
# Install into a NEW, explicitly selected Python 3.11 environment.
# Never invoke this on the separate Qwen environment.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
PYTHON_BIN=${SKILL_SP_PYTHON:-python3}
"$PYTHON_BIN" - <<'PY'
import platform, sys
if sys.version_info[:2] != (3, 11) or platform.system() != 'Linux' or platform.machine() != 'x86_64':
    raise SystemExit('Use a Linux x86_64 Python 3.11 environment for these recorded wheels')
if sys.prefix == sys.base_prefix and 'conda' not in sys.prefix and '.pixi' not in sys.prefix:
    raise SystemExit('Create/activate a dedicated venv, conda or Pixi environment first')
PY
# This is a complete recorded package set. Do not resolve the historical
# xgrammar<5 metadata constraint by replacing the tested Transformers commit.
"$PYTHON_BIN" -m pip install --no-deps -r "$ROOT/requirements-gemma4.lock.txt"
"$PYTHON_BIN" -m pip install --no-deps --no-build-isolation -e "$ROOT"
"$PYTHON_BIN" "$ROOT/scripts/runtime/check_gemma4_environment.py" --full
