#!/usr/bin/env bash
# Fresh Q1--Q5/S1--S5 ZebraLogic accuracy GRPO + Qer retention projection.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/.." && pwd)
python_bin=${SKILL_SP_PYTHON:-python}
dry_run=0
if [[ ${1:-} == --dry-run ]]; then dry_run=1; shift; fi
if [[ $# -ne 3 ]]; then
    echo "Usage: $0 [--dry-run] /path/to/Qwen3-4B-Instruct-2507 /path/to/ZebraLogic/grid_mode /path/to/new-empty-run" >&2
    echo "Optional: SKILL_SP_PYTHON=/path/to/environment/bin/python" >&2
    exit 2
fi
export QWEN3_4B_MODEL_PATH LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH SKILL_SP_OUTPUT_DIR
QWEN3_4B_MODEL_PATH=$("$python_bin" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$1")
LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH=$("$python_bin" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$2")
SKILL_SP_OUTPUT_DIR=$("$python_bin" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$3")
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
# Training subprocesses use python3; ensure they use the selected interpreter.
python_bin=$("$python_bin" -c 'import sys; print(sys.executable)')
export SKILL_SP_PYTHON="$python_bin"
export PATH="$(dirname -- "$python_bin"):$PATH"
cd -- "$repo_dir"
"$python_bin" - <<'PY'
import os
from pathlib import Path
model=Path(os.environ['QWEN3_4B_MODEL_PATH']);dataset=Path(os.environ['LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH']);output=Path(os.environ['SKILL_SP_OUTPUT_DIR'])
if not (model/'config.json').is_file():raise SystemExit(f'Model config missing: {model}')
if not dataset.exists():raise SystemExit(f'Zebra dataset missing: {dataset}')
if output.exists() and (not output.is_dir() or any(output.iterdir())):raise SystemExit(f'Choose a new or empty run directory: {output}')
from logical_reasoning.benchmark import load_zebra_samples
samples=load_zebra_samples(str(dataset),require_answers=True)
if len(samples)!=1000:raise SystemExit(f'This protocol expects 1000 Zebra test puzzles, found {len(samples)}')
PY
if (( dry_run )); then
    exec "$python_bin" -u experiment_orchestration/zebra/run_full.py --dry-run
fi
command -v nvidia-smi >/dev/null || { echo 'nvidia-smi is required.' >&2; exit 1; }
gpu_count=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
if (( gpu_count < 8 )); then echo 'This launcher requires eight GPUs.' >&2; exit 1; fi
gpu_processes=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader)
if [[ -n $gpu_processes ]]; then echo 'GPUs have active compute processes; launch after the existing run finishes.' >&2; exit 1; fi
mkdir -p -- "$SKILL_SP_OUTPUT_DIR"
monitor_pid=''
cleanup_monitor() {
    if [[ -n $monitor_pid ]] && kill -0 "$monitor_pid" 2>/dev/null; then
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
    fi
}
trap cleanup_monitor EXIT
(
    for (( attempt=0; attempt<120; attempt++ )); do
        if [[ -s $SKILL_SP_OUTPUT_DIR/STATUS.json ]]; then
            exec "$python_bin" -u experiment_orchestration/zebra/watch.py
        fi
        sleep 1
    done
    echo 'Coordinator status was not created within 120 seconds.' >&2
    exit 1
) > "$SKILL_SP_OUTPUT_DIR/watcher.log" 2>&1 &
monitor_pid=$!
echo "Training log: $SKILL_SP_OUTPUT_DIR/coordinator.log"
echo "Monitoring: $SKILL_SP_OUTPUT_DIR/LIVE_MONITOR.json"
set +e
"$python_bin" -u experiment_orchestration/zebra/run_full.py > "$SKILL_SP_OUTPUT_DIR/coordinator.log" 2>&1
training_status=$?
set -e
for (( attempt=0; attempt<15; attempt++ )); do
    kill -0 "$monitor_pid" 2>/dev/null || break
    sleep 1
done
if (( training_status != 0 )); then echo "Training failed (exit=$training_status); inspect coordinator.log and STATUS.json." >&2; fi
exit "$training_status"
