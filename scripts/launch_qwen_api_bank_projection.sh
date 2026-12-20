#!/usr/bin/env bash
# Fresh Q1--Q5 / S1--S5 training plus monitoring, matching the published method.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/.." && pwd)
python_bin=${SKILL_SP_PYTHON:-python3}
dry_run=0
if [[ ${1:-} == --dry-run ]]; then
    dry_run=1
    shift
fi
if [[ $# -ne 2 ]]; then
    echo "Usage: $0 [--dry-run] /path/to/Qwen3-4B-Instruct-2507 /path/to/new-empty-run" >&2
    echo "Optional: SKILL_SP_PYTHON=/path/to/environment/bin/python" >&2
    exit 2
fi

export QWEN3_4B_MODEL_PATH
export SKILL_SP_OUTPUT_DIR
QWEN3_4B_MODEL_PATH=$("$python_bin" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$1")
SKILL_SP_OUTPUT_DIR=$("$python_bin" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$2")
export SKILL_SP_SOLVER_GRADIENT_METHOD=retention_projection
export WANDB_MODE=${WANDB_MODE:-offline}
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SKILL_SP_VLLM_SERVICE_GPUS='4 5 6 7'
export SKILL_SP_VLLM_SERVICE_PORTS='6200 6201 6202 6203'
export VLLM_SERVICE_PORT_BASE=6200
cd -- "$repo_dir"

"$python_bin" - <<'PY'
import os
from pathlib import Path
model = Path(os.environ['QWEN3_4B_MODEL_PATH']).expanduser().resolve()
output = Path(os.environ['SKILL_SP_OUTPUT_DIR']).expanduser().resolve()
for filename in (
    "experiment_orchestration/full/run_full.py", "experiment_orchestration/full/watch_full.py",
    "experiment_orchestration/full/prepare_prompts.py", "full_run_audit.py", "verl/utils/cpu_memory.py",
    "scripts/skill_questioner_train_penalty.sh", "scripts/skill_solver_train.sh",
    "scripts/maintain_qer_retention.sh", "evaluation/temperature1_queue.py",
    "examples/format_prompt/skill_questioner.jinja", "examples/format_prompt/tool_call_solver.jinja",
):
    if not Path(filename).is_file():
        raise SystemExit(f"Missing launcher dependency: {filename}")
for package in Path('tool_call/packages').glob('skill_*/SKILL.md'):
    examples = package.with_name('examples.jsonl')
    if not examples.is_file():
        raise SystemExit(f'Missing skill examples: {examples}')
if not (model / 'config.json').is_file():
    raise SystemExit(f'Model config not found: {model / "config.json"}')
if output.exists() and (not output.is_dir() or any(output.iterdir())):
    raise SystemExit(f'Choose a new or empty output directory: {output}')
PY
if (( dry_run )); then
    exec "$python_bin" -u experiment_orchestration/full/run_full.py --dry-run
fi

command -v nvidia-smi >/dev/null || { echo 'nvidia-smi is required.' >&2; exit 1; }
gpu_count=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
if (( gpu_count < 8 )); then
    echo 'This launcher requires eight GPUs.' >&2
    exit 1
fi
gpu_processes=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader)
if [[ -n $gpu_processes ]]; then
    echo 'GPUs have active compute processes; launch after the existing run finishes.' >&2
    exit 1
fi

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
    # The watcher needs the coordinator's process receipt before importing.
    for (( attempt=0; attempt<120; attempt++ )); do
        if [[ -s $SKILL_SP_OUTPUT_DIR/PROCESS.json ]]; then
            exec "$python_bin" -u experiment_orchestration/full/watch_full.py
        fi
        sleep 1
    done
    echo 'Coordinator process receipt was not created within 120 seconds.' >&2
    exit 1
) > "$SKILL_SP_OUTPUT_DIR/watcher.log" 2>&1 &
monitor_pid=$!
echo "Training log: $SKILL_SP_OUTPUT_DIR/coordinator.log"
echo "Monitoring: $SKILL_SP_OUTPUT_DIR/LIVE_MONITOR.json"
set +e
"$python_bin" -u experiment_orchestration/full/run_full.py > "$SKILL_SP_OUTPUT_DIR/coordinator.log" 2>&1
training_status=$?
set -e
# Give the watcher its next polling interval to record completion or failure.
for (( attempt=0; attempt<15; attempt++ )); do
    kill -0 "$monitor_pid" 2>/dev/null || break
    sleep 1
done
if (( training_status != 0 )); then
    echo "Training failed (exit=$training_status); inspect coordinator.log and STATUS.json." >&2
fi
exit "$training_status"
