#!/usr/bin/env bash
# This wrapper adds only project-local environment and lifecycle receipts.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
RESUME_BASE=0
RESUME_Q1=0
RESUME_AFTER_Q1=0
RESUME_RETENTION_S1=0
RESUME_SOLVER_POSTPROCESS=0
RESUME_ROUND=0
RESUME_QUESTIONER_POSTPROCESS=0
if [[ ${1:-} == --resume-questioner-postprocess ]]; then
    RESUME_QUESTIONER_POSTPROCESS=1
    RESUME_ROUND=${2:?round required}; shift 2
    [[ $RESUME_ROUND =~ ^[2-5]$ ]] || { echo 'Resume round must be 2..5' >&2; exit 2; }
fi
if [[ ${1:-} == --resume-round ]]; then
    RESUME_ROUND=${2:?round required}; shift 2
    [[ $RESUME_ROUND =~ ^[2-5]$ ]] || { echo 'Resume round must be 2..5' >&2; exit 2; }
fi
if [[ ${1:-} == --resume-solver-postprocess ]]; then
    RESUME_SOLVER_POSTPROCESS=${2:?round required}; shift 2
    [[ $RESUME_SOLVER_POSTPROCESS =~ ^[1-5]$ ]] || { echo 'Resume round must be 1..5' >&2; exit 2; }
fi
if [[ ${1:-} == --resume-base-eval ]]; then RESUME_BASE=1; shift; fi
if [[ ${1:-} == --resume-before-q1 ]]; then RESUME_Q1=1; shift; fi
if [[ ${1:-} == --resume-after-q1 ]]; then RESUME_AFTER_Q1=1; shift; fi
if [[ ${1:-} == --resume-retention-s1 ]]; then RESUME_AFTER_Q1=1; RESUME_RETENTION_S1=1; shift; fi
CONTROL=${1:?control directory required}
RUN=${2:?fresh run directory required}
MODEL=${3:?model directory required}
DATA=${4:?dataset directory required}
cd "$ROOT"
export HF_HOME="$ROOT/.runtime/huggingface"
export HF_HUB_CACHE=/data/hf/hub
export SKILL_SP_PYTHON="${LOGICAL_SKILL_SP_RUNTIME_PYTHON:-$ROOT/.pixi/envs/gpu/bin/python}"
RUNTIME_ROOT=$(cd -- "$(dirname -- "$SKILL_SP_PYTHON")/.." && pwd)
RUN=$("$SKILL_SP_PYTHON" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$RUN")
export SKILL_SP_ENV_ROOT="$ROOT"
export PATH="$RUNTIME_ROOT/bin:$PATH"
export CUDA_HOME="$RUNTIME_ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export NCCL_CUMEM_ENABLE=0
export NCCL_P2P_DISABLE=1
if [[ "$RUNTIME_ROOT" == "$ROOT/.pixi/envs/gpu" ]]; then
    export LD_PRELOAD="$ROOT/vendor/nccl-2.27.7/lib/libnccl.so.2${LD_PRELOAD:+:$LD_PRELOAD}"
fi
export TOKENIZERS_PARALLELISM=false
export ZEBRA_EVAL_TIMEOUT_SECONDS="${ZEBRA_EVAL_TIMEOUT_SECONDS:-43200}"
export QWEN3_4B_MODEL_PATH="$MODEL"
export LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH="$DATA"
export SKILL_SP_OUTPUT_DIR="$RUN"
mkdir -p "$CONTROL"
watcher_pid=''
if (( RESUME_BASE )); then
    "$SKILL_SP_PYTHON" - "$RUN" <<'PY'
import json,sys,os
from datetime import datetime
from pathlib import Path
run=Path(sys.argv[1]);state=json.loads((run/'STATUS.json').read_text())
assert state['current_round']==0, 'Expected interrupted Base evaluation'
assert state.get('completed',[])==[], 'Completed stages require a different recovery point'
if state['phase']=='failed':
    assert 'base_eval' in state.get('error',''), 'Expected Base evaluation failure'
else:
    # Cluster termination can kill the coordinator before it updates STATUS.json.
    assert state['phase']=='base_eval', 'Expected interrupted Base evaluation'
    receipt=Path(os.environ['ZEBRA_ALLOCATION_FAILURE_RECEIPT'])
    pod=json.loads(receipt.read_text())
    prior=json.loads((receipt.parent/'allocation_before.json').read_text())
    assert pod['metadata']['name']==prior['pod'] and pod['spec']['nodeName']==prior['node']
    assert pod['status']['phase']=='Failed', 'Allocation termination must be verified'
    finished=[c['state']['terminated']['finishedAt'] for c in pod['status']['containerStatuses'] if 'terminated' in c.get('state',{})]
    assert finished, 'Expected confirmed terminated container'
    assert datetime.fromisoformat(state['started_utc'])<=max(datetime.fromisoformat(t.replace('Z','+00:00')) for t in finished), 'Failure receipt predates the active run; refusing duplicate launch'
assert not (run/'Skill-SP/models').exists(), 'Refusing to repeat learned training stages'
print('Validated Base-evaluation recovery in original output directory.',flush=True)
PY
fi
if (( RESUME_Q1 )); then
    "$SKILL_SP_PYTHON" - "$RUN" "$MODEL" <<'PY'
import hashlib,json,sys
from pathlib import Path
run=Path(sys.argv[1]);state=json.loads((run/'STATUS.json').read_text())
skip=json.loads((run/'PROTOCOL.json').read_text()).get('initial_evaluation',{}).get('enabled',True) is False
base_receipt=run/'audit/Base_EVAL_ACCEPTANCE.json'
async_partial=not skip and not base_receipt.exists() and json.loads((run/'audit/EVALUATION_CONFIG.json').read_text())['async']
assert state['phase']=='failed' and state['current_round']==1
assert state['completed']==([] if async_partial else ['base_eval_skipped' if skip else 'base_eval'])
assert 'q1 exit' in state['error'], 'Expected Q1 initialization failure'
assert not (run/'Skill-SP/models').exists(), 'Training checkpoints need a separate recovery path'
if skip:
    assert json.loads((run/'audit/Base_EVAL_SKIPPED.json').read_text())['model']==sys.argv[2]
elif not async_partial:
    receipt=json.loads(base_receipt.read_text())
    assert receipt['model']==sys.argv[2] and receipt['raw_scores_replayed']
    assert hashlib.sha256(Path(receipt['path']).read_bytes()).hexdigest()==receipt['sha256']
else:
    evaluation=json.loads((run/'evaluations/Base/status.json').read_text())
    assert evaluation['phase']=='failed' and evaluation['resources_released']
    assert evaluation['model']==sys.argv[2]
    assert (run/'audit/INITIAL_SKILLS.json').exists()
print('Validated Q1 recovery; completed Base results or partial puzzle checkpoints will be preserved.',flush=True)
PY
fi
if (( RESUME_AFTER_Q1 )); then
    "$SKILL_SP_PYTHON" - "$RUN" "$MODEL" <<'PY'
import hashlib,json,sys
from pathlib import Path
from experiment_orchestration.zebra.checkpoint_artifacts import validate_hf_checkpoint
run=Path(sys.argv[1]);state=json.loads((run/'STATUS.json').read_text())
assert state['phase']=='failed' and state['current_round']==1
skip=json.loads((run/'PROTOCOL.json').read_text()).get('initial_evaluation',{}).get('enabled',True) is False
assert state['completed']==['base_eval_skipped' if skip else 'base_eval','q1'], 'Expected completed Q1, before S1'
assert not (run/'Skill-SP/models/qwen3-4b-ins_skill_logical_solver_v1').exists()
if skip:
    assert json.loads((run/'audit/Base_EVAL_SKIPPED.json').read_text())['model']==sys.argv[2]
else:
    receipt=json.loads((run/'audit/Base_EVAL_ACCEPTANCE.json').read_text())
    assert receipt['model']==sys.argv[2] and receipt['raw_scores_replayed']
    assert hashlib.sha256(Path(receipt['path']).read_bytes()).hexdigest()==receipt['sha256']
trained=json.loads((run/'audit/q1_TRAINING_ACCEPTANCE.json').read_text())
assert trained['steps']==[1,2,3] and trained['finite_metrics']
assert Path(trained['model'])==run/'Skill-SP/models/qwen3-4b-ins_skill_logical_questioner_v1/global_step_3/actor/huggingface'
assert hashlib.sha256((run/'logs/q1.log').read_bytes()).hexdigest()==trained['log_sha256']
artifacts=validate_hf_checkpoint(trained['model'])
assert all(artifacts[key]==trained[key] for key in artifacts)
print('Validated completed Q1 checkpoint; continuing from S1 without retraining.',flush=True)
PY
fi
if (( RESUME_RETENTION_S1 )); then
    "$SKILL_SP_PYTHON" scripts/runtime/prepare_retention_resume.py --run "$RUN" --verify
fi
on_exit() {
    local status=$?
    trap - EXIT
    if [[ -n "$watcher_pid" ]] && kill -0 "$watcher_pid" 2>/dev/null; then
        kill "$watcher_pid" 2>/dev/null || true
        wait "$watcher_pid" 2>/dev/null || true
    fi
    "$SKILL_SP_PYTHON" - "$CONTROL" "$status" <<'PY'
import json,sys
from datetime import datetime,timezone
from pathlib import Path
control=Path(sys.argv[1]);p=control/'exit.json';t=p.with_suffix('.tmp')
t.write_text(json.dumps({'returncode':int(sys.argv[2]),'utc':datetime.now(timezone.utc).isoformat()})+'\n');t.replace(p)
PY
    exit "$status"
}
trap on_exit EXIT
"$SKILL_SP_PYTHON" - "$CONTROL" "$$" "$RUN" "$MODEL" "$DATA" <<'PY'
import json,sys,os
from datetime import datetime,timezone
from pathlib import Path
Path(sys.argv[1], 'launch.json').write_text(json.dumps({'pid':int(sys.argv[2]),'run':sys.argv[3],'model':sys.argv[4],'dataset':sys.argv[5],'python':sys.executable,'utc':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')
PY
if (( RESUME_BASE || RESUME_Q1 || RESUME_AFTER_Q1 || RESUME_SOLVER_POSTPROCESS || RESUME_ROUND )); then
    # The fresh launcher refuses nonempty output; directly recover the failed stage.
    (
        for (( attempt=0; attempt<120; attempt++ )); do
            if "$SKILL_SP_PYTHON" - "$RUN" <<'PY'
import json,os,sys
from pathlib import Path
try:
    state=json.loads((Path(sys.argv[1])/'STATUS.json').read_text())
    assert state['phase']!='failed'
    os.kill(state['pid'],0)
except (OSError,ValueError,KeyError,AssertionError):
    sys.exit(1)
PY
            then
                exec "$SKILL_SP_PYTHON" -u experiment_orchestration/zebra/watch.py
            fi
            sleep 1
        done
        exit 1
    ) >> "$RUN/watcher.log" 2>&1 &
    watcher_pid=$!
    resume_args=()
    if (( RESUME_ROUND )); then resume_args=(--resume-round "$RESUME_ROUND"); fi
    if (( RESUME_QUESTIONER_POSTPROCESS )); then resume_args+=(--resume-questioner-postprocess); fi
    if (( RESUME_SOLVER_POSTPROCESS )); then resume_args=(--resume-round "$RESUME_SOLVER_POSTPROCESS" --resume-solver-postprocess); fi
    if (( RESUME_Q1 )); then resume_args=(--resume-before-q1); fi
    if (( RESUME_AFTER_Q1 )); then resume_args=(--resume-after-q1); fi
    if (( RESUME_RETENTION_S1 )); then resume_args+=(--reuse-prepared-s1 --resume-retention-s1); fi
    "$SKILL_SP_PYTHON" -u experiment_orchestration/zebra/run_full.py "${resume_args[@]}" >> "$RUN/coordinator.log" 2>&1
else
    bash scripts/launch_qwen_zebra_projection.sh "$MODEL" "$DATA" "$RUN"
fi
