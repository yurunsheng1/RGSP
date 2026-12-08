"""Resume completed Q updates at model export on the retained training allocation."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.zebra_checkpoint import atomic_json
from evaluation.zebra_cluster import command
from experiment_orchestration.zebra.questioner_finalize import validate_completed_questioner
from experiment_orchestration.zebra.rolling_checkpoints import RollingCheckpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--round', type=int, choices=range(2, 6), required=True)
    args = parser.parse_args()
    run, control = args.run.resolve(), args.control.resolve()
    state = json.loads((run / 'STATUS.json').read_text())
    allocation = json.loads((control / 'allocation.json').read_text())
    env = json.loads((run / 'RUN_ENV.json').read_text())
    launch = json.loads((control / 'launch.json').read_text())
    if state['phase'] != 'failed' or state['current_round'] != args.round or f'q{args.round} exit' not in state['error']:
        raise ValueError('Expected a failed Questioner at the requested round')
    stage = run / f'Skill-SP/models/qwen3-4b-ins_skill_logical_questioner_v{args.round}'
    validate_completed_questioner(stage)
    if (run / f'Skill-SP/models/qwen3-4b-ins_skill_logical_solver_v{args.round}').exists():
        raise ValueError('Solver stage already exists; refusing repeated training')
    namespace, pod = allocation['namespace'], allocation['pod']
    remote_pod = json.loads(command(['kubectl', 'get', 'pod', pod, '-n', namespace, '-o', 'json']))
    if remote_pod['status']['phase'] != 'Running' or remote_pod['spec']['nodeName'] != allocation['node']:
        raise ValueError('Retained allocation is not Running on the expected node')
    processes = command(['kubectl', 'exec', '-n', namespace, pod, '--', 'nvidia-smi',
                         '--query-compute-apps=pid,used_memory', '--format=csv,noheader'])
    if processes.strip():
        raise RuntimeError('Refusing recovery with active GPU processes')
    # Check both coordinator and wrapper, including the pre-GPU initialization window.
    for pid in (state['pid'], launch['pid']):
        check = subprocess.run(['kubectl', 'exec', '-n', namespace, pod, '--',
                                'test', '-e', f'/proc/{pid}'], capture_output=True)
        if check.returncode == 0:
            raise RuntimeError(f'Previous training process {pid} is still alive')
    recovery = Path(tempfile.mkdtemp(prefix=f'recovery-q{args.round}-finalize-', dir=control))
    for path in (run / 'STATUS.json', run / 'RUN_ENV.json', run / 'PROTOCOL.json',
                 control / 'launch.json', control / 'exit.json'):
        if path.exists():
            shutil.copy2(path, recovery / path.name)
    manager = RollingCheckpoints(run, env.get('LOGICAL_SKILL_SP_CHECKPOINT_KEEP_LATEST_ONLY') == '1')
    # Only completed accepted stages; the failed Q's raw model remains intact.
    for role in ('q', 's'):
        receipt = json.loads((run / f'audit/{role}{args.round-1}_TRAINING_ACCEPTANCE.json').read_text())
        manager.compact_accepted(receipt['model'])
    if (control / 'exit.json').exists():
        (control / 'exit.json').rename(recovery / 'exit.archived.json')
    cmd = ['bash', str(ROOT / 'scripts/runtime/start_zebra_qwen8b.sh'),
           '--resume-questioner-postprocess', str(args.round), str(control), str(run),
           allocation['model'], env['LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH']]
    runtime = launch['python']
    overrides = {**env, 'LOGICAL_SKILL_SP_RUNTIME_PYTHON': runtime,
                 'KUBECONFIG': '', 'KUBE_USER_NAMESPACE': namespace,
                 'KUEUE_USER_QUEUE': os.getenv('KUEUE_USER_QUEUE', 'user-queue-sxzhuang')}
    remote = ('import os,subprocess; '
              f'log=open({str(recovery / "launcher.log")!r},"a"); '
              f'p=subprocess.Popen({cmd!r},cwd={str(ROOT)!r},env={{**os.environ,**{overrides!r}}},'
              'stdout=log,stderr=subprocess.STDOUT,start_new_session=True); print(p.pid)')
    pid = int(command(['kubectl', 'exec', '-n', namespace, pod, '--', runtime, '-c', remote]).strip())
    receipt = dict(round=args.round, launcher_pid=pid, job=allocation['job'], pod=pod,
                   node=allocation['node'], run=str(run), recovery=str(recovery),
                   no_retraining=True, utc=datetime.now(timezone.utc).isoformat())
    atomic_json(recovery / 'recovery.json', receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
