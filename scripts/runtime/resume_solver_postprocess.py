"""Resume a completed finite-pool Solver on its retained allocation, without retraining."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--round', type=int, choices=range(1, 6), required=True)
    args = parser.parse_args()
    run, control = args.run.resolve(), args.control.resolve()
    state = json.loads((run / 'STATUS.json').read_text())
    allocation = json.loads((control / 'allocation.json').read_text())
    env = json.loads((run / 'RUN_ENV.json').read_text())
    if state['phase'] != 'failed' or state['current_round'] != args.round:
        raise ValueError('Expected a failed coordinator at the requested Solver round')
    if env['LOGICAL_SKILL_SP_SOLVER_SINGLE_PASS'] != '1':
        raise ValueError('Postprocess recovery requires a completed finite-pool outcome')
    model = run / f'Skill-SP/models/qwen3-4b-ins_skill_logical_solver_v{args.round}'
    outcome = json.loads((model / 'solver_outcome.json').read_text())
    steps = outcome['actual_steps']
    if not 0 <= steps <= int(env['LOGICAL_SKILL_SP_SOLVER_MAX_STEPS']):
        raise ValueError('Completed Solver step count is outside the configured cap')
    if steps:
        if int((model / 'latest_global_step.txt').read_text()) != steps:
            raise ValueError('Checkpoint tracker differs from the completed outcome')
        for rank in range(8):
            for prefix in ('model', 'optim', 'extra_state'):
                path = model / f'global_step_{steps}/actor/{prefix}_world_size_8_rank_{rank}.pt'
                if not path.is_file() or not path.stat().st_size:
                    raise ValueError(f'Missing checkpoint shard: {path}')
    namespace, pod = allocation['namespace'], allocation['pod']
    remote_pod = json.loads(command(['kubectl', 'get', 'pod', pod, '-n', namespace, '-o', 'json']))
    if remote_pod['status']['phase'] != 'Running' or remote_pod['spec']['nodeName'] != allocation['node']:
        raise ValueError('The recorded allocation is not Running on the expected node')
    processes = command(['kubectl', 'exec', '-n', namespace, pod, '--', 'nvidia-smi',
                         '--query-compute-apps=pid,used_memory', '--format=csv,noheader'])
    if processes.strip():
        raise RuntimeError('Refusing recovery on GPUs with active compute processes')
    recovery = Path(tempfile.mkdtemp(prefix=f'recovery-s{args.round}-finalize-', dir=control))
    for path in (run / 'STATUS.json', run / 'RUN_ENV.json', run / 'PROTOCOL.json',
                 control / 'launch.json', control / 'exit.json', model / 'solver_outcome.json'):
        if path.exists():
            shutil.copy2(path, recovery / path.name)
    # The old failure receipt must not be mistaken for a failure of this launch.
    if (control / 'exit.json').exists():
        (control / 'exit.json').rename(recovery / 'exit.archived.json')
    cmd = ['bash', str(ROOT / 'scripts/runtime/start_zebra_qwen8b.sh'),
           '--resume-solver-postprocess', str(args.round), str(control), str(run),
           allocation['model'], env['LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH']]
    overrides = {key: env[key] for key in (
        'ZEBRA_EVAL_ASYNC', 'LOGICAL_SKILL_SP_SOLVER_MAX_STEPS',
        'LOGICAL_SKILL_SP_SOLVER_SINGLE_PASS', 'LOGICAL_SKILL_SP_PARALLEL_PREPARE',
        'LOGICAL_SKILL_SP_QUESTIONER_ROLLOUT_TP',
        'LOGICAL_SKILL_SP_QUESTIONER_REWARD_GPU_SHARING',
        'LOGICAL_SKILL_SP_SOLVER_DISPATCH_BATCH_SIZE')}
    for key in ('SKILL_SP_ENABLE_THINKING','LOGICAL_SKILL_SP_SKIP_BASELINE_EVAL',
                'LOGICAL_SKILL_SP_STRUCTURE_CONTROL','LOGICAL_SKILL_SP_CONFIG_GAMMA','LOGICAL_SKILL_SP_CONFIG_W_MIN'):
        if key in env:overrides[key]=env[key]
    # /etc/kubeconfig is a login-node file. Async evaluation on the worker uses
    # its own ServiceAccount token through configure_cluster, never copied keys.
    overrides.update(KUBECONFIG='', KUBE_USER_NAMESPACE=namespace,
        KUEUE_USER_QUEUE=os.getenv('KUEUE_USER_QUEUE', 'user-queue-sxzhuang'))
    remote = ('import os,subprocess; '
              f'log=open({str(recovery / "launcher.log")!r},"a"); '
              f'p=subprocess.Popen({cmd!r},cwd={str(ROOT)!r},env={{**os.environ,**{overrides!r}}},'
              'stdout=log,stderr=subprocess.STDOUT,start_new_session=True); print(p.pid)')
    pid = int(command(['kubectl', 'exec', '-n', namespace, pod, '--',
        str(ROOT / '.pixi/envs/gpu/bin/python'), '-c', remote]).strip())
    receipt = dict(round=args.round, actual_steps=steps, launcher_pid=pid, job=allocation['job'],
        pod=pod, node=allocation['node'], run=str(run), recovery=str(recovery),
        no_retraining=True, utc=datetime.now(timezone.utc).isoformat())
    atomic_json(recovery / 'recovery.json', receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
