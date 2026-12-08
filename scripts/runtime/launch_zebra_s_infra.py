"""Submit an isolated allocation, launch finite-pool RSI, and attach its monitor."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import yaml
from evaluation.zebra_cluster import command, configure_cluster, render_job
from evaluation.zebra_checkpoint import atomic_json
from utils.vllm_utils import env_flag
from utils.gemma4_runtime import format_prompt_environment as gemma4_format_prompt_environment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--model-label', required=True)
    parser.add_argument('--runtime-python', type=Path,
                        help='Project-local interpreter for training and evaluation; defaults to this interpreter')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--solver-max-steps', type=int, default=15)
    parser.add_argument('--solver-max-tokens', type=int, default=int(os.getenv('LOGICAL_SKILL_SP_SOLVER_MAX_TOKENS','12288')))
    parser.add_argument('--enable-thinking', choices=('true', 'false'), default=os.getenv('SKILL_SP_ENABLE_THINKING'))
    parser.add_argument('--skip-base-eval', action='store_true', default=env_flag('LOGICAL_SKILL_SP_SKIP_BASELINE_EVAL'))
    parser.add_argument('--eval-async', choices=('true', 'false'),
                        default=os.getenv('ZEBRA_EVAL_ASYNC', 'true'),
                        help='Complete evaluation before the next round when false')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'benchmarks/ZebraLogicBench-private/grid_mode')
    parser.add_argument('--dry-run', action='store_true', help='Validate and print the protocol without allocating GPUs or sending notifications')
    args = parser.parse_args()
    args.model, args.run, args.control = (p.resolve() for p in (args.model, args.run, args.control))
    args.dataset = args.dataset.resolve()
    runtime_python = str(args.runtime_python.absolute()) if args.runtime_python else sys.executable
    if not Path(runtime_python).is_file():
        raise ValueError(f'Runtime interpreter missing: {runtime_python}')
    if args.solver_max_steps <= 0:
        raise ValueError('Solver max steps must be positive')
    if args.solver_max_tokens <= 0:
        raise ValueError('Solver output budget must be positive')
    if not (args.model / 'config.json').is_file():
        raise ValueError(f'Model config missing: {args.model}')
    if args.run.exists() and any(args.run.iterdir()):
        raise ValueError('Choose a fresh run directory')
    env = dict(ZEBRA_EVAL_ASYNC=args.eval_async, LOGICAL_SKILL_SP_QUESTIONER_ROLLOUT_TP='1',
        LOGICAL_SKILL_SP_SOLVER_MAX_TOKENS=str(args.solver_max_tokens),
        SKILL_SP_MAX_MODEL_LEN=str(8192+args.solver_max_tokens),
        LOGICAL_SKILL_SP_QUESTIONER_REWARD_GPU_SHARING='0',
        LOGICAL_SKILL_SP_SOLVER_MAX_STEPS=str(args.solver_max_steps),
        LOGICAL_SKILL_SP_PARALLEL_PREPARE='1', LOGICAL_SKILL_SP_SOLVER_SINGLE_PASS='1',
        LOGICAL_SKILL_SP_SOLVER_DISPATCH_BATCH_SIZE='0',
        LOGICAL_SKILL_SP_CHECKPOINT_KEEP_LATEST_ONLY=os.getenv('LOGICAL_SKILL_SP_CHECKPOINT_KEEP_LATEST_ONLY','1'),
        LOGICAL_SKILL_SP_CONFIG_GAMMA=os.getenv('LOGICAL_SKILL_SP_CONFIG_GAMMA', '0.75'),
        LOGICAL_SKILL_SP_CONFIG_W_MIN=os.getenv('LOGICAL_SKILL_SP_CONFIG_W_MIN', '0.01'))
    env['LOGICAL_SKILL_SP_SKIP_BASELINE_EVAL'] = '1' if args.skip_base_eval else '0'
    env['SKILL_SP_PYTHON'] = runtime_python
    env['LOGICAL_SKILL_SP_RUNTIME_PYTHON'] = runtime_python
    env.update(gemma4_format_prompt_environment(
        args.model, os.getenv('SKILL_SP_GEMMA4_SOLVER_FORMAT', 'last_table')))
    env.update({key:value for key,value in os.environ.items()
                if key.startswith('LOGICAL_SKILL_SP_DIFFICULTY_')
                or key in ('LOGICAL_SKILL_SP_BLUEPRINT_TAG_FALLBACK',
                           'LOGICAL_SKILL_SP_RETENTION_GENERATION')})
    if args.enable_thinking is not None:
        env['SKILL_SP_ENABLE_THINKING'] = args.enable_thinking
    # Validate the exact same protocol before any external submission. The shell
    # dry run checks the authorized dataset as well as the fresh output directory.
    validation = ['bash', str(ROOT / 'scripts/launch_qwen_zebra_projection.sh'), '--dry-run',
                  str(args.model), str(args.dataset), str(args.run)]
    subprocess.run(validation, cwd=ROOT,
        env={**os.environ, **env},
        check=True, capture_output=not args.dry_run)
    if args.dry_run:
        return
    args.control.mkdir(parents=True, exist_ok=True)
    allocation_path = args.control / 'allocation.json'
    if allocation_path.exists():
        raise ValueError('Allocation receipt already exists; refusing duplicate submission')
    namespace = configure_cluster(args.control)
    name, docs = render_job(ROOT / 'scripts/runtime/hold_8gpu_node.sh', args.control, namespace, 604800)
    job_doc = next(d for d in docs if d['kind'] == 'Job')
    manifest = args.control / 'manifest.yaml'
    manifest.write_text(yaml.safe_dump_all(docs, sort_keys=False))
    state = dict(job=name, namespace=namespace, node=None, phase='submitting', run=str(args.run),
                 model=str(args.model), model_label=args.model_label, gpu_count=8,
                 solver_max_steps=args.solver_max_steps, controller_pid=os.getpid(),
                 async_evaluation=args.eval_async == 'true')
    atomic_json(allocation_path, state)
    try:
        command(['kubectl', 'create', '-f', '-'], input=yaml.safe_dump(job_doc, sort_keys=False))
        live = json.loads(command(['kubectl', 'get', 'job', name, '-n', namespace, '-o', 'json']))
        for doc in docs:
            if doc['kind'] != 'Job':
                doc['metadata']['ownerReferences'] = [dict(apiVersion='batch/v1', kind='Job',
                    name=name, uid=live['metadata']['uid'], blockOwnerDeletion=False)]
        manifest.write_text(yaml.safe_dump_all(docs, sort_keys=False))
        companions = [d for d in docs if d['kind'] != 'Job']
        if companions:
            command(['kubectl', 'create', '-f', '-'], input=yaml.safe_dump_all(companions, sort_keys=False))
        print(f'Submitted {name}', flush=True)
        deadline = time.monotonic() + 86400
        while time.monotonic() < deadline:
            pods = json.loads(command(['kubectl', 'get', 'pods', '-n', namespace,
                '-l', f'job-name={name}', '-o', 'json']))['items']
            if pods:
                pod = pods[0]
                state.update(pod=pod['metadata']['name'], node=pod['spec'].get('nodeName'), phase=pod['status']['phase'])
                atomic_json(allocation_path, state)
                if state['phase'] in ('Failed', 'Succeeded'):
                    raise RuntimeError(f'Allocation terminated before launch: {state["phase"]}')
                if state['phase'] == 'Running' and any(c.get('ready') for c in pod['status'].get('containerStatuses', [])):
                    break
            job = json.loads(command(['kubectl', 'get', 'job', name, '-n', namespace, '-o', 'json']))
            if any(c['type'] == 'Failed' and c['status'] == 'True' for c in job.get('status', {}).get('conditions', [])):
                raise RuntimeError('Training allocation failed')
            time.sleep(10)
        else:
            command(['kubectl', 'delete', 'job,configmap,service', name, '-n', namespace,
                     '--ignore-not-found=true', '--wait=false'])
            raise TimeoutError('Training allocation queue timeout; request cancelled')
        env.update(KUBE_USER_NAMESPACE=namespace, KUEUE_USER_QUEUE=os.environ['KUEUE_USER_QUEUE'])
        launch = ['bash', str(ROOT / 'scripts/runtime/start_zebra_qwen8b.sh'), str(args.control),
                  str(args.run), str(args.model), str(args.dataset)]
        remote = ('import os,subprocess; '
            f'log=open({str(args.control / "launcher.log")!r},"a"); '
            f'p=subprocess.Popen({launch!r},cwd={str(ROOT)!r},env={{**os.environ,**{env!r}}},'
            'stdout=log,stderr=subprocess.STDOUT,start_new_session=True); print(p.pid)')
        result = command(['kubectl', 'exec', '-n', namespace, state['pod'], '--',
                          runtime_python, '-c', remote])
        state.update(launcher_pid=int(result.strip()), phase='launched')
        atomic_json(allocation_path, state)
        monitor = [sys.executable, '-u', str(ROOT / 'scripts/runtime/monitor_s_infra.py'),
            '--run', str(args.run), '--control', str(args.control), '--allocation', str(allocation_path),
            '--model-label', args.model_label, '--solver-max-steps', str(args.solver_max_steps)]
        with (args.control / 'monitor.log').open('a') as log:
            child = subprocess.Popen(monitor, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        state['monitor_pid'] = child.pid
        atomic_json(allocation_path, state)
        print(json.dumps(state), flush=True)
    except Exception as exc:
        state.update(phase='launch_failed', error=str(exc))
        atomic_json(allocation_path, state)
        direct = {k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
        subprocess.run([sys.executable, str(ROOT / 'scripts/runtime/notify_feishu.py'),
            f'{args.model_label} 启动失败：{exc}\n作业：{name}\n控制目录：{args.control}'],
            env=direct, timeout=80)
        raise


if __name__ == '__main__':
    main()
