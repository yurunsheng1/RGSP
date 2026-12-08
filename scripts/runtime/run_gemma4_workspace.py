"""Run this branch's fixed Gemma RSI profile on eight already allocated GPUs.

The answer format is fixed in source on each published branch. This entrypoint
does not allocate, release, or require a particular Kubernetes Workspace.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.runtime.check_gemma4_environment import check_environment

ANSWER_FORMAT = 'last_table'
DEFAULT_SKIP_BASE_EVAL = True
DATA = ROOT / 'benchmarks/ZebraLogicBench-private/grid_mode'


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def environment(run, model, dataset=DATA, *, skip_base_eval=None):
    if skip_base_eval is None:
        skip_base_eval = DEFAULT_SKIP_BASE_EVAL
    prefixes = ('SKILL_SP_', 'LOGICAL_', 'GEMMA', 'QWEN', 'VLLM_', 'ZEBRA_',
                'RAY_', 'CUDA_VISIBLE_DEVICES', 'STORAGE_PATH', 'PYTHONPATH')
    env = {k: v for k, v in os.environ.items() if not k.startswith(prefixes)}
    env.update(SKILL_SP_PYTHON=sys.executable, LOGICAL_SKILL_SP_RUNTIME_PYTHON=sys.executable,
        SKILL_SP_OUTPUT_DIR=str(run), QWEN3_4B_MODEL_PATH=str(model),
        LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH=str(dataset), PYTHONPATH=str(ROOT),
        PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
        CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',
        CUDA_HOME=os.environ.get('CUDA_HOME', str(Path(sys.executable).parent.parent)),
        HF_HOME=os.environ.get('HF_HOME', str(ROOT / '.runtime/huggingface')),
        NCCL_CUMEM_ENABLE='0', NCCL_P2P_DISABLE='1', TOKENIZERS_PARALLELISM='false',
        ZEBRA_EVAL_ASYNC='false', ZEBRA_EVAL_TIMEOUT_SECONDS='43200',
        LOGICAL_SKILL_SP_QUESTIONER_ROLLOUT_TP='1',
        LOGICAL_SKILL_SP_QUESTIONER_REWARD_GPU_SHARING='0',
        LOGICAL_SKILL_SP_SOLVER_MAX_STEPS='10', LOGICAL_SKILL_SP_SOLVER_MAX_TOKENS='16384',
        SKILL_SP_MAX_MODEL_LEN='24576', LOGICAL_SKILL_SP_PARALLEL_PREPARE='1',
        LOGICAL_SKILL_SP_SOLVER_SINGLE_PASS='1', LOGICAL_SKILL_SP_SOLVER_DISPATCH_BATCH_SIZE='0',
        LOGICAL_SKILL_SP_CHECKPOINT_KEEP_LATEST_ONLY='1', LOGICAL_SKILL_SP_CONFIG_GAMMA='0.75',
        LOGICAL_SKILL_SP_CONFIG_W_MIN='0.01',
        LOGICAL_SKILL_SP_SKIP_BASELINE_EVAL='1' if skip_base_eval else '0',
        SKILL_SP_ENABLE_THINKING='false', SKILL_SP_GEMMA4_NATIVE='1',
        SKILL_SP_GEMMA4_SOLVER_FORMAT=ANSWER_FORMAT, LOGICAL_SKILL_SP_RETENTION_GENERATION='free',
        LOGICAL_SKILL_SP_DIFFICULTY_MODE='controller', LOGICAL_SKILL_SP_DIFFICULTY_INIT='[4,3,2]',
        LOGICAL_SKILL_SP_DIFFICULTY_TARGET_MIN_SHARE='0.5', LOGICAL_SKILL_SP_DIFFICULTY_N_MIN='8',
        LOGICAL_SKILL_SP_DIFFICULTY_PROB_CURRENT='0.6',
        LOGICAL_SKILL_SP_DIFFICULTY_PROB_SAME_GRID_FIXED='0.1',
        LOGICAL_SKILL_SP_DIFFICULTY_PROB_HARDER='0.3', LOGICAL_SKILL_SP_DIFFICULTY_BASE_TOP_K='3',
        LOGICAL_SKILL_SP_DIFFICULTY_HARDER_GRID_WINDOW='5')
    env['PATH'] = str(Path(sys.executable).parent) + ':' + env.get('PATH', '')
    return env


def command(run, model, dry_run=False, dataset=DATA):
    return ['bash', str(ROOT / 'scripts/launch_qwen_zebra_projection.sh'),
            *(['--dry-run'] if dry_run else []), '--eval-async', 'false',
            str(model), str(dataset), str(run)]


def preflight(run, model, env, dataset=DATA):
    packages = check_environment()
    if not (model / 'config.json').is_file():
        raise ValueError(f'Model config missing: {model}')
    if read(model / 'config.json').get('model_type') not in ('gemma4', 'gemma4_unified'):
        raise ValueError('This fixed launcher expects a Gemma 4 model')
    result = subprocess.run(command(run, model, True, dataset), cwd=ROOT, env=env,
                            text=True, capture_output=True, check=True, timeout=120)
    config = json.loads(result.stdout)
    assert config['rounds'] == 5 and config['questioner_steps'] == 3
    assert config['solver_steps'] == {'mode': 'single_pass', 'safety_limit': 10}
    assert config['eval'] == {'temperature': 1, 'n': 8, 'max_tokens': 16384,
                             'async': False, 'gpus': 8, 'tensor_parallel_size': 1}
    effective = config['env']
    assert effective['SKILL_SP_GEMMA4_SOLVER_FORMAT'] == ANSWER_FORMAT
    assert effective['LOGICAL_SKILL_SP_SKIP_BASELINE_EVAL'] == env['LOGICAL_SKILL_SP_SKIP_BASELINE_EVAL']
    assert effective['LOGICAL_SKILL_SP_RETENTION_GENERATION'] == 'free'
    assert effective['LOGICAL_SKILL_SP_DIFFICULTY_MODE'] == 'controller'
    assert effective['LOGICAL_SKILL_SP_SOLVER_ROLLOUT_BATCH_SIZE'] == '200'
    assert effective['SKILL_SP_MINISTRAL_FORMAT_PROMPTS'] == '0'
    assert effective['SKILL_SP_MINISTRAL_SOLVER_FORMAT'] == 'json'
    assert 'worker.rollout.tensor_parallel_size=1' in effective['SKILL_SP_TRAINER_EXTRA_ARGS']
    provenance = json.loads(metadata.distribution('transformers').read_text('direct_url.json'))
    assert packages['transformers'] == '5.18.0.dev0' and packages['tokenizers'] == '0.23.2'
    assert provenance['vcs_info']['commit_id'] == '5474a55e920f358d8382f3ecd3377edca979baa1'
    return dict(utc=now(), source=str(ROOT), source_copied=False, run=str(run), model=str(model),
        python=sys.executable, packages=packages, transformers_provenance=provenance,
        dataset=str(dataset), effective_dry_run=config, host=socket.gethostname(),
        new_allocation=False, release_on_completion=False,
        rounds=5, solver_max_steps=10,
        skip_base_evaluation=env['LOGICAL_SKILL_SP_SKIP_BASELINE_EVAL'] == '1',
        synchronous_evaluation=True, answer_protocol=ANSWER_FORMAT, rollout_tp=1)


def monitor(run, control, env, *, notify_feishu=False):
    with (control / 'monitor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = control / 'notifications.json'
        state = read(state_path) if state_path.exists() else dict(sent={}, errors=[])
        direct_env = {k: v for k, v in env.items()
                      if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}

        def notify(key, message):
            if key in state['sent']:
                return
            if notify_feishu:
                subprocess.run([sys.executable, str(ROOT / 'scripts/runtime/notify_feishu.py'), message],
                               env=direct_env, capture_output=True, text=True, timeout=80, check=True)
            state['sent'][key] = dict(utc=now(), message=message, feishu=notify_feishu)
            write(state_path, state)
            print('SENT', key, now(), flush=True)

        while True:
            try:
                if (control / 'launch.json').exists():
                    notify('started', f'Gemma 4B {ANSWER_FORMAT}：程序课程出题，TP1，同步评估。')
                for index in range(1, 6):
                    if (run / 'audit' / f'round{index}_TRAINING_COMPLETE.json').exists():
                        notify(f'round:{index}', f'Gemma 4B：第 {index} 轮迭代完成。')
                for name in ['Base', *[f'S{i}' for i in range(1, 6)]]:
                    path = run / 'audit' / f'{name}_EVAL_ACCEPTANCE.json'
                    if not path.exists():
                        continue
                    receipt = read(path)
                    assert receipt['total'] == 8000 and receipt['max_tokens'] == 16384
                    summary = read(run / 'Skill-SP/evaluation' /
                        receipt['model'].replace('/', '_') / 'accuracy_zebra_logic.json')
                    lines = [f'Gemma 4B {ANSWER_FORMAT} {name}：{receipt["grid_acc_pct"]:.2f}%']
                    for bucket in ('Small', 'Medium', 'Large', 'X-Large'):
                        lines.append(f'{bucket}：{summary["complexity_breakdown"][bucket]["grid_accuracy"]:.2f}%')
                    notify(f'eval:{name}', '\n'.join(lines))
                status = read(run / 'STATUS.json') if (run / 'STATUS.json').exists() else {}
                if status.get('phase') == 'failed':
                    notify('failed:' + str(status.get('utc')), 'Gemma 4B训练异常：'
                           + str(status.get('error', '未知错误'))[:250] + '。Workspace保留。')
                if (control / 'exit.json').exists():
                    result = read(control / 'exit.json')
                    if result['returncode']:
                        if status.get('phase') != 'failed':
                            notify('exit', f'Gemma 4B训练退出（{result["returncode"]}），Workspace保留。')
                        write(control / 'monitor_finished.json', dict(utc=now(), phase='failed'))
                        return
                    evaluations = ([] if env['LOGICAL_SKILL_SP_SKIP_BASELINE_EVAL'] == '1'
                                   else ['Base']) + [f'S{i}' for i in range(1, 6)]
                    required = {f'round:{i}' for i in range(1, 6)} | {
                        f'eval:{name}' for name in evaluations}
                    assert status.get('phase') == 'finished' and required <= state['sent'].keys()
                    notify('finished', 'Gemma 4B：5轮迭代及同步Evaluation完成。')
                    write(control / 'monitor_finished.json', dict(utc=now(), phase='finished'))
                    return
                write(control / 'monitor_heartbeat.json', dict(pid=os.getpid(), utc=now(),
                    phase=status.get('phase', 'starting'), workspace_retained=True))
            except Exception as exc:
                state['errors'] = (state['errors'] + [dict(utc=now(), error=str(exc))])[-30:]
                write(state_path, state)
                print(type(exc).__name__, str(exc), flush=True)
            time.sleep(20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, default=DATA)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--control', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--monitor-only', action='store_true')
    parser.add_argument('--notify-feishu', action='store_true',
                        help='Use locally configured .runtime/feishu_channel.json and feishu.local.env')
    base = parser.add_mutually_exclusive_group()
    base.add_argument('--skip-base-eval', dest='skip_base_eval', action='store_true')
    base.add_argument('--include-base-eval', dest='skip_base_eval', action='store_false')
    parser.set_defaults(skip_base_eval=DEFAULT_SKIP_BASE_EVAL)
    args = parser.parse_args()
    run, model, dataset = args.run.resolve(), args.model.resolve(), args.dataset.resolve()
    control = args.control.resolve() if args.control else Path(str(run) + '_control')
    env = environment(run, model, dataset, skip_base_eval=args.skip_base_eval)
    if args.monitor_only:
        monitor(run, control, env, notify_feishu=args.notify_feishu)
        return
    receipt = preflight(run, model, env, dataset)
    if args.dry_run:
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        return
    assert not run.exists() or not any(run.iterdir()), 'Refusing to overwrite an existing experiment'
    control.mkdir(parents=True, exist_ok=True)
    with (control / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (control / 'launch.json').exists(), 'Refusing duplicate launch'
        gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                                       '--format=csv,noheader'], text=True)
        assert not gpu.strip(), gpu
        write(control / 'PREFLIGHT.json', receipt)
        hashes = {}
        for folder in ('logical_reasoning', 'verl', 'utils', 'experiment_orchestration', 'evaluation',
                       'scripts', 'examples', 'skill_library', 'question_generate', 'question_evaluate'):
            for path in (ROOT / folder).rglob('*'):
                if path.is_file() and path.suffix in ('.py', '.sh', '.bash', '.yaml', '.jinja'):
                    hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        write(control / 'source_sha256.json', hashes)
        launch = dict(pid=os.getpid(), utc=now(), run=str(run), source=str(ROOT), source_copied=False,
                      host=socket.gethostname(), rounds=5, solver_max_steps=10,
                      skip_base_evaluation=args.skip_base_eval,
                      async_evaluation=False, rollout_tp=1, release_on_completion=False)
        write(control / 'launch.json', launch)
        with (control / 'monitor.log').open('a') as log:
            child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                '--model', str(model), '--dataset', str(dataset),
                '--run', str(run), '--control', str(control), '--monitor-only',
                '--skip-base-eval' if args.skip_base_eval else '--include-base-eval',
                *(['--notify-feishu'] if args.notify_feishu else [])],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        launch['monitor_pid'] = child.pid
        code = 1
        try:
            process = subprocess.Popen(command(run, model, dataset=dataset), cwd=ROOT, env=env)
            launch.update(child_pid=process.pid, command=command(run, model, dataset=dataset))
            write(control / 'launch.json', launch)
            code = process.wait()
            if code:
                raise RuntimeError(f'RSI launcher failed with exit {code}')
            assert read(run / 'STATUS.json')['phase'] == 'finished'
            expected = ([] if args.skip_base_eval else ['Base']) + [f'S{i}' for i in range(1, 6)]
            assert set(read(run / 'RESULTS.json')) == set(expected)
            print('FIVE_ROUNDS_COMPLETE_WORKSPACE_RETAINED', flush=True)
        except BaseException:
            code = code or 1
            traceback.print_exc()
            raise
        finally:
            write(control / 'exit.json', dict(returncode=code, utc=now(),
                  workspace_retained=True, release_on_completion=False, run=str(run)))


if __name__ == '__main__':
    main()
