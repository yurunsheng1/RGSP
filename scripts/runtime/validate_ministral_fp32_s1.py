"""Independent, frozen-data S1 precision control; never resume the live RSI run.

The production trainer is copied, not patched. The only optimizer-path override
is actor.fsdp.torch_dtype=fp32. A finite dedicated allocation runs training and
then the matched full evaluation on that same node, before releasing itself.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.zebra_checkpoint import atomic_json

NAME = 'ministral3_8b_fp32_solver_s1'
PARENT_NAME = 'qwen3-4b-ins_skill_logical_solver_v1'


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def logged_config(path):
    lines = [re.sub(r'^\(Runner pid=\d+\) ?', '', line)
             for line in Path(path).read_text(errors='replace').splitlines()
             if line.startswith('(Runner pid=')]
    text = '\n'.join(lines)
    start = text.index('{\n  "data":')
    return json.JSONDecoder().raw_decode(text[start:])[0]


def notify(run, event, text):
    """Reuse the existing notifier, without copying or logging credentials."""
    p = run / 'notifications.json'
    state = read(p) if p.exists() else {}
    if event in state:
        return
    protocol = read(run / 'PROTOCOL.json')
    env = {k: v for k, v in os.environ.items()
           if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    try:
        subprocess.run([protocol['runtime_python'], str(Path(protocol['workspace']) /
            'scripts/runtime/notify_feishu.py'), text], env=env, check=True, timeout=80)
        state[event] = {'utc': now(), 'message': text}
    except Exception as exc:
        state.setdefault('errors', []).append({'utc': now(), 'event': event, 'error': str(exc)})
    atomic_json(p, state)


def prepare(source, run):
    if run.exists():
        raise ValueError(f'Refusing existing experiment directory: {run}')
    c = logged_config(source / 'logs/s1.log')
    if c['worker']['actor']['fsdp']['torch_dtype'] != 'bf16':
        raise ValueError('Expected the original BF16 S1 configuration')
    if c['trainer']['load_checkpoint_path'] is not None:
        raise ValueError('Control must start from Base, not a resumed Solver')
    run.mkdir(parents=True)
    snapshot = run / 'source'
    snapshot.mkdir()
    for folder in ('verl', 'logical_reasoning', 'utils', 'examples', 'evaluation',
                   'experiment_orchestration', 'scripts', 'skill_library'):
        shutil.copytree(ROOT / folder, snapshot / folder,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    source_hashes = {str(p.relative_to(snapshot)): sha(p)
                     for p in snapshot.rglob('*') if p.is_file()}
    atomic_json(run / 'source_sha256.json', source_hashes)
    storage = run / 'Skill-SP'
    generated = storage / 'generated_question'
    generated.mkdir(parents=True)
    data_source = Path(c['data']['train_files'].rsplit('@', 1)[0])
    dataset = storage / 'datasets/train_pool'
    shutil.copytree(data_source, dataset)
    pool_source = source / f'Skill-SP/generated_question/{PARENT_NAME}_train_pool.json'
    pool = generated / 'train_pool.json'
    retention = generated / 'retention.json'
    shutil.copy2(pool_source, pool)
    shutil.copy2(c['data']['retention_files'], retention)
    shutil.copytree(source / 'Skill-SP/logical_skill_library', storage / 'logical_skill_library')
    provenance = {'training_pool': {'original': str(pool_source), 'copy': str(pool),
                                   'sha256': sha(pool)},
                  'retention': {'original': c['data']['retention_files'],
                                'copy': str(retention), 'sha256': sha(retention)}}
    provenance['dataset_files'] = {str(p.relative_to(dataset)): sha(p)
                                    for p in dataset.rglob('*') if p.is_file()}
    if len(read(pool)) != 3803 or len(read(retention)) != 256:
        raise ValueError('Unexpected original S1 pool or retention size')
    # Fixed, stratified diagnostic subset. No training statistics or selection
    # depend on it. Greedy n=1 is required by the existing trainer validation API.
    os.environ.update(SKILL_SP_MINISTRAL_NATIVE='1', SKILL_SP_MINISTRAL_FORMAT_PROMPTS='1',
                      SKILL_SP_MINISTRAL_SOLVER_FORMAT='last_table')
    from logical_reasoning.benchmark import load_zebra_samples
    from logical_reasoning.prompts import default_solver_system_prompt
    benchmark = ROOT / 'benchmarks/ZebraLogicBench-private/grid_mode'
    samples = load_zebra_samples(str(benchmark), require_answers=True)
    groups = defaultdict(list)
    from evaluation.zebra_accuracy_table import complexity_bucket_for_size
    for sample in samples:
        groups[complexity_bucket_for_size(sample['size'])].append(sample)
    selected = []
    rng = random.Random(25)
    for bucket in ('Small', 'Medium', 'Large', 'X-Large'):
        candidates = sorted(groups[bucket], key=lambda x: x['puzzle_id'])
        selected.extend(rng.sample(candidates, 8))
    validation = storage / 'datasets/fixed_validation.json'
    rows = [{'user': s['prompt'], 'system': default_solver_system_prompt(),
             'answer': json.dumps({'prompt': s['puzzle'], 'solution': s['solution']}, ensure_ascii=False),
             'puzzle_id': s['puzzle_id']} for s in selected]
    atomic_json(validation, rows)
    provenance['fixed_validation'] = {'count': len(rows), 'seed': 25,
        'ids': [s['puzzle_id'] for s in selected], 'sha256': sha(validation),
        'sampling': '8 per difficulty, greedy n=1, max_tokens=16384'}
    original = json.loads(json.dumps(c))
    c['data'].update(train_files=str(dataset) + '@train', val_files=str(validation) + '@train',
        retention_files=str(retention), format_prompt=str(snapshot / 'examples/format_prompt/logical_solver.jinja'))
    c['worker']['actor']['fsdp']['torch_dtype'] = 'fp32'
    # Move absolute code paths into the frozen snapshot, not the active worktree.
    for role in ('reward',):
        reward = c['worker'][role]['reward_function']
        c['worker'][role]['reward_function'] = (str(snapshot / Path(reward).relative_to(ROOT))
            + ':' + original['worker'][role]['reward_function_name'])
    c['worker']['rollout']['val_override_config'] = {'temperature': 0.0, 'n': 1}
    stage = storage / 'models' / NAME
    c['trainer'].update(max_steps=10, experiment_name=NAME, save_checkpoint_path=str(stage),
        val_before_train=True, val_freq=2, val_generations_to_log=32)
    atomic_json(run / 'original_config.json', original)
    atomic_json(run / 'trainer_config.json', c)
    atomic_json(run / 'INPUTS.json', provenance)
    # Obtain exactly the coordinator's defaults in its supported read-only mode.
    dry_env = {**os.environ, 'SKILL_SP_OUTPUT_DIR': str(run),
        'QWEN3_4B_MODEL_PATH': c['worker']['actor']['model']['model_path'],
        'LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH': str(benchmark),
        'LOGICAL_SKILL_SP_SOLVER_MAX_TOKENS': '16384',
        'LOGICAL_SKILL_SP_SOLVER_SINGLE_PASS': '1',
        'LOGICAL_SKILL_SP_SOLVER_MAX_STEPS': '10',
        'LOGICAL_SKILL_SP_PARALLEL_PREPARE': '1',
        'LOGICAL_SKILL_SP_RETENTION_GENERATION': 'fixed_family'}
    output = subprocess.run([sys.executable, str(snapshot / 'experiment_orchestration/zebra/run_full.py'),
        '--dry-run'], cwd=snapshot, env=dry_env, text=True, capture_output=True, check=True).stdout
    defaults = json.loads(output)['env']
    env = {k: v for k, v in defaults.items() if k.startswith(('SKILL_SP_', 'LOGICAL_', 'VLLM_', 'RAY_'))
           or k in ('STORAGE_PATH', 'CUDA_VISIBLE_DEVICES')}
    env.update(STORAGE_PATH=str(storage), SKILL_SP_OUTPUT_DIR=str(run),
        SKILL_SP_ENV_ROOT=str(snapshot), SKILL_SP_ROOT=str(snapshot),
        SKILL_SP_MINISTRAL_NATIVE='1', SKILL_SP_MINISTRAL_FORMAT_PROMPTS='1',
        SKILL_SP_MINISTRAL_SOLVER_FORMAT='last_table', SKILL_SP_ITERATION='0',
        SKILL_SP_DYNAMIC_SAMPLING='1', SKILL_SP_DYNAMIC_TARGET_GROUPS='128',
        SKILL_SP_DYNAMIC_MAX_REFILL_BATCHES='256', SKILL_SP_DYNAMIC_REMOVE_ALL_WRONG='0',
        SKILL_SP_SOLVER_SINGLE_PASS='1', SKILL_SP_SOLVER_POOL_PATH=str(pool),
        SKILL_SP_SOLVER_REMOVED_PATH='', SKILL_SP_DYNAMIC_STATS_PATH=str(generated / 'dynamic_stats.jsonl'),
        LOGICAL_SKILL_SP_CONFIG_PHASE='s', LOGICAL_SKILL_SP_CONFIG_ROUND='1',
        LOGICAL_SKILL_SP_CONFIG_STATS_DIR=str(storage / 'configuration_stats'),
        LOGICAL_SKILL_SP_SKIP_SOLVER_EVAL='1', WANDB_MODE='offline',
        HF_HOME=str(run / 'hf_cache'), HF_HUB_CACHE='/data/hf/hub',
        HF_DATASETS_CACHE=str(run / 'hf_cache/datasets'), HF_DATASETS_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', PYTHONPATH=str(snapshot),
        CUDA_HOME=str(Path(sys.executable).parent.parent), TOKENIZERS_PARALLELISM='false',
        OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', MALLOC_ARENA_MAX='1',
        NCCL_CUMEM_ENABLE='0', NCCL_P2P_DISABLE='1',
        RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION='.03')
    env.pop('SKILL_SP_TRAINER_EXTRA_ARGS', None)
    env.pop('ZEBRA_SHELL_SNAPSHOT_DIR', None)
    # Dedicated ephemeral root; never connect to or stop the other node's Ray.
    env['RAY_ADDRESS'] = 'local'
    atomic_json(run / 'environment.json', env)
    atomic_json(run / 'PROTOCOL.json', {'utc': now(), 'source_run': str(source),
        'workspace': str(ROOT), 'runtime_python': sys.executable, 'source_snapshot': str(snapshot),
        'model': c['worker']['actor']['model']['model_path'], 'name': NAME,
        'intervention': {'actor.fsdp.torch_dtype': {'original': 'bf16', 'control': 'fp32'}},
        'unchanged': ['AdamW lr=1e-6', 'BF16 compute', 'FP32 gradient reduction',
            'BF16 rollout TP=2 n=5', '200/adaptive single pass', '112 plastic +16 retention',
            'retention projection', 'KL=0.01', 'dense logprob code unchanged'],
        'diagnostic_differences': {'max_steps': 10, 'fixed_validation': provenance['fixed_validation'],
            'note': 'Additional validation calls may advance inference RNG; not a bitwise replay.'},
        'full_evaluation': {'puzzles': 1000, 'n': 8, 'temperature': 1, 'top_p': 1,
            'top_k': 40, 'seed': 0, 'max_tokens': 16384, 'reuse_same_node_after_training': True},
        'original_results': read(source / 'RESULTS.json'),
        'original_checkpoint_not_required_after_copy': True})
    atomic_json(run / 'STATUS.json', {'phase': 'prepared', 'utc': now()})
    print('PREPARED', run, flush=True)


def worker(run):
    protocol = read(run / 'PROTOCOL.json')
    env = {**os.environ, **read(run / 'environment.json')}
    env['PATH'] = str(Path(protocol['runtime_python']).parent) + ':' + env.get('PATH', '')
    env['SKILL_SP_RAY_SPILL_DIR'] = str(Path('/tmp') / ('fp32-spill-' + run.name))
    os.environ.update(env)
    source = Path(protocol['source_snapshot'])
    (run / 'logs').mkdir(exist_ok=True)
    def stage(phase, cmd, timeout):
        atomic_json(run / 'STATUS.json', {'phase': phase, 'utc': now(), 'pid': os.getpid()})
        with (run / 'logs' / (phase + '.log')).open('a') as log:
            process = subprocess.Popen(cmd, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
            atomic_json(run / 'STATUS.json', {'phase': phase, 'utc': now(), 'pid': os.getpid(),
                        'child_pid': process.pid, 'command': cmd})
            process.wait(timeout=timeout)
            if process.returncode:
                raise RuntimeError(f'{phase} exited {process.returncode}; see {run}/logs/{phase}.log')
    try:
        subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used',
                        '--format=csv,noheader'], check=True)
        config = read(run / 'trainer_config.json')
        config['worker']['reward']['reward_function'] = (
            str(source / 'examples/reward_function/logical_reasoning.py') + ':compute_accuracy_score')
        atomic_json(run / 'trainer_config.json', config)
        stage('s1', [protocol['runtime_python'], '-u', '-m', 'verl.trainer.main',
                     'config=' + str(run / 'trainer_config.json'),
                     'worker.reward.reward_function=' + str(source / 'examples/reward_function/logical_reasoning.py')
                     + ':compute_accuracy_score'], 43200)
        model_dir = run / 'Skill-SP/models' / NAME
        outcome = read(model_dir / 'solver_outcome.json')
        steps = outcome['actual_steps']
        if not 0 <= steps <= 10:
            raise ValueError('Invalid completed update count')
        model = Path(protocol['model'])
        if steps:
            actor = model_dir / f'global_step_{steps}/actor'
            stage('merge', [protocol['runtime_python'], str(source / 'scripts/model_merger.py'),
                            '--local_dir', str(actor)], 7200)
            model = actor / 'huggingface'
        from experiment_orchestration.zebra.checkpoint_artifacts import validate_hf_checkpoint
        artifacts = validate_hf_checkpoint(model)
        rows = [json.loads(line) for line in (model_dir / 'metrics.jsonl').read_text().splitlines()]
        trained = [row for row in rows if row.get('step', 0) > 0 and 'actor/grad_norm' in row]
        assert [x['step'] for x in trained] == list(range(1, steps + 1))
        assert all(math.isfinite(v) for x in trained for v in x.values() if isinstance(v, (int, float)))
        atomic_json(run / 'TRAINING_ACCEPTANCE.json', {'utc': now(), 'actual_steps': steps,
            'outcome': outcome, 'model': str(model), 'artifacts': artifacts,
            'main_parameter_dtype': 'fp32', 'compute_dtype': 'bf16', 'finite_metrics': True})
        notify(run, 'trained', f'Ministral FP32 独立 S1 对照训练完成：{steps} 次更新。'
            f'\n将复用本节点评测 1000题×8次。原 RSI 未改动。\n目录：{run}')
        # The trainer is a completed subprocess: its Ray/vLLM workers must be
        # stopped only on this dedicated node before the full evaluation.
        subprocess.run([str(Path(protocol['runtime_python']).parent / 'ray'), 'stop', '--force'],
                       cwd=source, env=env, check=True, timeout=120)
        stage('evaluation', ['bash', str(source / 'evaluation/zebra_evaluate.bash'), str(model), '16384'], 43200)
        evaluation = run / 'Skill-SP/evaluation' / str(model).replace('/', '_')
        summary = read(evaluation / 'accuracy_zebra_logic.json')
        original = protocol['original_results']
        result = {'Base': original['Base'], 'BF16_S1': original['S1'],
            'FP32_S1': {'model': str(model), 'actual_steps': steps, **summary,
                        'path': str(evaluation / 'results_zebra_logic.json')}}
        atomic_json(run / 'RESULTS.json', result)
        atomic_json(run / 'STATUS.json', {'phase': 'succeeded', 'utc': now(), 'actual_steps': steps})
        notify(run, 'evaluation', f'Ministral FP32 S1 对照评测完成：整题正确率 {summary["grid_accuracy"]:.2f}%，'
            f'解析率 {summary["parsed_rate"]:.2f}%。\nBase {original["Base"]["grid_acc_pct"]:.2f}%，'
            f'原 BF16 S1 {original["S1"]["grid_acc_pct"]:.2f}%。\n目录：{run}')
    except BaseException as exc:
        atomic_json(run / 'STATUS.json', {'phase': 'failed', 'utc': now(), 'error': str(exc)})
        notify(run, 'failed', f'Ministral FP32 S1 独立验证失败：{exc}\n目录：{run}')
        raise


def launch(run):
    import yaml
    from evaluation.zebra_cluster import command, configure_cluster, render_job, cleanup
    protocol = read(run / 'PROTOCOL.json')
    control = run / 'cluster'
    control.mkdir()
    namespace = configure_cluster(control)
    script = control / 'submit.sh'
    import shlex
    script.write_text('\n'.join(['#!/usr/bin/env bash', '#SBATCH --job-name=ministral-fp32-s1',
        '#SBATCH --gpus-per-task=nvidia.com/gpu:8', '#SBATCH --nodes=1', '#SBATCH --ntasks=1',
        'set -euo pipefail', f'cd {shlex.quote(protocol["source_snapshot"])}',
        f'exec {shlex.quote(protocol["runtime_python"])} -u scripts/runtime/validate_ministral_fp32_s1.py '
        f'worker --run {shlex.quote(str(run))}', '']))
    name, docs = render_job(script, control, namespace, 86400)
    manifest = control / 'manifest.yaml'
    manifest.write_text(yaml.safe_dump_all(docs, sort_keys=False))
    state = {'job': name, 'namespace': namespace, 'phase': 'submitting', 'utc': now(),
             'run': str(run), 'controller_pid': os.getpid()}
    atomic_json(control / 'allocation.json', state)
    try:
        job = next(d for d in docs if d['kind'] == 'Job')
        command(['kubectl', 'create', '-f', '-'], input=yaml.safe_dump(job))
        live = read_command(['kubectl', 'get', 'job', name, '-n', namespace, '-o', 'json'])
        companions = [d for d in docs if d['kind'] != 'Job']
        for doc in companions:
            doc['metadata']['ownerReferences'] = [{'apiVersion': 'batch/v1', 'kind': 'Job',
                'name': name, 'uid': live['metadata']['uid'], 'blockOwnerDeletion': False}]
        manifest.write_text(yaml.safe_dump_all(docs, sort_keys=False))
        if companions:
            command(['kubectl', 'create', '-f', '-'], input=yaml.safe_dump_all(companions))
        print('SUBMITTED', name, flush=True)
        started = time.monotonic()
        last_step = 0
        while time.monotonic() - started < 172800:
            live = read_command(['kubectl', 'get', 'job', name, '-n', namespace, '-o', 'json'])
            pods = read_command(['kubectl', 'get', 'pods', '-n', namespace,
                                 '-l', f'job-name={name}', '-o', 'json'])['items']
            if pods:
                pod = pods[0]
                state.update(pod=pod['metadata']['name'], node=pod['spec'].get('nodeName'),
                             pod_phase=pod['status']['phase'], utc=now())
            state['phase'] = read(run / 'STATUS.json')['phase']
            atomic_json(control / 'allocation.json', state)
            metrics = run / f'Skill-SP/models/{NAME}/metrics.jsonl'
            if metrics.exists():
                rows = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
                steps = [x['step'] for x in rows if 'actor/grad_norm' in x]
                if steps and max(steps) > last_step:
                    last_step = max(steps)
                    if last_step == 1:
                        notify(run, 'first_update', f'Ministral FP32 对照 S1 第 1 步已完成，'
                            f'独立节点 {state.get("node")}。Actor FP32、计算 BF16，训练正常。\n目录：{run}')
            conditions = {x['type'] for x in live.get('status', {}).get('conditions', [])
                          if x.get('status') == 'True'}
            if 'Failed' in conditions:
                raise RuntimeError(f'Dedicated validation Job failed: {live.get("status")}')
            if 'Complete' in conditions:
                if read(run / 'STATUS.json')['phase'] != 'succeeded':
                    raise RuntimeError('Job ended without a successful validation receipt')
                break
            time.sleep(20)
        else:
            raise TimeoutError('Independent validation exceeded its bounded allocation lifetime')
    except BaseException as exc:
        state.update(phase='failed', error=str(exc), utc=now())
        atomic_json(control / 'allocation.json', state)
        notify(run, 'allocation_failed', f'Ministral FP32 验证任务异常：{exc}\n目录：{run}')
        raise
    finally:
        cleanup(manifest, namespace)
        atomic_json(control / 'cleanup.json', {'utc': now(), 'resources_released': True,
                                              'job': name, 'namespace': namespace})
        notify(run, 'released', f'Ministral FP32 S1 独立验证节点已释放：{name}。'
            f'原 RSI 节点未操作。\n目录：{run}')


def read_command(args):
    from evaluation.zebra_cluster import command
    return json.loads(command(args))


def attach(run):
    """Monitor a repaired worker on the same allocation; never submit a new Job."""
    from evaluation.zebra_cluster import cleanup
    control = run / 'cluster'
    state = read(control / 'allocation.json')
    namespace, job = state['namespace'], state['job']
    state.update(controller_pid=os.getpid(), recovery=True)
    atomic_json(control / 'allocation.json', state)
    while True:
        status = read(run / 'STATUS.json')
        state.update(phase=status['phase'], utc=now())
        atomic_json(control / 'allocation.json', state)
        if status['phase'] == 'succeeded':
            cleanup(control / 'manifest.yaml', namespace)
            atomic_json(control / 'cleanup.json', {'utc': now(), 'resources_released': True,
                                                   'job': job, 'namespace': namespace})
            notify(run, 'released', f'Ministral FP32 S1 独立验证节点已释放：{job}。'
                f'原 RSI 节点未操作。\n目录：{run}')
            return
        if status['phase'] == 'failed':
            notify(run, 'recovery_failed', f'Ministral FP32 对照异常；保留独立节点以排查。'
                f'\n{status.get("error")}\n目录：{run}')
            return
        metrics = run / f'Skill-SP/models/{NAME}/metrics.jsonl'
        if metrics.exists():
            rows = [json.loads(x) for x in metrics.read_text().splitlines() if x.strip()]
            if any('actor/grad_norm' in x for x in rows):
                notify(run, 'first_update', f'Ministral FP32 对照 S1 首次更新已完成，'
                    f'独立节点 {state.get("node")}。原 RSI 未改动。\n目录：{run}')
        pods = read_command(['kubectl', 'get', 'pods', '-n', namespace,
                             '-l', f'job-name={job}', '-o', 'json'])['items']
        if not pods or any(p['status']['phase'] in ('Failed', 'Succeeded') for p in pods):
            notify(run, 'node_lost', f'Ministral FP32 对照独立节点异常终止：{job}\n目录：{run}')
            return
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'launch', 'worker', 'attach'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.action == 'prepare':
        if args.source is None:
            parser.error('--source is required for prepare')
        prepare(args.source.resolve(), run)
    elif args.action == 'worker':
        worker(run)
    elif args.action == 'attach':
        attach(run)
    else:
        launch(run)


if __name__ == '__main__':
    main()
