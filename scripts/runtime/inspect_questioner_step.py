"""Run exactly one real 4B Q update, archive its outputs, then release the allocation."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.zebra_checkpoint import atomic_json

MODEL = Path('/data/hf/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554')


def notify(directory, event, message):
    env = {k: v for k, v in os.environ.items() if k.lower() not in ('http_proxy', 'https_proxy', 'all_proxy')}
    result = subprocess.run([str(ROOT / '.pixi/envs/gpu/bin/python'),
        str(ROOT / 'scripts/runtime/notify_feishu.py'), message],
        env=env, capture_output=True, text=True, timeout=80)
    atomic_json(directory / f'feishu_{event}.json',
                {'event': event, 'returncode': result.returncode, 'stderr': result.stderr[-2000:]})
    return result.returncode == 0


def summarize(run):
    audit = run / 'audit'
    inputs = json.loads(next(audit.glob('inputs_and_outputs_*.json')).read_text())
    compiled = json.loads(next(audit.glob('compiled_*.json')).read_text())
    graded = json.loads(next(audit.glob('graded_*.json')).read_text())
    metrics = [json.loads(line) for line in (run / 'Skill-SP/models/q_inspect/metrics.jsonl').read_text().splitlines()]
    assert len(inputs) == len(compiled) == len(graded) == 128
    groups = Counter(row['uid'] for row in inputs)
    assert len(groups) == 32 and set(groups.values()) == {4}, groups
    assert len(metrics) == 1 and metrics[0]['step'] == 1, metrics
    assert all(inputs[i]['output'] == compiled[i]['output'] for i in range(128))
    rows = [{**row, **{k: v for k, v in compiled[i].items() if k not in ('index', 'output')},
             **{k: v for k, v in graded[i].items() if k != 'index'}} for i, row in enumerate(inputs)]
    atomic_json(run / 'records_128.json', rows)
    prompt_groups = []
    for uid in groups:
        members = [row for row in rows if row['uid'] == uid]
        assert len({row['input_prompt'] for row in members}) == 1
        prompt_groups.append({'uid': uid, 'input_prompt': members[0]['input_prompt'],
                              'output_indices': [row['index'] for row in members]})
    atomic_json(run / 'input_prompts_32.json', prompt_groups)
    valid = [row for row in rows if row['reward']['contract_valid'] == 1]
    report = dict(input_groups=len(groups), generated=len(rows), compiled_valid=len(valid),
        solver_evaluated=sum(row['reward']['solver_evaluated'] for row in rows),
        invalid_reasons=dict(Counter(row['metadata'].get('logical_generation_reason', '')
            for row in rows if row['reward']['contract_valid'] != 1)),
        sizes=dict(Counter(row['sample']['size'] for row in valid)), metrics=metrics[0])
    atomic_json(run / 'summary.json', report)
    return report


def worker(run):
    os.chdir(ROOT)
    os.environ.update(SKILL_SP_OUTPUT_DIR=str(run), QWEN3_4B_MODEL_PATH=str(MODEL),
        LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH=str(ROOT / 'benchmarks/ZebraLogicBench-private/grid_mode'))
    env = runpy.run_path(str(ROOT / 'experiment_orchestration/zebra/run_full.py'))['E']
    env.update(PATH=str(ROOT / '.pixi/envs/gpu/bin') + ':' + env['PATH'],
        PYTHONPATH=str(ROOT), HF_HOME=str(ROOT / '.runtime/huggingface'), HF_HUB_CACHE='/data/hf/hub',
        CUDA_HOME=str(ROOT / '.pixi/envs/gpu'), NCCL_CUMEM_ENABLE='0', NCCL_P2P_DISABLE='1',
        LD_PRELOAD=str(ROOT / 'vendor/nccl-2.27.7/lib/libnccl.so.2'),
        SKILL_SP_ENV_ROOT=str(ROOT), SKILL_SP_ITERATION='0', SKILL_SP_RUN_SEED='1',
        SKILL_SP_DYNAMIC_SAMPLING='0', LOGICAL_SKILL_SP_TRAIN_GPUS='0,1,2,3',
        LOGICAL_SKILL_SP_QUESTIONER_MAX_STEPS='1', LOGICAL_SKILL_SP_QUESTIONER_EXPORT='0',
        LOGICAL_SKILL_SP_QUESTIONER_REWARD_GPU_SHARING='0',
        LOGICAL_SKILL_SP_QUESTIONER_ROLLOUT_TP='1', LOGICAL_SKILL_SP_QUESTIONER_AUDIT_DIR=str(run / 'audit'),
        LOGICAL_SKILL_SP_SOLVER_DISPATCH_TRACE=str(run / 'dispatch.jsonl'),
        SKILL_SP_VLLM_SERVICE_LOG_DIR=str(run / 'services'), PYTHONUNBUFFERED='1',
        RUN_ID='q-inspect-' + run.name)
    # Only one optimizer update, no evaluation or unnecessary checkpoint/export.
    env['SKILL_SP_TRAINER_EXTRA_ARGS'] += ' trainer.save_freq=-1 trainer.save_final=false trainer.logger=[console,jsonl]'
    atomic_json(run / 'config.json', {k: v for k, v in env.items()
        if k.startswith(('LOGICAL_', 'SKILL_SP_', 'NCCL_', 'CUDA', 'VLLM_', 'STORAGE'))})
    atomic_json(run / 'worker.json', {'phase': 'running', 'hostname': os.uname().nodename, 'pid': os.getpid()})
    started = time.monotonic()
    try:
        with (run / 'train.log').open('a') as log:
            result = subprocess.run(['bash', 'scripts/skill_logical_questioner_train_penalty.sh',
                str(MODEL), str(MODEL), 'q_inspect', '8192', '12288', '12288', '20480'],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=10800)
        if result.returncode:
            raise RuntimeError(f'Q training exited {result.returncode}; inspect {run / "train.log"}')
        report = summarize(run)
        atomic_json(run / 'worker.json', {'phase': 'complete', 'seconds': time.monotonic()-started,
                    'generated': report['generated'], 'valid': report['compiled_valid'], 'updates': 1})
    except BaseException as exc:
        atomic_json(run / 'worker.json', {'phase': 'failed', 'error': str(exc), 'seconds': time.monotonic()-started})
        raise


def controller(run):
    import yaml
    from evaluation.zebra_cluster import command, configure_cluster, render_job, cleanup
    run.mkdir(parents=True, exist_ok=False)
    control = run / 'allocation'
    control.mkdir()
    namespace = configure_cluster(control)
    script = control / 'worker.sh'
    # Finite Slurm job releases GPUs even if the login-node controller dies.
    script.write_text('\n'.join(['#!/usr/bin/env bash', '#SBATCH --job-name=q4b-structure-inspect',
        '#SBATCH --gpus-per-task=nvidia.com/gpu:8', '#SBATCH --nodes=1', '#SBATCH --ntasks=1',
        'set -euo pipefail', 'cd ' + shlex.quote(str(ROOT)),
        'exec ' + shlex.join([str(ROOT / '.pixi/envs/gpu/bin/python'), '-u', str(Path(__file__).resolve()),
                              '--worker', '--run', str(run)]), '']))
    name, docs = render_job(script, control, namespace, 14400)
    manifest = control / 'manifest.yaml'
    manifest.write_text(yaml.safe_dump_all(docs, sort_keys=False))
    state = {'phase': 'submitting', 'job': name, 'namespace': namespace, 'run': str(run),
             'controller_pid': os.getpid(), 'resources_released': False}
    def save():
        atomic_json(run / 'status.json', state)
    save()
    try:
        job = next(doc for doc in docs if doc['kind'] == 'Job')
        command(['kubectl', 'create', '-f', '-'], input=yaml.safe_dump(job))
        live = json.loads(command(['kubectl', 'get', 'job', name, '-n', namespace, '-o', 'json']))
        for doc in docs:
            if doc['kind'] != 'Job':
                doc['metadata']['ownerReferences'] = [dict(apiVersion='batch/v1', kind='Job', name=name,
                    uid=live['metadata']['uid'], blockOwnerDeletion=False)]
        manifest.write_text(yaml.safe_dump_all(docs, sort_keys=False))
        command(['kubectl', 'create', '-f', '-'], input=yaml.safe_dump_all(
            [doc for doc in docs if doc['kind'] != 'Job'], sort_keys=False))
        state['phase'] = 'queued'
        save()
        notify(control, 'submitted', f'4B 新版 Q 出题检查已提交，等待节点。仅 1 个训练 step，不做 S/evaluation。\n作业：{name}\n目录：{run}')
        deadline = time.monotonic() + 86400
        while time.monotonic() < deadline:
            live = json.loads(command(['kubectl', 'get', 'job', name, '-n', namespace, '-o', 'json']))
            conditions = {c['type'] for c in live.get('status', {}).get('conditions', []) if c['status'] == 'True'}
            pods = json.loads(command(['kubectl', 'get', 'pods', '-n', namespace,
                '-l', f'job-name={name}', '-o', 'json']))['items']
            running = next((p for p in pods if p['status']['phase'] == 'Running'), None)
            if running and state['phase'] == 'queued':
                state.update(phase='running', pod=running['metadata']['name'], node=running['spec'].get('nodeName'))
                save()
                notify(control, 'running', f'4B 新版 Q 单步测试已开始，节点 {state["node"]}。32×4 个输出，完成后自动释放。')
            if 'Failed' in conditions:
                raise RuntimeError(f'Job failed: {live["status"].get("conditions")}')
            if 'Complete' in conditions:
                receipt = json.loads((run / 'worker.json').read_text())
                if receipt['phase'] != 'complete':
                    raise RuntimeError(f'Worker did not finish the update: {receipt}')
                state.update(phase='complete', result=receipt)
                save()
                break
            time.sleep(15)
        else:
            raise TimeoutError('Q inspection allocation exceeded queue/runtime deadline')
    except BaseException as exc:
        state.update(phase='failed', error=str(exc))
        save()
    finally:
        try:
            cleanup(manifest, namespace)
            remaining = json.loads(command(['kubectl', 'get', 'pods', '-n', namespace,
                '-l', f'job-name={name}', '-o', 'json']))['items']
            if remaining:
                raise RuntimeError('Allocation Pod still present after cleanup')
            state['resources_released'] = True
        except BaseException as exc:
            state['cleanup_error'] = str(exc)
        save()
        if state['phase'] == 'complete':
            message = f'4B 新版 Q 第 1 step 训练完成。已保存 32 组输入、128 条生成输出、编译和 reward 记录。\n目录：{run}'
        else:
            message = f'4B 新版 Q 单步测试异常：{state.get("error")}\n目录：{run}'
        message += '\n计算资源已释放。' if state['resources_released'] else '\n资源释放未确认，需要检查。'
        state['notification_sent'] = notify(control, 'finished', message)
        save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if not (MODEL / 'config.json').is_file():
        raise FileNotFoundError(MODEL)
    if args.worker:
        worker(args.run.resolve())
    else:
        controller(args.run.resolve())
