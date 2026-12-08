"""Isolated Q-only three-update audit with selectable Qer thinking; Solver nonthinking."""
import argparse
from collections import Counter
import hashlib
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
from scripts.runtime.inspect_questioner_step import notify

MODEL = Path('/data/hf/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218')


def settings(run, enable_thinking=True):
    """Reuse production Q defaults; do not invoke the five-round coordinator."""
    os.environ.update(SKILL_SP_OUTPUT_DIR=str(run), QWEN3_4B_MODEL_PATH=str(MODEL),
        LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH=str(ROOT / 'benchmarks/ZebraLogicBench-private/grid_mode'))
    env = runpy.run_path(str(ROOT / 'experiment_orchestration/zebra/run_full.py'))['E']
    env.update(PATH=str(ROOT / '.pixi/envs/gpu/bin') + ':' + env['PATH'], PYTHONPATH=str(ROOT),
        HF_HOME=str(ROOT / '.runtime/huggingface'), HF_HUB_CACHE='/data/hf/hub',
        CUDA_HOME=str(ROOT / '.pixi/envs/gpu'), NCCL_CUMEM_ENABLE='0', NCCL_P2P_DISABLE='1',
        LD_PRELOAD=str(ROOT / 'vendor/nccl-2.27.7/lib/libnccl.so.2'),
        SKILL_SP_ENV_ROOT=str(ROOT), SKILL_SP_ITERATION='0', SKILL_SP_RUN_SEED='1',
        LOGICAL_SKILL_SP_CONFIG_ROUND='1', SKILL_SP_DYNAMIC_SAMPLING='0',
        LOGICAL_SKILL_SP_TRAIN_GPUS='0,1,2,3', LOGICAL_SKILL_SP_QUESTIONER_MAX_STEPS='3',
        LOGICAL_SKILL_SP_QUESTIONER_EXPORT='0', LOGICAL_SKILL_SP_QUESTIONER_VAL_BEFORE_TRAIN='false',
        LOGICAL_SKILL_SP_QUESTIONER_REWARD_GPU_SHARING='0', LOGICAL_SKILL_SP_QUESTIONER_ROLLOUT_TP='1',
        LOGICAL_SKILL_SP_STRUCTURE_CONTROL='1', LOGICAL_SKILL_SP_BLUEPRINT_MAX_TOKENS='8192',
        LOGICAL_SKILL_SP_GENERATE_MAX_TOKENS='8192',
        SKILL_SP_ENABLE_THINKING='true' if enable_thinking else 'false',
        SKILL_SP_VLLM_SERVICE_ENABLE_THINKING='false',
        LOGICAL_SKILL_SP_QUESTIONER_AUDIT_DIR=str(run / 'audit'),
        LOGICAL_SKILL_SP_SOLVER_DISPATCH_TRACE=str(run / 'dispatch.jsonl'),
        SKILL_SP_VLLM_SERVICE_LOG_DIR=str(run / 'services'),
        SKILL_SP_VLLM_SERVICE_HEALTH_TIMEOUT_SECONDS='600',
        PYTHONUNBUFFERED='1', RUN_ID='q8b-reasoning-' + run.name)
    env['SKILL_SP_TRAINER_EXTRA_ARGS'] += ' trainer.save_freq=-1 trainer.save_final=false trainer.logger=[console,jsonl]'
    return env


def summarize(run):
    audit = run / 'audit'
    groups = {stage: sorted(audit.glob(f'{stage}_*.json'), key=lambda p: int(p.stem.split('_')[-1]))
              for stage in ('inputs_and_outputs', 'compiled', 'graded')}
    if any(len(paths) != 3 for paths in groups.values()):
        raise RuntimeError(f'Expected 3 real reward calls per audit stage: {groups}')
    metrics = [json.loads(line) for line in
        (run / 'Skill-SP/models/q_reasoning/metrics.jsonl').read_text().splitlines()]
    if [m['step'] for m in metrics] != [1, 2, 3]:
        raise RuntimeError('Missing one of the three actual optimizer updates')
    summaries = []
    for index in range(3):
        inputs, compiled, graded = [json.loads(groups[s][index].read_text())
                                   for s in ('inputs_and_outputs', 'compiled', 'graded')]
        if not (len(inputs) == len(compiled) == len(graded) == 128):
            raise RuntimeError('Expected 32 prompts x 4 outputs for every Q step')
        uid_counts = Counter(row['uid'] for row in inputs)
        if len(uid_counts) != 32 or set(uid_counts.values()) != {4}:
            raise RuntimeError('Unexpected prompt grouping')
        records = []
        for i, row in enumerate(inputs):
            if row['output'] != compiled[i]['output']:
                raise RuntimeError('Input/output and compiler audit are misaligned')
            records.append({**row, **{k: v for k, v in compiled[i].items() if k not in ('index', 'output')},
                            **{k: v for k, v in graded[i].items() if k != 'index'}})
        atomic_json(run / f'step_{index+1}_records_128.json', records)
        prompts = []
        for uid in uid_counts:
            members = [r for r in records if r['uid'] == uid]
            if len({r['input_prompt'] for r in members}) != 1:
                raise RuntimeError('A four-output group used different prompts')
            prompts.append({'uid': uid, 'requested_skill_id': members[0]['requested_skill_id'],
                            'input_prompt': members[0]['input_prompt'],
                            'output_indices': [r['index'] for r in members]})
        atomic_json(run / f'step_{index+1}_input_prompts_32.json', prompts)
        valid = [r for r in records if r['reward']['contract_valid'] == 1]
        snapshot = json.loads((run / f'Skill-SP/configuration_stats/snapshots/round_0001_q_step_{index+1:04d}.json').read_text())
        entry = dict(step=index+1, generated=128, valid=len(valid),
            sizes=dict(Counter(r['sample']['size'] for r in valid)),
            fixed_counts=dict(Counter(r['sample']['generation_config']['compiler_spec']['fixed_count'] for r in valid)),
            observed_config_reuse=sum(r['sample']['generation_config_id'] in snapshot['configurations'] for r in valid),
            prior_observations=snapshot['record_count'],
            invalid_reasons=dict(Counter(r['metadata'].get('logical_generation_reason', '') for r in records if r not in valid)),
            thinking_closed=sum('</think>' in r['output'] for r in records),
            output_max_tokens=max(r['output_tokens'] for r in records),
            output_mean_tokens=sum(r['output_tokens'] for r in records)/128,
            at_output_cap=sum(r['output_tokens'] >= 8192 for r in records), metrics=metrics[index])
        summaries.append(entry)
    config = json.loads((run / 'config.json').read_text())
    summary = dict(model=str(MODEL), questioner_thinking=config['SKILL_SP_ENABLE_THINKING'] == 'true', solver_thinking=False,
                   difficulty_mode=config['LOGICAL_SKILL_SP_DIFFICULTY_MODE'],
                   blueprint_max_tokens=8192, solver_max_tokens=12288,
                   questioner_tp=1, evaluation=False, solver_training=False, steps=summaries)
    atomic_json(run / 'summary.json', summary)
    return summary


def worker(run, enable_thinking=True):
    os.chdir(ROOT)
    env = settings(run, enable_thinking=enable_thinking)
    atomic_json(run / 'config.json', {k: v for k, v in env.items()
        if k.startswith(('SKILL_SP_', 'LOGICAL_', 'NCCL_', 'VLLM_', 'CUDA', 'STORAGE'))})
    atomic_json(run / 'source_receipt.json', {'files': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        for name in ('logical_reasoning/initial_skills.json', 'logical_reasoning/structure.py',
                     'logical_reasoning/difficulty_controller.py', 'logical_reasoning/prompts.py',
                     'logical_reasoning/compiler.py', 'logical_reasoning/parsing.py',
                     'examples/reward_function/logical_questioner.py',
                     'logical_reasoning/configuration_stats.py', 'vllm_service_init/start.sh',
                     'scripts/logical_questioner_train_penalty.sh')}})
    started = time.monotonic()
    receipt = dict(phase='running', pid=os.getpid(), hostname=os.uname().nodename)
    atomic_json(run / 'worker.json', receipt)
    try:
        with (run / 'train.log').open('a') as log:
            result = subprocess.run(['bash', 'scripts/skill_logical_questioner_train_penalty.sh',
                str(MODEL), str(MODEL), 'q_reasoning', '8192', '8192', '12288', '20480'],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=14400)
        if result.returncode:
            raise RuntimeError(f'Q training exited {result.returncode}; see train.log')
        summary = summarize(run)
        receipt.update(phase='complete', seconds=time.monotonic()-started,
                       generated=sum(s['generated'] for s in summary['steps']))
    except BaseException as exc:
        receipt.update(phase='failed', error=str(exc), seconds=time.monotonic()-started)
        raise
    finally:
        atomic_json(run / 'worker.json', receipt)


def controller(run, enable_thinking=True):
    import yaml
    from evaluation.zebra_cluster import command, configure_cluster, render_job, cleanup
    run.mkdir(parents=True, exist_ok=False)
    control = run / 'allocation'
    control.mkdir()
    namespace = configure_cluster(control)
    name, docs = render_job(ROOT / 'scripts/runtime/hold_8gpu_node.sh', control, namespace, 172800)
    manifest = control / 'manifest.yaml'
    manifest.write_text(yaml.safe_dump_all(docs, sort_keys=False))
    mode_label = '开启reasoning' if enable_thinking else '关闭reasoning'
    state = dict(phase='submitting', job=name, namespace=namespace, run=str(run),
                 questioner_thinking=enable_thinking, solver_thinking=False,
                 controller_pid=os.getpid(), resources_released=False)
    save = lambda: atomic_json(run / 'status.json', state)
    save()
    try:
        job = next(d for d in docs if d['kind'] == 'Job')
        command(['kubectl', 'create', '-f', '-'], input=yaml.safe_dump(job))
        live = json.loads(command(['kubectl', 'get', 'job', name, '-n', namespace, '-o', 'json']))
        companions = [d for d in docs if d['kind'] != 'Job']
        for doc in companions:
            doc['metadata']['ownerReferences'] = [dict(apiVersion='batch/v1', kind='Job', name=name,
                uid=live['metadata']['uid'], blockOwnerDeletion=False)]
        manifest.write_text(yaml.safe_dump_all(docs, sort_keys=False))
        if companions:
            command(['kubectl', 'create', '-f', '-'], input=yaml.safe_dump_all(companions, sort_keys=False))
        state['phase'] = 'queued'
        save()
        notify(control, 'submitted', f'Qwen3-8B Questioner {mode_label} 测试已提交：仅 Q1 三个训练 step，无 S/评测。两层难度抽样50%门槛、60/10/30，精简prompt。Blueprint 上限8192，Solver打分关闭thinking、上限12288。\n作业：{name}\n目录：{run}')
        deadline = time.monotonic() + 86400
        while time.monotonic() < deadline:
            pods = json.loads(command(['kubectl', 'get', 'pods', '-n', namespace,
                '-l', f'job-name={name}', '-o', 'json']))['items']
            running = next((p for p in pods if p['status']['phase'] == 'Running'
                and any(c.get('ready') for c in p['status'].get('containerStatuses', []))), None)
            if running:
                state.update(phase='running', pod=running['metadata']['name'], node=running['spec'].get('nodeName'))
                break
            if any(p['status']['phase'] in ('Failed', 'Succeeded') for p in pods):
                raise RuntimeError('Allocation ended before worker launch')
            time.sleep(15)
        else:
            raise TimeoutError('Allocation queue timeout')
        launch = [str(ROOT / '.pixi/envs/gpu/bin/python'), '-u', str(Path(__file__).resolve()),
                  '--worker', '--run', str(run), '--enable-thinking', 'true' if enable_thinking else 'false']
        remote = ('import os,subprocess; '
            f'log=open({str(run / "worker_launcher.log")!r},"a"); '
            f'p=subprocess.Popen({launch!r},cwd={str(ROOT)!r},stdout=log,stderr=subprocess.STDOUT,start_new_session=True); print(p.pid)')
        pid = command(['kubectl', 'exec', '-n', namespace, state['pod'], '--',
                       str(ROOT / '.pixi/envs/gpu/bin/python'), '-c', remote])
        state['worker_pid'] = int(pid.strip())
        save()
        notify(control, 'running', f'Qwen3-8B {mode_label} Q1 三步测试开始，节点 {state["node"]}。保留每步32组输入和128条输出/blueprint/评分；完成后释放节点。')
        runtime_deadline = time.monotonic() + 18000
        while True:
            path = run / 'worker.json'
            receipt = json.loads(path.read_text()) if path.exists() else {}
            if receipt.get('phase') == 'complete':
                state.update(phase='complete', result=receipt)
                break
            if receipt.get('phase') == 'failed':
                raise RuntimeError(f'Q-only worker failed: {receipt.get("error")}')
            if time.monotonic() >= runtime_deadline:
                raise TimeoutError('Q-only worker exceeded five-hour runtime limit')
            live = json.loads(command(['kubectl', 'get', 'pods', '-n', namespace,
                '-l', f'job-name={name}', '-o', 'json']))['items']
            if not live or any(p['status']['phase'] in ('Failed','Succeeded') for p in live):
                raise RuntimeError('Allocation exited before successful completion')
            time.sleep(15)
        save()
        cleanup(manifest, namespace)
        remaining = json.loads(command(['kubectl', 'get', 'pods', '-n', namespace,
            '-l', f'job-name={name}', '-o', 'json']))['items']
        state['resources_released'] = not remaining
        save()
        summary = json.loads((run / 'summary.json').read_text())
        text = '\n'.join(f"step{s['step']}: 有效{s['valid']}/128，尺寸{s['sizes']}，fixed{s['fixed_counts']}，触顶{s['at_output_cap']}" for s in summary['steps'])
        state['notification_sent'] = notify(control, 'finished',
            f'Qwen3-8B {mode_label} Q1三个step完成，共384条输出；未运行S/评测。\n{text}\n资源已释放：{state["resources_released"]}\n目录：{run}')
        save()
    except BaseException as exc:
        state.update(phase='controller_error', error=str(exc))
        save()
        try:
            cleanup(manifest, namespace)
            remaining = json.loads(command(['kubectl', 'get', 'pods', '-n', namespace,
                '-l', f'job-name={name}', '-o', 'json']))['items']
            state['resources_released'] = not remaining
        except BaseException as cleanup_exc:
            state['cleanup_error'] = str(cleanup_exc)
        save()
        notify(control, 'controller_error', f'8B {mode_label} Q测试异常：{exc}\n资源已释放：{state["resources_released"]}\n{run}')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--enable-thinking', choices=('true', 'false'), default='true')
    args = parser.parse_args()
    if not (MODEL / 'config.json').is_file():
        raise FileNotFoundError(MODEL)
    if args.worker:
        worker(args.run.resolve(), enable_thinking=args.enable_thinking == 'true')
    else:
        controller(args.run.resolve(), enable_thinking=args.enable_thinking == 'true')
