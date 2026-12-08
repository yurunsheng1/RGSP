"""Small, real-model retention checks; never start an RSI/train/eval loop.

Allocate once, run ``worker`` on that Pod, and ``release`` after validation.
Worker failures deliberately keep the same allocation available for debugging;
the allocation has a finite deadline as a final cleanup safeguard.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.zebra_checkpoint import atomic_json


def read(path):
    return json.loads(Path(path).read_text())


def allocate(control):
    import yaml
    from evaluation.zebra_cluster import command, configure_cluster, render_job, cleanup
    control.mkdir(parents=True, exist_ok=True)
    receipt = control / 'allocation.json'
    if receipt.exists():
        raise ValueError('Allocation already recorded; reuse it rather than submit again')
    os.environ.setdefault('KUBECONFIG', '/etc/kubeconfig')
    os.environ.setdefault('KUBE_USER_NAMESPACE', 'user-sxzhuang')
    os.environ.setdefault('KUEUE_USER_QUEUE', 'user-queue-sxzhuang')
    namespace = configure_cluster(control)
    name, docs = render_job(ROOT / 'scripts/runtime/hold_8gpu_node.sh', control, namespace, 5400)
    manifest = control / 'manifest.yaml'
    manifest.write_text(yaml.safe_dump_all(docs, sort_keys=False))
    state = dict(job=name, namespace=namespace, phase='submitting', purpose='retention-only smoke',
                 gpu_count=8, resources_released=False, manifest=str(manifest))
    atomic_json(receipt, state)
    try:
        job = next(d for d in docs if d['kind'] == 'Job')
        command(['kubectl', 'create', '-f', '-'], input=yaml.safe_dump(job, sort_keys=False))
        live = json.loads(command(['kubectl', 'get', 'job', name, '-n', namespace, '-o', 'json']))
        for doc in docs:
            if doc['kind'] != 'Job':
                doc['metadata']['ownerReferences'] = [dict(apiVersion='batch/v1', kind='Job',
                    name=name, uid=live['metadata']['uid'], blockOwnerDeletion=False)]
        manifest.write_text(yaml.safe_dump_all(docs, sort_keys=False))
        companions = [d for d in docs if d['kind'] != 'Job']
        if companions:
            command(['kubectl', 'create', '-f', '-'], input=yaml.safe_dump_all(companions, sort_keys=False))
        print('SMOKE_SUBMITTED', name, flush=True)
        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            pods = json.loads(command(['kubectl', 'get', 'pods', '-n', namespace,
                '-l', f'job-name={name}', '-o', 'json']))['items']
            if pods:
                pod = pods[0]
                state.update(pod=pod['metadata']['name'], node=pod['spec'].get('nodeName'),
                             phase=pod['status']['phase'])
                atomic_json(receipt, state)
                if state['phase'] in ('Failed', 'Succeeded'):
                    raise RuntimeError('Allocation terminated before smoke: ' + state['phase'])
                if state['phase'] == 'Running' and any(c.get('ready') for c in pod['status'].get('containerStatuses', [])):
                    print('SMOKE_READY', json.dumps(state), flush=True)
                    return
            time.sleep(5)
        raise TimeoutError('Smoke allocation queue timeout')
    except BaseException:
        cleanup(manifest, namespace)
        state.update(phase='allocation_failed', resources_released=True)
        atomic_json(receipt, state)
        raise


def release(control):
    from evaluation.zebra_cluster import cleanup
    state = read(control / 'allocation.json')
    cleanup(Path(state['manifest']), state['namespace'])
    state.update(resources_released=True, phase='released')
    atomic_json(control / 'allocation.json', state)
    print('SMOKE_RELEASED', state['job'], flush=True)


def nll_batch(model, records, target_format):
    import torch
    from transformers import AutoTokenizer
    from utils.vllm_utils import chat_template_kwargs
    from verl.trainer.solver_cagrad import build_teacher_forced_retention_batch
    tokenizer = AutoTokenizer.from_pretrained(model)
    prompts = [tokenizer.apply_chat_template([
        {'role': 'system', 'content': r['system']}, {'role': 'user', 'content': r['user']}],
        tokenize=False, add_generation_prompt=True, **chat_template_kwargs()) for r in records]
    tokenizer.padding_side = 'left'
    inputs = tokenizer(prompts, return_tensors='pt', padding=True, add_special_tokens=False)
    mask = inputs['attention_mask']
    batch = build_teacher_forced_retention_batch(tokenizer, dict(
        input_ids=inputs['input_ids'], attention_mask=mask,
        position_ids=(mask.cumsum(-1)-1).clamp_min(0),
        ground_truth=[r['answer'] for r in records]),
        max_response_length=16384, rollout_n=5, target_format=target_format)
    assert len(batch) == len(records)*5
    assert torch.all(batch.batch['response_mask'].sum(-1) > 0)
    return dict(groups=len(records), sequences=len(batch),
                target_lengths=batch.batch['response_mask'].sum(-1).tolist())


def worker(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.update(SKILL_SP_ENABLE_THINKING='false', TOKENIZERS_PARALLELISM='false',
        VLLM_ENABLE_V1_MULTIPROCESSING='0', VLLM_WORKER_MULTIPROC_METHOD='spawn',
        VLLM_DEEP_GEMM_WARMUP='skip', SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT='1',
        SKILL_SP_MAX_MODEL_LEN='24576', SKILL_SP_MAX_NUM_BATCHED_TOKENS='24576',
        SKILL_SP_MAX_PROMPT_LENGTH='8192', SKILL_SP_MAX_RESPONSE_LENGTH='16384',
        LOGICAL_SKILL_SP_SOLVER_MAX_TOKENS='16384',
        LOGICAL_SKILL_SP_RETENTION_GENERATION='free', SKILL_SP_QER_RETENTION_GENERATION='general_v2',
        API_BANK_DATA_DIR=str(ROOT / 'benchmarks/API-Bank'),
        SKILL_SP_QER_RETENTION_PROPOSALS=str(args.count), SKILL_SP_QER_MAX_SUPPLEMENTS='0',
        SKILL_SP_QER_RETENTION_MAX_TOKENS='8192')
    plastic = output / 'plastic.json'
    atomic_json(plastic, [])
    result = dict(model=args.model, initial_proposals_per_method=args.count,
                  optimizer_updates=0, benchmark_evaluations=0, passed=False)
    atomic_json(output / 'request.json', result)
    if args.method in ('both', 'zebra'):
        from logical_reasoning.engine_pool import EnginePool
        from logical_reasoning import prepare_solver
        bank = output / 'zebra_bank.json'
        engine = EnginePool(args.model, args.gpus, seed=1020, timeout=1200)
        prepare_solver.maintain(SimpleNamespace(previous=None, bank=bank, pool=plastic,
            qer=args.model, solver=args.model, gpus=args.gpus, round=1, proposals=args.count,
            retention_size=2, dataset=str(ROOT / 'benchmarks/ZebraLogicBench-private/grid_mode')), engine)
        report = read(str(bank) + '.report.json')
        assert report['capacity'] == 2 and report['new_anchors_parent_exact_correct']
        assert report['retention_generation'] == 'free'
        result['zebra'] = dict(report=report, nll=nll_batch(args.model, read(bank), 'logical'))
        atomic_json(output / 'zebra_passed.json', result['zebra'])
        print('ZEBRA_FREE_RETENTION_SMOKE_PASSED', flush=True)
    if args.method in ('both', 'api'):
        bank = output / 'api_bank.json'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.api_gpu))
        subprocess.run([sys.executable, '-u', '-m', 'skill_library.qer_retention_maintenance',
            args.model, args.model, str(bank), '1', '2', '--plastic', str(plastic)],
            cwd=ROOT, env=env, check=True, timeout=1800)
        report = read(str(bank) + '.report.json')
        assert report['size'] == 2 and report['retention_generation'] == 'general_v2'
        result['api'] = dict(report=report, nll=nll_batch(args.model, read(bank), 'tool_call'))
        atomic_json(output / 'api_passed.json', result['api'])
        print('API_GENERAL_RETENTION_SMOKE_PASSED', flush=True)
    result['passed'] = True
    atomic_json(output / 'smoke_passed.json', result)
    print('RETENTION_METHODS_SMOKE_PASSED', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('allocate', 'worker', 'release'))
    p.add_argument('--control', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--model', default='/data/hf/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554')
    p.add_argument('--count', type=int, default=16)
    p.add_argument('--method', choices=('both', 'zebra', 'api'), default='both')
    p.add_argument('--gpus', nargs='+', type=int, default=[0, 1])
    p.add_argument('--api-gpu', type=int, default=2)
    args = p.parse_args()
    if args.action == 'allocate':
        allocate(args.control.resolve())
    elif args.action == 'release':
        release(args.control.resolve())
    else:
        if args.output is None:
            p.error('worker requires --output')
        worker(args)


if __name__ == '__main__':
    main()
