"""Finite, isolated inference-only prompt probe on the untouched Ministral base.

prepare freezes all cases. request writes an immutable message batch for a
variant. serve loads existing EnginePool once and handles requested variants.
No reward/statistics recording, optimizer updates, or production prompt changes.
"""
import argparse
import collections
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def write_json(path, value):
    from evaluation.zebra_checkpoint import atomic_json
    atomic_json(path, value)


def configure():
    os.environ.update(LOGICAL_SKILL_SP_STRUCTURE_CONTROL='1', SKILL_SP_MINISTRAL_NATIVE='1',
        SKILL_SP_ENABLE_VLLM_CONTEXT_LIMIT='1', SKILL_SP_MAX_MODEL_LEN='24576',
        SKILL_SP_MAX_NUM_BATCHED_TOKENS='24576', SKILL_SP_TRUST_REMOTE_CODE='0',
        VLLM_ENABLE_V1_MULTIPROCESSING='0', VLLM_WORKER_MULTIPROC_METHOD='spawn',
        VLLM_DEEP_GEMM_WARMUP='skip', HF_HUB_CACHE='/data/hf/hub',
        HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')


def prepare(directory):
    from logical_reasoning.structure import controlled_questioner_messages
    from logical_reasoning.compiler_resources import normalize_compiler_spec
    from logical_reasoning.parsing import BLUEPRINT_RE, normalize_zebra_sample
    from logical_reasoning.prompts import default_solver_system_prompt, build_solver_prompt
    from evaluation.zebra_accuracy_table import complexity_bucket_for_size
    source = ROOT / 'runs/ministral3_8b_free_retention_rsi_20261024/Skill-SP'
    raw = json.loads((source / 'generated_question/qwen3-4b-ins_skill_logical_solver_v1_raw.json').read_text())
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'cases.json').exists():
        raise FileExistsError('Cases are immutable; choose a fresh directory')
    # Freeze the eight initial recipes so a concurrent RSI induction cannot alter the test.
    skills = []
    qcases = []
    for sid in [f'skill_{i:03d}' for i in range(1, 9)]:
        chosen = [r['metadata'] for r in raw if r['metadata']['skill_id'] == sid][:4]
        spec = normalize_compiler_spec(json.loads((source / f'logical_skill_library/packages/{sid}/compiler.json').read_text()))
        package = directory / 'library/packages' / sid
        package.mkdir(parents=True)
        write_json(package / 'compiler.json', spec)
        metadata = chosen[0]
        skills.append({'id': sid, 'name': metadata['skill_name'], 'description': metadata['skill_description'],
                       'skill_package_path': str(package)})
        for i, metadata in enumerate(chosen):
            assignment = {k: v for k, v in metadata.items() if k.startswith('assigned_')}
            skill_text = (f"Skill: {metadata['skill_name']}\nDescription: {metadata['skill_description']}\n"
                f"Required relation types: {json.dumps(spec['validation']['required_types'])}\n"
                f"Minimum relation counts: {json.dumps(spec['validation']['minimum_type_counts'])}")
            messages = controlled_questioner_messages(skill_text, sid, spec, '', assignment=assignment)
            example = json.loads(list(BLUEPRINT_RE.finditer(messages[-1]['content']))[-1][1])
            qcases.append({'id': f'{sid}_{i}', 'messages': messages, 'example': example,
                           'assignment': assignment, 'skill_id': sid, 'seed': 240000 + len(qcases)})
    write_json(directory / 'library/skills.json', skills)
    grouped = collections.defaultdict(list)
    for line in (ROOT / 'benchmarks/ZebraLogicBench-private/grid_mode/test.jsonl').read_text().splitlines():
        item = json.loads(line)
        grouped[complexity_bucket_for_size(item['size'])].append(item)
    scases = []
    for bucket in ('Small', 'Medium', 'Large', 'X-Large'):
        options = sorted(grouped[bucket], key=lambda x: x['id'])
        random.Random(20261024).shuffle(options)
        for item in options[:16]:
            normalized = normalize_zebra_sample(item)
            scases.append({'id': item['id'], 'bucket': bucket, 'truth': item,
                'messages': [{'role': 'system', 'content': default_solver_system_prompt()},
                             {'role': 'user', 'content': build_solver_prompt(item['puzzle'], normalized['solution'])}],
                'seed': 340000 + len(scases)})
    data = {'questioner': qcases, 'solver': scases}
    write_json(directory / 'cases.json', data)
    write_json(directory / 'protocol.json', {'model': json.loads((ROOT / '.runtime/ministral_model.json').read_text()),
        'cases_sha256': hashlib.sha256((directory / 'cases.json').read_bytes()).hexdigest(),
        'training': False, 'parser_changed': False, 'q_samples': 4, 's_samples': 2,
        'q_sampling': {'temperature': 1., 'top_p': .95, 'top_k': -1, 'max_tokens': 8192},
        's_sampling': {'temperature': 1., 'top_p': 1., 'top_k': 40, 'max_tokens': 16384},
        'balanced_solver_probe_not_benchmark_estimate': True,
        'selection': 'development comparison; same inputs and per-request seeds across all variants'})
    print('PREPARED', len(qcases), len(scases), flush=True)


def request(directory, variant):
    from logical_reasoning.ministral_format_prompts import questioner_messages, solver_messages
    cases = json.loads((directory / 'cases.json').read_text())
    inputs = copy.deepcopy(cases)
    for item in inputs['questioner']:
        item['messages'] = questioner_messages(item['messages'], variant, example=item['example'])
    for item in inputs['solver']:
        item['messages'] = solver_messages(item['messages'], variant)
    target = directory / f'request_{variant}.json'
    if target.exists():
        raise FileExistsError(target)
    write_json(target, {'variant': variant, 'inputs': inputs})
    print('REQUESTED', variant, flush=True)


def q_failure(text, example):
    from logical_reasoning.parsing import blueprint_answer_text, BLUEPRINT_RE, parse_zebra_blueprint_details, _strip_code_fence
    from logical_reasoning.structure import normalize_structure, apply_structure
    bp, info = parse_zebra_blueprint_details(text)
    text, reason = blueprint_answer_text(text)
    if reason:
        return reason
    matches = list(BLUEPRINT_RE.finditer(text))
    if len(matches) > 1:
        return 'multiple_blueprints'
    if matches and (text[:matches[0].start()] + text[matches[0].end():]).strip():
        return 'text_outside_blueprint'
    if bp is None:
        body = matches[0][1] if matches else text
        try:
            obj = json.loads(_strip_code_fence(body))
        except ValueError:
            return 'json_syntax_or_extra_text'
        try:
            normalize_structure(obj.get('structure'))
        except (ValueError, AttributeError) as exc:
            return 'structure:' + str(exc).split(':')[0]
        return 'blueprint_schema'
    return info['reason'] or 'post_parse_failure'


def summarize(directory, variant, results):
    from logical_reasoning.compiler import compile_questioner_output
    from logical_reasoning.parsing import parse_zebra_blueprint_details
    from logical_reasoning.grading import score_zebra_response
    summary = {'variant': variant, 'questioner': {}, 'solver': {}}
    for role, rows in results.items():
        counts = collections.Counter()
        groups = collections.defaultdict(collections.Counter)
        for row in rows:
            group = row['skill_id'] if role == 'questioner' else row['bucket']
            for output in row['outputs']:
                counts['total'] += 1
                groups[group]['total'] += 1
                counts['length_limited'] += output['finish_reason'] == 'length'
                if role == 'questioner':
                    sample, meta = compile_questioner_output(output['text'], seed=row['seed'],
                        library_path=str(directory / 'library/skills.json'), package_root=str(directory / 'library/packages'),
                        assignment=row['assignment'])
                    output['metadata'] = meta
                    output['compiled_sample'] = sample
                    bp, _ = parse_zebra_blueprint_details(output['text'])
                    counts['parsed'] += bp is not None
                    valid = sample is not None and meta['logical_generation_mode'] == 'blueprint'
                    counts['valid'] += valid
                    groups[group]['valid'] += valid
                    if not valid:
                        reason = q_failure(output['text'], row['example']) if bp is None else meta['logical_generation_reason']
                        counts[reason] += 1
                else:
                    score = score_zebra_response(output['text'], row['truth'])
                    output['score'] = score
                    counts['parsed'] += score['format'] == 1
                    counts['correct'] += score['full_puzzle'] == 1
                    counts['structure_valid'] += score['structure'] == 1
                    groups[group]['parsed'] += score['format'] == 1
                    groups[group]['correct'] += score['full_puzzle'] == 1
        summary[role] = {'counts': dict(counts), 'groups': dict(groups)}
    write_json(directory / f'outputs_{variant}.json', results)
    write_json(directory / f'summary_{variant}.json', summary)
    print('VARIANT_COMPLETE', json.dumps(summary), flush=True)


def serve(directory):
    from logical_reasoning.engine_pool import EnginePool
    from transformers import AutoTokenizer
    import vllm
    protocol = json.loads((directory / 'protocol.json').read_text())
    model = protocol['model']['snapshot']
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    write_json(directory / 'worker_status.json', {'phase': 'loading', 'host': os.uname().nodename})
    started = time.monotonic()
    with EnginePool(model, range(8), timeout=1800) as pool:
        write_json(directory / 'worker_status.json', {'phase': 'ready', 'host': os.uname().nodename})
        while time.monotonic() - started < 5400:
            if (directory / 'STOP').exists():
                break
            paths = sorted(directory.glob('request_*.json'))
            pending = [p for p in paths if not (directory / f"summary_{p.stem.removeprefix('request_')}.json").exists()]
            if not pending:
                time.sleep(2)
                continue
            request_path = pending[0]
            command = json.loads(request_path.read_text())
            variant = command['variant']
            results = command['inputs']
            for role, rows in results.items():
                write_json(directory / 'worker_status.json', {'phase': 'generating', 'variant': variant, 'role': role,
                                                             'host': os.uname().nodename})
                prompts = [tokenizer.apply_chat_template(row['messages'], tokenize=False,
                    add_generation_prompt=True, add_special_tokens=True) for row in rows]
                n = protocol['q_samples' if role == 'questioner' else 's_samples']
                sampling = protocol['q_sampling' if role == 'questioner' else 's_sampling']
                for prompt in prompts:
                    assert len(tokenizer.encode(prompt, add_special_tokens=False)) <= 8192
                outputs = pool.generate(prompts, vllm.SamplingParams(n=n, **sampling), seeds=[r['seed'] for r in rows])
                for row, prompt, out in zip(rows, prompts, outputs):
                    row['rendered_prompt'] = prompt
                    row['outputs'] = [{'text': o.text, 'finish_reason': o.finish_reason,
                                       'token_count': len(o.token_ids)} for o in out.outputs]
                write_json(directory / f'raw_{variant}_{role}.json', rows)
            summarize(directory, variant, results)
            write_json(directory / 'worker_status.json', {'phase': 'waiting', 'last_completed': variant,
                                                         'host': os.uname().nodename})
    write_json(directory / 'worker_status.json', {'phase': 'finished', 'host': os.uname().nodename})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'request', 'serve'))
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--variant', default='v1')
    args = parser.parse_args()
    configure()
    if args.action == 'prepare':
        prepare(args.directory)
    elif args.action == 'request':
        request(args.directory, args.variant)
    else:
        serve(args.directory)


if __name__ == '__main__':
    main()
