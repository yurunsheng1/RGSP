"""Isolated answer-format experiment. Never imported by training or evaluation.

Freeze matched cases, compare production JSON against two plain-text answer
contracts, and retain exact prompts/outputs. No repair, ground-truth-assisted
extraction, optimizer updates, production prompt changes, or stats writes.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.zebra_checkpoint import atomic_json

VARIANTS = ('baseline_json', 'answer_table', 'house_lines')
SUPPORTED = VARIANTS + ('answer_table_reasoning', 'solution_json_reasoning')
SOURCE = ROOT / 'runs/ministral3_8b_fixed_retention_rsi_20261024'


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def parse_answer(text, variant):
    """Read a single explicit answer; never infer cells or consult truth."""
    from logical_reasoning.parsing import parse_zebra_response, normalize_solution
    if variant == 'baseline_json':
        parsed = parse_zebra_response(text)
        return (parsed['solution'], None) if parsed else (None, 'json_parse_failed')
    variant = variant.removesuffix('_reasoning')
    if text.count('<answer>') != 1 or text.count('</answer>') != 1:
        return None, 'missing_or_multiple_answer_blocks'
    before, rest = text.split('<answer>')
    body, after = rest.split('</answer>')
    if after.strip():
        return None, 'text_after_answer'
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    grid = {}
    if variant == 'solution_json':
        def unique_pairs(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError('duplicate JSON key')
                result[key] = value
            return result
        try:
            grid = json.loads(body, object_pairs_hook=unique_pairs)
        except (ValueError, TypeError):
            return None, 'answer_json_invalid'
    elif variant == 'answer_table':
        rows = []
        for line in lines:
            if not (line.startswith('|') and line.endswith('|')):
                return None, 'invalid_table_line'
            rows.append([cell.strip() for cell in line[1:-1].split('|')])
        if not rows or len(rows[0]) < 2 or rows[0][0] != 'House':
            return None, 'invalid_table_header'
        columns = rows[0][1:]
        if len(set(columns)) != len(columns) or any(not c for c in columns):
            return None, 'duplicate_or_empty_column'
        data = rows[1:]
        if data and all(re.fullmatch(r':?-{3,}:?', c) for c in data[0]):
            if len(data[0]) != len(rows[0]):
                return None, 'invalid_separator_width'
            data = data[1:]
        for row in data:
            if len(row) != len(columns) + 1 or not re.fullmatch(r'[1-9]\d*', row[0]):
                return None, 'invalid_table_row'
            house = 'House ' + row[0]
            if house in grid:
                return None, 'duplicate_house'
            grid[house] = dict(zip(columns, row[1:]))
    elif variant == 'house_lines':
        house = None
        for line in lines:
            match = re.fullmatch(r'House ([1-9]\d*):', line)
            if match:
                house = 'House ' + match[1]
                if house in grid:
                    return None, 'duplicate_house'
                grid[house] = {}
            else:
                if house is None or ':' not in line:
                    return None, 'invalid_key_value_line'
                key, value = [part.strip() for part in line.split(':', 1)]
                if key in grid[house]:
                    return None, 'duplicate_attribute'
                grid[house][key] = value
    else:
        raise ValueError(variant)
    normalized = normalize_solution(grid)
    return (normalized, None) if normalized else (None, 'invalid_grid')


def parse_last_table(text):
    """Read the last contiguous pipe table only; never choose an earlier table.

    This independent post-hoc diagnostic uses no tags, answer keys, expected
    schema, correctness oracle, earlier-candidate fallback, or text repair.
    """
    blocks, active = [], []
    for line in text.splitlines() + ['']:
        if line.strip().startswith('|') and line.strip().endswith('|'):
            active.append(line)
        elif active:
            blocks.append('\n'.join(active))
            active = []
    if not blocks:
        return None, 'no_table'
    return parse_answer('<answer>\n' + blocks[-1] + '\n</answer>', 'answer_table')


def table_reextract(directory):
    from logical_reasoning.grading import score_zebra_response
    cases = {r['id']: r for r in read(directory / 'cases.json')}
    report = {}
    for variant in ('answer_table', 'answer_table_reasoning'):
        path = directory / f'outputs_{variant}.json'
        if not path.exists():
            continue
        groups = defaultdict(Counter)
        answers = []
        for row in read(path):
            scores = []
            for i, output in enumerate(row['outputs']):
                grid, error = parse_last_table(output['text'])
                score = (score_zebra_response(json.dumps({'solution': grid}), cases[row['id']]['truth'])
                         if grid is not None else dict(full_puzzle=0., structure=0., cell=0.))
                scores.append(score['full_puzzle'])
                answers.append(dict(id=row['id'], output_index=i, error=error, solution=grid, score=score))
                for key in ('all', row['source'], row['group']):
                    c = groups[key]
                    c['outputs'] += 1
                    c['parsed'] += grid is not None
                    c['correct'] += score['full_puzzle']
                    c['structure'] += score['structure']
                    c['length_limited'] += output['finish_reason'] == 'length'
                    if error:
                        c['error:' + error] += 1
            for key in ('all', row['source'], row['group']):
                c = groups[key]
                c['questions'] += 1
                n = sum(scores)
                c['all_wrong_groups' if not n else 'all_correct_groups'
                  if n == len(scores) else 'mixed_groups'] += 1
        report[variant] = dict(groups=groups, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        atomic_json(directory / f'last_table_answers_{variant}.json', answers)
    atomic_json(directory / 'last_table_analysis.json', dict(
        post_hoc=True, no_new_generation=True, selection='Last contiguous pipe table only, no earlier fallback',
        extraction_uses_ground_truth=False, variants=report))
    return report


def messages(case, variant):
    from logical_reasoning.ministral_format_prompts import solver_messages
    from logical_reasoning.prompts import default_solver_system_prompt, build_solver_prompt
    solution = case['truth']['solution']
    if variant == 'baseline_json':
        return solver_messages([
            {'role': 'system', 'content': default_solver_system_prompt()},
            {'role': 'user', 'content': build_solver_prompt(case['puzzle'], solution)}], 'v3')
    explicit_reasoning = variant.endswith('_reasoning')
    variant = variant.removesuffix('_reasoning')
    columns = list(next(iter(solution.values())))
    n_houses = len(solution)
    common = (
        'You solve logic-grid puzzles. Use every clue, assign each attribute value '
        'exactly once, and check the completed grid against all constraints. '
        'Write your reasoning as ordinary text, with normal line breaks. '
        'Do not encode reasoning as JSON. Then output exactly one <answer>...</answer> '
        'block containing the complete final answer. End immediately after </answer>.'
    )
    if explicit_reasoning:
        common = (
            'You solve logic-grid puzzles. Use every clue, assign each attribute value '
            'exactly once, and check the completed grid against all constraints. '
            'Your response must have two parts in this order. First, begin with Reasoning: '
            'and solve the puzzle step by step in ordinary prose. Combine clues, resolve '
            'contradictions, and check the completed grid. Do not skip the reasoning or '
            'jump straight to the answer. This reasoning is plain text, not a JSON string; '
            'normal line breaks and quotation marks are allowed. Only after finishing '
            'your reasoning, write exactly one <answer>...</answer> block containing the '
            'complete final grid. End immediately after </answer>.'
        )
    if variant == 'solution_json':
        shape = json.dumps({f'House {i}': {c: 'VALUE' for c in columns}
                            for i in range(1, n_houses + 1)}, indent=2)
        detail = ('Inside <answer>, write only the final grid as the JSON object below. '
                  'Use the exact house and attribute keys. Do not put reasoning in JSON: '
                  'all reasoning belongs in the plain-text first part, before <answer>. '
                  'Do not put code fences inside the answer block.')
    elif variant == 'answer_table':
        shape = ('| House | ' + ' | '.join(columns) + ' |\n'
                 + '| --- | ' + ' | '.join('---' for _ in columns) + ' |\n'
                 + '\n'.join('| ' + str(i) + ' | ' + ' | '.join('VALUE' for _ in columns) + ' |'
                             for i in range(1, n_houses + 1)))
        detail = ('Inside <answer>, use only one Markdown table in exactly the shape below. '
                  'Use the exact header names and explicit house numbers. Each row must '
                  'have one value per attribute. Do not put reasoning, bullets, JSON, '
                  'or code fences inside the answer block.')
    else:
        shape = '\n'.join('House ' + str(i) + ':\n' + '\n'.join(c + ': VALUE' for c in columns)
                          for i in range(1, n_houses + 1))
        detail = ('Inside <answer>, use only the house blocks below. Write House N: on '
                  'its own line, then exactly one Attribute: value line per attribute. '
                  'Use the exact attribute names. Do not add bullets, JSON quotes, '
                  'code fences, or reasoning inside the answer block.')
    user = (case['puzzle'].strip() + '\n\nSolve the puzzle and fill every cell. '
            'Each value for an attribute must be used exactly once.\n' + detail
            + '\nReplace each VALUE with your actual answer; do not output placeholders. '
            'Use values exactly as written in the puzzle.\n\nFinal answer format:\n<answer>\n'
            + shape + '\n</answer>')
    if explicit_reasoning:
        user += ('\n\nThe block above specifies only the final answer format, not your '
                 'whole response. Start with Reasoning: and derive the answer step by step '
                 'before writing that block. Do not copy the example or fill the grid '
                 'without first reasoning through the clues.')
    return [{'role': 'system', 'content': common}, {'role': 'user', 'content': user}]


def prepare(directory):
    from logical_reasoning.parsing import normalize_zebra_sample
    from evaluation.zebra_accuracy_table import complexity_bucket_for_size
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'protocol.json').exists():
        raise FileExistsError('Use a fresh directory')
    cases = []
    pool_path = SOURCE / 'Skill-SP/generated_question/qwen3-4b-ins_skill_logical_solver_v1_train_pool.json'
    pool = read(pool_path)
    for i in range(1, 9):
        sid = f'skill_{i:03d}'
        candidates = [r for r in pool if r['skill_id'] == sid]
        random.Random(251025 + i).shuffle(candidates)
        if len(candidates) < 4:
            raise ValueError('Not enough cases for ' + sid)
        for j, item in enumerate(candidates[:4]):
            truth = normalize_zebra_sample(item)
            cases.append(dict(id=f'plastic_{sid}_{j}', source='plastic', group=sid,
                              puzzle=item['prompt'], truth=truth))
    benchmark = ROOT / 'benchmarks/ZebraLogicBench-private/grid_mode/test.jsonl'
    buckets = defaultdict(list)
    for line in benchmark.read_text().splitlines():
        item = json.loads(line)
        buckets[complexity_bucket_for_size(item['size'])].append(item)
    for i, bucket in enumerate(('Small', 'Medium', 'Large', 'X-Large')):
        candidates = sorted(buckets[bucket], key=lambda x: x['id'])
        random.Random(251125 + i).shuffle(candidates)
        for item in candidates[:8]:
            cases.append(dict(id=item['id'], source='benchmark', group=bucket,
                              puzzle=item['puzzle'], truth=normalize_zebra_sample(item)))
    for i, case in enumerate(cases):
        case['seed'] = 25102500 + i
    atomic_json(directory / 'cases.json', cases)
    protocol = dict(model=read(ROOT / '.runtime/ministral_model.json'), variants=VARIANTS,
        cases_sha256=hashlib.sha256((directory / 'cases.json').read_bytes()).hexdigest(),
        train_pool_sha256=hashlib.sha256(pool_path.read_bytes()).hexdigest(),
        benchmark_sha256=hashlib.sha256(benchmark.read_bytes()).hexdigest(),
        samples=5, sampling=dict(temperature=1., top_p=1., top_k=40, max_tokens=16384),
        context=24576, training=False, production_code_changed=False,
        no_answer_repair=True, case_count=len(cases), benchmark_is_balanced_diagnostic=True,
        selection='Exploratory development comparison, not a held-out benchmark estimate', utc=now())
    atomic_json(directory / 'protocol.json', protocol)
    for variant in VARIANTS:
        atomic_json(directory / f'request_{variant}.json',
                    [dict(id=c['id'], seed=c['seed'], messages=messages(c, variant)) for c in cases])
    # Read saved responses only; no regeneration or training artifact changes.
    old = ROOT / 'runs/ministral_format_probe_20261024T150134Z/outputs_v3.json'
    rows = read(old)['solver'] if old.exists() else []
    counts = Counter()
    for row in rows:
        for output in row['outputs']:
            text = output['text']
            counts['outputs'] += 1
            counts['strict_parsed'] += parse_answer(text, 'baseline_json')[0] is not None
            counts['pipe_table_present'] += bool(re.search(r'^\s*\|.*\|\s*$', text, re.M))
            counts['house_label_present'] += bool(re.search(r'House\s+\d+', text))
    atomic_json(directory / 'historical_audit.json', dict(source=str(old), counts=dict(counts)))
    print('PREPARED', directory, len(cases), flush=True)


def score_output(text, variant, truth):
    from logical_reasoning.grading import score_zebra_response
    solution, error = parse_answer(text, variant)
    if solution is None:
        return dict(parsed=False, correct=False, structure=False, cell=0., error=error)
    # Only reserialize the extracted cells. This is not an answer correction.
    result = score_zebra_response(json.dumps({'solution': solution}), truth)
    return dict(parsed=True, correct=bool(result['full_puzzle']),
                structure=bool(result['structure']), cell=result['cell'], error=None,
                extracted_solution=solution)


def summarize(directory):
    summary = {}
    for variant in read(directory / 'protocol.json')['variants']:
        path = directory / f'outputs_{variant}.json'
        if not path.exists():
            continue
        totals = defaultdict(Counter)
        failures = []
        for row in read(path):
            for group in ('all', row['source'], row['group']):
                counter = totals[group]
                scores = [o['score'] for o in row['outputs']]
                counter['questions'] += 1
                correct = sum(s['correct'] for s in scores)
                counter['all_wrong_groups' if correct == 0 else 'all_correct_groups'
                        if correct == len(scores) else 'mixed_groups'] += 1
                for output in row['outputs']:
                    score = output['score']
                    counter['outputs'] += 1
                    for key in ('parsed', 'correct', 'structure', 'cell'):
                        counter[key] += score[key]
                    counter['length_limited'] += output['finish_reason'] == 'length'
                    if output['finish_reason'] != 'length':
                        counter['non_length_outputs'] += 1
                        counter['non_length_parsed'] += score['parsed']
                        counter['non_length_correct'] += score['correct']
                    counter['tokens'] += output['token_count']
                    if score['error']:
                        counter['error:' + score['error']] += 1
            for output_index, output in enumerate(row['outputs']):
                if output['score']['error'] and len(failures) < 16:
                    failures.append(dict(id=row['id'], group=row['group'],
                        output_index=output_index, error=output['score']['error'],
                        finish_reason=output['finish_reason'], tail=output['text'][-1800:]))
        for counter in totals.values():
            for metric in ('parsed', 'correct', 'structure'):
                counter[metric + '_pct'] = 100 * counter[metric] / counter['outputs']
            counter['mean_tokens'] = counter['tokens'] / counter['outputs']
        summary[variant] = dict(totals)
        atomic_json(directory / f'failure_examples_{variant}.json', failures)
    atomic_json(directory / 'summary.json', summary)
    lines = ['# Ministral Solver answer-format probe', '',
             'Inference-only, matched questions/seeds/sampling. No production changes or answer repair.', '',
             '32 plastic questions (4 per initial skill) + 32 benchmark questions (8 per difficulty), '
             '5 answers per question. Balanced development subset, not full benchmark accuracy.', '',
             '| Format | Subset | Parsed | Schema valid | Exact correct | Mixed questions | Mean tokens | Length capped |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for variant, groups in summary.items():
        for key in ('all', 'plastic', 'benchmark', 'Small', 'Medium', 'Large', 'X-Large'):
            c = groups[key]
            lines.append(f'| {variant} | {key} | {c["parsed"]}/{c["outputs"]} ({c["parsed_pct"]:.2f}%) '
                         f'| {c["structure_pct"]:.2f}% | {c["correct"]}/{c["outputs"]} ({c["correct_pct"]:.2f}%) '
                         f'| {c["mixed_groups"]}/{c["questions"]} | {c["mean_tokens"]:.0f} '
                         f'| {c["length_limited"]}/{c["outputs"]} |')
    lines += ['', '## Non-length-limited answers', '',
              '| Format | Answers | Parsed | Exact correct |',
              '| --- | ---: | ---: | ---: |']
    for variant, groups in summary.items():
        c = groups['all']
        n = c['non_length_outputs']
        lines.append(f'| {variant} | {n} | {c["non_length_parsed"]}/{n} '
                     f'| {c["non_length_correct"]}/{n} |')
    lines += ['', '## Extraction failures', '']
    for variant, groups in summary.items():
        errors = {k.removeprefix('error:'): v for k, v in groups['all'].items() if k.startswith('error:')}
        lines.append(f'- {variant}: ' + json.dumps(errors))
    lines += ['', 'The extraction stage has no access to ground truth. It reads a single explicit final '
              'answer block, rejects duplicate houses/attributes and missing cells, and never changes '
              'answer values. Existing correctness/schema grading is applied after extraction. '
              'Parsed and schema-valid are reported separately: extracting a grid does not establish '
              'that all expected houses/columns/values are present.', '',
              'All raw outputs, rendered prompts, request seeds and per-answer scores are saved. '
              'No universal or statistically established improvement is claimed from this development subset.']
    # Generated report, not a source edit.
    (directory / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    return summary


def worker(directory):
    from scripts.runtime.probe_ministral_format import configure
    configure()
    os.environ['SKILL_SP_MINISTRAL_FORMAT_PROMPTS'] = '0'
    from logical_reasoning.engine_pool import EnginePool
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    cases, protocol = read(directory / 'cases.json'), read(directory / 'protocol.json')
    assert hashlib.sha256((directory / 'cases.json').read_bytes()).hexdigest() == protocol['cases_sha256']
    model = protocol['model']['snapshot']
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    atomic_json(directory / 'worker_status.json', dict(phase='loading', host=os.uname().nodename, utc=now()))
    with EnginePool(model, range(8), timeout=1800) as pool:
        for variant in protocol['variants']:
            atomic_json(directory / 'worker_status.json', dict(phase='generating', variant=variant, utc=now()))
            rows = read(directory / f'request_{variant}.json')
            prompts = [tokenizer.apply_chat_template(r['messages'], tokenize=False,
                        add_generation_prompt=True, add_special_tokens=True) for r in rows]
            assert all(len(tokenizer.encode(p, add_special_tokens=False)) <= 8192 for p in prompts)
            started = time.monotonic()
            outputs = pool.generate(prompts, SamplingParams(n=protocol['samples'], **protocol['sampling']),
                                    seeds=[r['seed'] for r in rows])
            for case, row, prompt, output in zip(cases, rows, prompts, outputs):
                row.update(source=case['source'], group=case['group'], rendered_prompt=prompt,
                           outputs=[dict(text=o.text, finish_reason=o.finish_reason,
                              token_count=len(o.token_ids), score=score_output(o.text, variant, case['truth']))
                                    for o in output.outputs])
            atomic_json(directory / f'outputs_{variant}.json', rows)
            summary = summarize(directory)
            print('VARIANT_COMPLETE', variant, 'seconds', time.monotonic() - started,
                  json.dumps(summary[variant]['all']), flush=True)
    atomic_json(directory / 'worker_status.json', dict(phase='succeeded', utc=now()))


def launch(directory, node=None):
    """Finite detached controller; always delete only its newly allocated resources."""
    import yaml
    from scripts.runtime.submit_kjob import replace
    control = ROOT / '.runtime' / directory.name
    control.mkdir(parents=True, exist_ok=False)
    prepare(directory)
    script = ('#!/usr/bin/env bash\n#SBATCH --job-name=ministral-answer-format\n'
              '#SBATCH --gpus-per-task=nvidia.com/gpu:8\n#SBATCH --nodes=1\n#SBATCH --ntasks=1\n'
              'set -euo pipefail\ncd ' + str(ROOT) + '\n'
              'export PYTHONPATH=' + str(ROOT) + '\nexport PATH=' + str(ROOT / '.pixi/envs/default/bin') + ':$PATH\n'
              'export CUDA_HOME=' + str(ROOT / '.pixi/envs/default') + '\n'
              'export TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=1\n'
              'exec ' + str(ROOT / '.pixi/envs/default/bin/python')
              + ' -u scripts/runtime/probe_ministral_answer_formats.py worker --directory ' + str(directory) + '\n')
    # Generated job artifact, not a repository source modification.
    (control / 'submit.sh').write_text(script)
    env = dict(os.environ, KUBECONFIG='/etc/kubeconfig', KUBE_USER_NAMESPACE='user-sxzhuang',
               KUEUE_USER_QUEUE='user-queue-sxzhuang')
    result = subprocess.run(['kjobctl', 'create', 'slurm', '--profile', 'slurm-profile',
        '--namespace', env['KUBE_USER_NAMESPACE'], '--localqueue', env['KUEUE_USER_QUEUE'],
        '--dry-run=client', '-o', 'yaml', '--', '--output', str(control / 'job-%j.out'),
        '--error', str(control / 'job-%j.err'), str(control / 'submit.sh')],
        env=env, check=True, text=True, capture_output=True)
    docs = list(yaml.safe_load_all(result.stdout))
    job = next(d for d in docs if d and d['kind'] == 'Job')
    name = job['metadata']['name']
    job['spec']['activeDeadlineSeconds'] = 5400
    job['spec']['backoffLimit'] = 0
    if node:
        job['spec']['template']['spec']['nodeSelector'] = {'kubernetes.io/hostname': node}
    job['spec']['template']['spec']['containers'][0].setdefault('env', []).append(
        dict(name='NVIDIA_DRIVER_CAPABILITIES', value='compute,utility,graphics'))
    docs = [replace(doc, name) for doc in docs]
    manifest = yaml.safe_dump_all(docs, sort_keys=False)
    (control / 'manifest.yaml').write_text(manifest)
    owned = [dict(kind=d['kind'], name=d['metadata']['name']) for d in docs if d]
    atomic_json(control / 'allocation.json', dict(job=name, owned=owned, utc=now(), directory=str(directory)))
    submitted = False
    try:
        # Even a partially successful apply must be cleaned up.
        submitted = True
        subprocess.run(['kubectl', 'apply', '-f', str(control / 'manifest.yaml')], env=env, check=True)
        started = time.monotonic()
        while time.monotonic() - started < 7200:
            status_path = directory / 'worker_status.json'
            status = read(status_path) if status_path.exists() else dict(phase='queued')
            live = subprocess.run(['kubectl', 'get', 'job', name, '-n', env['KUBE_USER_NAMESPACE'], '-o', 'json'],
                                  env=env, text=True, capture_output=True, timeout=30)
            if live.returncode:
                raise RuntimeError('Cannot query test job: ' + live.stderr[-500:])
            job_status = json.loads(live.stdout).get('status', {})
            atomic_json(control / 'controller.json', dict(pid=os.getpid(), phase=status['phase'],
                job=name, utc=now(), worker=status, job_status=job_status))
            if status['phase'] == 'succeeded' or job_status.get('succeeded'):
                if status['phase'] != 'succeeded':
                    raise RuntimeError('Job ended without a complete result')
                break
            if job_status.get('failed'):
                raise RuntimeError('Test job failed; inspect dedicated job stderr')
            time.sleep(10)
        else:
            raise TimeoutError('Dedicated probe deadline exceeded')
    finally:
        cleanup = []
        if submitted:
            # Names originate from this exact manifest, never labels/globs/all jobs.
            for obj in owned:
                deleted = subprocess.run(['kubectl', 'delete', obj['kind'], obj['name'], '-n',
                    env['KUBE_USER_NAMESPACE'], '--ignore-not-found=true', '--wait=true', '--timeout=45s'],
                    env=env, text=True, capture_output=True, timeout=55)
                cleanup.append(dict(**obj, returncode=deleted.returncode, output=deleted.stdout,
                                    error=deleted.stderr))
            atomic_json(control / 'cleanup.json', dict(utc=now(), resources=cleanup,
                         success=all(o['returncode'] == 0 for o in cleanup)))
    atomic_json(control / 'completed.json', dict(utc=now(), report=str(directory / 'REPORT.md')))
    print('PROBE_COMPLETE', directory / 'REPORT.md', flush=True)


def main():
    global VARIANTS
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('launch', 'worker', 'summarize', 'table-reextract'))
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--variants', nargs='+', choices=SUPPORTED)
    parser.add_argument('--node', help='Constrain the dedicated test job to an exact node')
    args = parser.parse_args()
    os.environ['SKILL_SP_MINISTRAL_FORMAT_PROMPTS'] = '0'
    if args.variants:
        VARIANTS = tuple(args.variants)
    if args.action == 'launch':
        launch(args.directory.resolve(), node=args.node)
    else:
        {'worker': worker, 'summarize': summarize, 'table-reextract': table_reextract}[args.action](args.directory.resolve())


if __name__ == '__main__':
    main()
