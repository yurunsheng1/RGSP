"""Finite prompt-only retention comparison, with exact allocation cleanup.

No training, bank-fill retries, parser repair, or production prompt routing.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.zebra_checkpoint import atomic_json


def read(path):
    return json.loads(Path(path).read_text())


def output_value(output):
    return dict(text=output.text, finish_reason=output.finish_reason, tokens=len(output.token_ids))


def report(directory, summary, mode='free'):
    lines = [f'# Ministral {mode} retention prompt probe', '',
        'Untouched base model; inference only; unchanged strict parsers and CSP verifier. '
        'This small diagnostic is not a 256-anchor bank-fill acceptance test.', '',
        '| Proposal prompt | Generated | JSON parsed | CSP valid | Unique admitted | '
        'Original Solver parsed / correct | Enhanced Solver parsed / correct |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for variant, data in summary.items():
        counts = data['proposals']
        probes = data['parent_probes']
        baseline, enhanced = probes['baseline'], probes['v3']
        lines.append(f"| {variant} | {counts.get('total', 0)} | {counts.get('json_parsed', 0)} | "
            f"{counts.get('csp_valid', 0)} | {counts.get('admitted_unique', 0)} | "
            f"{baseline['parsed']} / {baseline['known']} | {enhanced['parsed']} / {enhanced['known']} |")
    for variant, data in summary.items():
        counts = data['proposals']
        lines.extend(['', f'## {variant}', '', f"Admitted grids: {json.dumps(data['grids'])}", '',
                      f"Proposal generation and validation seconds: {data['proposal_seconds']:.2f}", '',
                      'First-rejection categories (mutually exclusive):', ''])
        grouped = Counter()
        for reason, count in counts.items():
            if reason.startswith('rejected:'):
                grouped[reason.split(':')[1]] += count
        lines.extend(f'- {k}: {v}' for k, v in grouped.most_common())
        if mode == 'fixed_family':
            lines.extend(['', '| Family | Generated | Admitted | Original Solver parsed / correct | '
                          'Enhanced Solver parsed / correct |', '|---|---:|---:|---:|---:|'])
            for family, results in data['families'].items():
                a, b = results['baseline'], results['v3']
                lines.append(f"| {family} | {results['total']} | {results['admitted']} | "
                             f"{a['parsed']} / {a['known']} | {b['parsed']} / {b['known']} |")
    lines.extend(['', 'All generated proposal messages and raw outputs are saved. '
        'The enhanced prompt preserves the selected retention method and admission rules. '
        'Decoding settings are identical in both prompt arms. Free mode uses JSON-schema '
        'decoding; fixed_family uses its original unconstrained decoding. '
        'The original and enhanced Solver prompts are applied to the same union of '
        'admitted proposals. No newline repair or solution repair is used.', ''])
    (directory / 'REPORT.md').write_text('\n'.join(lines) + '\n')


def save_small_fixed_banks(directory):
    """CPU-only check of the unchanged selector against saved real-model evidence."""
    from logical_reasoning import qer_retention as policy
    protocol = read(directory / 'protocol.json')
    if protocol['retention_mode'] != 'fixed_family':
        raise ValueError('Small family-bank check requires fixed_family evidence')
    previous_mode = os.environ.get('LOGICAL_SKILL_SP_RETENTION_GENERATION')
    os.environ['LOGICAL_SKILL_SP_RETENTION_GENERATION'] = 'fixed_family'
    try:
        probes = {r['record_key']: r for r in read(directory / 'probe_v3.json')}
        checks = {}
        for variant in ('baseline', 'enhanced'):
            admitted = [r for r in read(directory / f'proposals_{variant}.json') if 'record' in r]
            evidence = [dict(record=r['record'], known=probes[r['record_key']]['known'],
                             solver_model=protocol['model']) for r in admitted]
            bank = policy.select_bank(evidence, 12, 1, [])
            for r in bank:
                verified = policy.validate_proposal(r['qer_proposal'], r['capability'])
                assert all(r[k] == verified[k] for k in ('system', 'user', 'answer', 'solution', 'constraints'))
                assert r['retention_current_correct']
            atomic_json(directory / f'small_bank_{variant}.json', bank)
            checks[variant] = dict(capacity=len(bank), family_counts=dict(Counter(r['capability'] for r in bank)),
                all_parent_correct=True, all_revalidated=True,
                exact_requested_domain_and_parent_correct=sum(r.get('requested_domain_followed', False)
                    and probes[r['record_key']]['known'] for r in admitted))
        atomic_json(directory / 'small_bank_checks.json', checks)
        print('SMALL_FIXED_BANK_CHECKS', json.dumps(checks), flush=True)
    finally:
        if previous_mode is None:
            os.environ.pop('LOGICAL_SKILL_SP_RETENTION_GENERATION', None)
        else:
            os.environ['LOGICAL_SKILL_SP_RETENTION_GENERATION'] = previous_mode


def worker(args):
    from scripts.runtime.probe_ministral_format import configure
    configure()
    os.environ['LOGICAL_SKILL_SP_RETENTION_GENERATION'] = args.mode
    from logical_reasoning.engine_pool import EnginePool
    from logical_reasoning import qer_retention_free as free
    from logical_reasoning import qer_retention as policy
    from logical_reasoning.qer_retention import benchmark_keys, prompt_keys
    from logical_reasoning.ministral_retention_prompts import proposal_messages
    from logical_reasoning.ministral_format_prompts import solver_messages
    from logical_reasoning.parsing import parse_zebra_response
    from skill_library.retention import _record_key
    from utils.retention_generation import parse_json, json_sampling_kwargs
    from utils.vllm_utils import chat_template_kwargs
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'protocol.json').exists():
        raise FileExistsError('Choose a fresh output directory')
    model = read(ROOT / '.runtime/ministral_model.json')['snapshot']
    families = policy.retention_families()
    atomic_json(directory / 'protocol.json', dict(model=model, retention_mode=args.mode,
        families=list(families), proposals_per_variant=args.count,
        paired_seeds=True, proposal_temperature=1, proposal_top_p=.95, proposal_max_tokens=4096,
        solver_temperature=0, solver_max_tokens=16384, solver_samples_per_question=1,
        proposal_schema=free.PROPOSAL_SCHEMA if args.mode == 'free' else None,
        parser_repair=False, training=False,
        full_bank_readiness_test=False, variants=['baseline', 'enhanced'],
        solver_variants=['baseline', 'v3'], plastic_exclusion=str(args.plastic),
        benchmark_content_shown_to_proposer=False))
    forbidden = benchmark_keys(str(ROOT / 'benchmarks/ZebraLogicBench-private/grid_mode'))
    if args.plastic:
        forbidden.update(k for r in read(args.plastic) for k in prompt_keys(r))
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=False)

    def render(messages):
        return tokenizer.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=True, **chat_template_kwargs())

    proposals, unique, summary = {}, {}, {}
    with EnginePool(model, range(8), seed=2410, timeout=1800) as engine:
        shape_kwargs = json_sampling_kwargs(free.PROPOSAL_SCHEMA) if args.mode == 'free' else {}
        params = SamplingParams(temperature=1, top_p=.95, max_tokens=4096, **shape_kwargs)
        for variant in ('baseline', 'enhanced'):
            messages = [proposal_messages(policy.proposal_messages(families[i % len(families)], i),
                        variant, mode=args.mode, family=families[i % len(families)], index=i)
                        for i in range(args.count)]
            atomic_json(directory / f'prompts_{variant}.json', messages)
            rows, counts, grids, seen = [], Counter(), Counter(), set()
            started = time.monotonic()
            for start in range(0, args.count, 64):
                end = min(start + 64, args.count)
                outputs = engine.generate([render(m) for m in messages[start:end]], params,
                    seeds=[241000 + i for i in range(start, end)])
                for i, result in enumerate(outputs, start):
                    family = families[i % len(families)]
                    row = dict(index=i, family=family, seed=241000 + i, **output_value(result.outputs[0]))
                    counts['total'] += 1
                    counts['length_limited'] += row['finish_reason'] == 'length'
                    try:
                        proposal = (parse_json(row['text']) if args.mode == 'free'
                                    else policy.parse_proposal_json(row['text']))
                        counts['json_parsed'] += 1
                        record = policy.validate_proposal(proposal, family)
                        counts['csp_valid'] += 1
                        key = _record_key(record)
                        if key in seen:
                            raise ValueError('duplicate_proposal')
                        if prompt_keys(record) & forbidden:
                            raise ValueError('benchmark_or_plastic_overlap')
                        seen.add(key)
                        unique.setdefault(key, record)
                        row.update(record_key=key, record=record)
                        counts['admitted_unique'] += 1
                        grids[f"{len(record['solution'])}x{len(next(iter(record['solution'].values())))}"] += 1
                    except (ValueError, KeyError, TypeError) as exc:
                        row['rejection'] = str(exc)
                        counts['rejected:' + str(exc)] += 1
                    # Prompt adherence is diagnostic only; never tighten production admission.
                    if 'record' in row and args.mode == 'fixed_family':
                        s = row['record']['solution']
                        row['requested_domain_followed'] = (len(s) == 2 and
                            all(len(cells) == 2 and 'Name' in cells for cells in s.values()) and
                            {cells.get('Name') for cells in s.values()} == {f'R{i}A', f'R{i}B'})
                        if family == 'representation_fidelity':
                            expected = {policy.LITERALS[i % len(policy.LITERALS)],
                                        policy.LITERALS[(i + 1) % len(policy.LITERALS)]}
                            row['requested_domain_followed'] &= all('Token' in c for c in s.values()) and (
                                {c.get('Token') for c in s.values()} == expected)
                        counts['requested_domain_followed'] += row['requested_domain_followed']
                    rows.append(row)
                atomic_json(directory / f'proposals_{variant}.json', rows)
                print('PROPOSAL_PROGRESS', variant, len(rows), dict(counts), flush=True)
            proposals[variant] = rows
            summary[variant] = dict(proposals=dict(counts), grids=dict(grids),
                                    proposal_seconds=time.monotonic() - started)
            summary[variant]['families'] = {f: dict(total=sum(r['family'] == f for r in rows),
                admitted=sum(r['family'] == f and 'record' in r for r in rows)) for f in families}
            atomic_json(directory / 'summary.json', summary)

        # Probe the exact same union under both answer prompts to isolate effects.
        records = list(unique.items())
        evidence = {}
        for solver_variant in ('baseline', 'v3'):
            rows = []
            params = SamplingParams(temperature=0, max_tokens=16384,
                                    stop_token_ids=[tokenizer.eos_token_id])
            for start in range(0, len(records), 32):
                batch = records[start:start + 32]
                messages = [solver_messages([dict(role='system', content=r['system']),
                    dict(role='user', content=r['user'])], solver_variant) for _, r in batch]
                outputs = engine.generate([render(m) for m in messages], params,
                    seeds=[342000 + start + i for i in range(len(batch))])
                for (key, record), msg, result in zip(batch, messages, outputs):
                    row = dict(record_key=key, family=record['capability'], messages=msg,
                               **output_value(result.outputs[0]))
                    parsed = parse_zebra_response(row['text'])
                    row.update(parsed=parsed is not None,
                        known=parsed is not None and parsed['solution'] == record['solution'])
                    rows.append(row)
                atomic_json(directory / f'probe_{solver_variant}.json', rows)
                print('PROBE_PROGRESS', solver_variant, len(rows),
                      'parsed', sum(r['parsed'] for r in rows), 'known', sum(r['known'] for r in rows), flush=True)
            evidence[solver_variant] = {r['record_key']: r for r in rows}
            atomic_json(directory / f'probe_{solver_variant}.json', rows)
        for variant, rows in proposals.items():
            admitted = [r for r in rows if 'record_key' in r]
            summary[variant]['parent_probes'] = {}
            for solver_variant, results in evidence.items():
                outputs = [results[r['record_key']] for r in admitted]
                summary[variant]['parent_probes'][solver_variant] = dict(total=len(outputs),
                    parsed=sum(r['parsed'] for r in outputs), known=sum(r['known'] for r in outputs),
                    length_limited=sum(r['finish_reason'] == 'length' for r in outputs))
                for family in families:
                    selected = [r for r in outputs if r['family'] == family]
                    summary[variant]['families'][family][solver_variant] = dict(total=len(selected),
                        parsed=sum(r['parsed'] for r in selected), known=sum(r['known'] for r in selected))
        atomic_json(directory / 'summary.json', summary)
        report(directory, summary, args.mode)
        atomic_json(directory / 'completed.json', dict(completed=True, union_admitted=len(unique),
                                                      summary=summary))
        print('RETENTION_PROBE_COMPLETED', json.dumps(summary), flush=True)


def run(args):
    from scripts.runtime.smoke_retention_methods import allocate, release
    control = args.control.resolve()
    control.mkdir(parents=True, exist_ok=True)
    allocate(control)
    state = read(control / 'allocation.json')
    try:
        cmd = ['kubectl', 'exec', '-n', state['namespace'], state['pod'], '--',
            str(ROOT / '.pixi/envs/default/bin/python'), '-u', str(Path(__file__).resolve()),
            'worker', '--output', str(args.output.resolve()), '--count', str(args.count),
            '--mode', args.mode]
        if args.plastic:
            cmd += ['--plastic', str(args.plastic.resolve())]
        with (control / 'worker.log').open('w') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=4200,
                           env=dict(os.environ, KUBECONFIG='/etc/kubeconfig'))
    finally:
        release(control)
        atomic_json(args.output.resolve() / 'cleanup.json', read(control / 'allocation.json'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['run', 'worker'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--control', type=Path)
    p.add_argument('--count', type=int, default=128)
    p.add_argument('--mode', choices=['free', 'fixed_family'], default='free')
    p.add_argument('--plastic', type=Path)
    args = p.parse_args()
    if args.count < 1 or (args.action == 'run' and args.control is None):
        p.error('Positive count and (for run) --control required')
    try:
        (run if args.action == 'run' else worker)(args)
    except BaseException:
        args.output.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output / 'failed.json', dict(traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
