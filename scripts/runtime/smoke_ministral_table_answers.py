"""Read-only answer-path smoke against one already-running reward service.

No model load, training updates, bank changes, or configuration-statistics writes.
Use the current training allocation and its production endpoint; preserve all
requests, raw responses, literal-value checks, and teacher-target validation.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--service', default='http://127.0.0.1:6400')
    args = parser.parse_args()
    from evaluation.zebra_checkpoint import atomic_json
    from utils.ministral_runtime import format_prompt_environment
    os.environ.update(format_prompt_environment(args.model))
    os.environ['LOGICAL_SKILL_SP_RETENTION_GENERATION'] = 'fixed_family'
    from logical_reasoning import ministral_solver_format as fmt
    from logical_reasoning import qer_retention as retention
    from logical_reasoning.ministral_retention_prompts import fixed_family_example
    from logical_reasoning.grading import score_zebra_response
    from verl.trainer.solver_cagrad import build_teacher_forced_retention_batch, format_retention_target
    from transformers import AutoTokenizer
    import numpy as np
    import torch

    if not fmt.enabled():
        raise ValueError('This smoke is only for the native Ministral table profile')
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        records = [retention.validate_proposal(fixed_family_example(family, i + 900000), family)
                   for family in retention.FAMILIES for i in range(2)]
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        for record in records:
            target = format_retention_target(record['answer'], target_format='logical')
            assert score_zebra_response(target, record['answer'])['full_puzzle'] == 1
            chat = [{'role': 'system', 'content': record['system']},
                    {'role': 'user', 'content': record['user']}]
            encoded = tokenizer.apply_chat_template(chat, add_generation_prompt=True,
                                                     return_tensors='pt', return_dict=True)
            ids = encoded['input_ids']
            batch = build_teacher_forced_retention_batch(tokenizer, {
                'input_ids': ids, 'attention_mask': torch.ones_like(ids),
                'position_ids': torch.arange(ids.shape[-1]).unsqueeze(0),
                'ground_truth': np.array([record['answer']], dtype=object),
            }, max_response_length=16384, rollout_n=1, target_format='logical')
            expected = tokenizer.encode(target, add_special_tokens=False)
            actual = batch.batch['responses'][0, :len(expected)].tolist()
            assert actual == expected
            record['smoke_teacher_target'] = target
        atomic_json(args.output / 'cases.json', records)
        inputs = []
        for record in records:
            sample = json.loads(record['answer'])
            sample.update(task_family='zebra_grid', prompt=record['user'])
            inputs.append(sample)
        path = args.output / 'request.json'
        atomic_json(path, inputs)
        deadline = time.monotonic() + 900
        while True:
            try:
                with urlopen(args.service + '/health', timeout=5) as response:
                    if response.status == 200:
                        break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Reward service did not become healthy')
                time.sleep(5)
        with urlopen(args.service + '/hello?' + urlencode({'name': str(path.resolve())}), timeout=900) as response:
            print(response.read().decode(), flush=True)
        results = json.loads(path.with_name('request_results.json').read_text())
        assert len(results) == len(records)
        summaries = []
        for record, result in zip(records, results):
            scores = [score_zebra_response(text, record['answer']) for text in result['results']]
            assert len(scores) == 10
            parsed = sum(s['format'] == 1 for s in scores)
            correct = sum(s['full_puzzle'] == 1 for s in scores)
            summaries.append({'family': record['capability'], 'n': len(scores),
                              'parsed': parsed, 'correct': correct})
            assert parsed > 0, 'No parseable answer for ' + record['capability']
        for family in retention.FAMILIES:
            assert sum(row['correct'] for row in summaries if row['family'] == family) > 0
        receipt = dict(passed=True, cases=summaries, production_reward_endpoint=args.service,
                       profile=format_prompt_environment(args.model),
                       teacher_forced_targets_verified=True, training_or_stats_modified=False)
        atomic_json(args.output / 'acceptance.json', receipt)
        print(json.dumps(receipt), flush=True)
    except BaseException as exc:
        atomic_json(args.output / 'failure.json', {'passed': False, 'error': repr(exc)})
        raise


if __name__ == '__main__':
    main()
