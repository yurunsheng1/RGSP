"""CPU replay of existing generations; never generate or train on held-out answers."""
import argparse
import collections
import hashlib
import json
import pathlib
import random
import re
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=pathlib.Path, required=True)
    parser.add_argument('--output', type=pathlib.Path, required=True)
    args = parser.parse_args()
    snapshot = args.run / 'source_snapshot'
    source = snapshot if (snapshot / 'tool_call/grading.py').is_file() else pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(source))
    from tool_call.grading import (
        _balanced_jsonish_objects, _loads_object, _plain_json_payload_tool_calls,
        has_matching_tool_call, normalize_tool_call, parse_tool_calls,
    )

    def final_calls(text):
        # Preserve repeated occurrences; the legacy plain-JSON parser deduplicates.
        text = text.rsplit('</think>', 1)[-1]
        text = re.sub(r'<think>.*$', '', text, flags=re.S)
        calls = []
        for obj in _balanced_jsonish_objects(text):
            try:
                payload = _loads_object(obj)
            except (ValueError, SyntaxError, TypeError):
                continue
            calls.extend(_plain_json_payload_tool_calls(payload))
        return calls

    def schema_reference(row):
        system = row['system'].split('**Steps for Each Turn**')[0]
        headings = list(re.finditer(r'(?m)^\s*\d+\.\s*(?:Name:\s*)?([A-Za-z_]\w*)(?:\s*:|[ \t]*$)', system))
        schema = None
        for i, heading in enumerate(headings):
            if heading.group(1) != row['answer']['name']:
                continue
            end = headings[i + 1].start() if i + 1 < len(headings) else len(system)
            block = system[heading.end():end]
            if 'Parameters:' not in block:
                continue
            obj = next(iter(_balanced_jsonish_objects(block.split('Parameters:', 1)[1])), None)
            if obj:
                schema = _loads_object(obj)
        if schema is None:
            return row['answer'], {}, [], ['__target_tool_schema_unavailable']
        ref = json.loads(json.dumps(row['answer']))
        changed = []
        invalid = []
        for key, value in ref['parameters'].items():
            spec = schema.get(key, {})
            kind = spec.get('type') if isinstance(spec, dict) else None
            converted = value
            try:
                if isinstance(value, str):
                    if kind in ('int', 'integer'):
                        converted = int(value)
                    elif kind in ('float', 'number'):
                        converted = float(value)
                    elif kind in ('list', 'array', 'dict', 'object', 'bool', 'boolean'):
                        converted = _loads_object(value)
            except (ValueError, SyntaxError, TypeError):
                invalid.append(key)
            if type(converted) is not type(value):
                changed.append(key)
            ref['parameters'][key] = converted
        return ref, schema, changed, invalid

    def schema_match(call, ref, schema):
        if not has_matching_tool_call([call], ref):
            return False
        for key, value in call['parameters'].items():
            spec = schema.get(key, {})
            kind = spec.get('type') if isinstance(spec, dict) else None
            if kind in ('str', 'string') and not isinstance(value, str):
                return False
            if kind in ('int', 'integer') and type(value) is not int:
                return False
            if kind in ('float', 'number') and (type(value) not in (int, float)):
                return False
            if kind in ('list', 'array') and not isinstance(value, list):
                return False
            if kind in ('dict', 'object') and not isinstance(value, dict):
                return False
            if kind in ('bool', 'boolean') and type(value) is not bool:
                return False
        return True

    inputs = []
    manifests = []
    target_names = set()
    for i in range(1, 6):
        for kind in ('plastic', 'retention'):
            path = args.run / f'audit/round{i}/{kind}.json'
            raw = path.read_bytes()
            manifests.append({'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()})
            rows = json.loads(raw)
            inputs.extend((row['system'], row['user']) for row in rows)
            target_names.update(normalize_tool_call(row['answer'])['name'] for row in rows)
    exact_inputs = set(inputs)
    # Conservative literal exposure includes input schemas, dialogue and initial skill rules.
    exposure = '\n'.join(s + '\n' + u for s, u in inputs)
    exposure += '\n' + (args.run / 'audit/INITIAL_SKILLS.json').read_text()
    exposure_cache = {}
    records = {}
    curves = {}
    modes = ('official', 'compatible_any', 'legacy_compatible_single', 'final_occurrence_single', 'schema_consistent_single')
    schema_issues = []
    for model, pattern in [('Base', '*2507')] + [(f'S{i}', f'*solver_v{i}*') for i in range(1, 6)]:
        path, = (args.run / 'temperature1/evaluation').glob(pattern + '/results_api_bank.json')
        raw = path.read_bytes()
        manifests.append({'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()})
        rows = json.loads(raw)[:-1]
        summary = collections.defaultdict(lambda: collections.Counter())
        model_records = []
        for row in rows:
            answer = row['answer']
            typed_ref, schema, changed_keys, invalid_keys = schema_reference(row)
            if model == 'Base' and (changed_keys or invalid_keys):
                schema_issues.append({'level': row['level'], 'id': row['id'], 'changed_keys': changed_keys,
                                      'invalid_keys': invalid_keys, 'original': answer, 'schema_consistent': typed_ref})
            name = answer['name']
            novelty = 'target_supervised' if name in target_names else 'target_not_supervised'
            if name not in exposure_cache:
                exposure_cache[name] = bool(re.search(r'(?<![A-Za-z0-9_])' + re.escape(name) + r'(?![A-Za-z0-9_])', exposure))
            literal_exposure = exposure_cache[name]
            scores = {mode: [] for mode in modes}
            errors = collections.Counter()
            for text, saved_score, saved_calls in zip(row['responses'], row['sample_scores'], row['tool_calls']):
                strict = parse_tool_calls(text, accept_plain_json=False)
                assert strict == saved_calls
                assert int(has_matching_tool_call(strict, answer)) == saved_score
                compatible = parse_tool_calls(text, accept_plain_json=True)
                final = final_calls(text)
                scores['official'].append(saved_score)
                scores['compatible_any'].append(int(has_matching_tool_call(compatible, answer)))
                scores['legacy_compatible_single'].append(int(len(compatible) == 1 and has_matching_tool_call(compatible, answer)))
                ok = len(final) == 1 and has_matching_tool_call(final, answer)
                scores['final_occurrence_single'].append(int(ok))
                scores['schema_consistent_single'].append(None if invalid_keys else int(len(final) == 1 and schema_match(final[0], typed_ref, schema)))
                if not final:
                    errors['no_final_call'] += 1
                elif len(final) > 1:
                    errors['multiple_final_calls'] += 1
                elif final[0]['name'] != name:
                    errors['wrong_tool'] += 1
                elif not ok:
                    errors['wrong_parameters'] += 1
                else:
                    errors['correct'] += 1
            assert all(len(v) == 8 for v in scores.values())
            groups = ['all', row['level'], novelty, row['level'] + '/' + novelty]
            if not literal_exposure:
                groups += ['target_name_absent_from_all_inputs_and_initial_rules', row['level'] + '/target_name_absent_from_all_inputs_and_initial_rules']
            for group in groups:
                summary[group]['questions'] += 1
                summary[group]['outputs'] += 8
                summary[group]['schema_outputs'] += 0 if invalid_keys else 8
                for mode in modes:
                    summary[group][mode] += sum(x for x in scores[mode] if x is not None)
                for error, count in errors.items():
                    summary[group]['error/' + error] += count
            model_records.append({'level': row['level'], 'id': row['id'], 'tool': name,
                                  'groups': groups, 'scores': scores,
                                  'exact_prompt_overlap': (row['system'], row['user']) in exact_inputs})
        records[model] = model_records
        curves[model] = {g: dict(c, accuracy_pct={m: c[m] / (c['schema_outputs'] if m == 'schema_consistent_single' else c['outputs']) * 100 for m in modes}) for g, c in summary.items()}

    comparisons = {}
    schema_comparisons = {}
    paired_examples = []
    base, last = records['Base'], records['S5']
    assert [(x['level'], x['id']) for x in base] == [(x['level'], x['id']) for x in last]
    for mode, destination in [('final_occurrence_single', comparisons), ('schema_consistent_single', schema_comparisons)]:
        for group in curves['Base']:
            pairs = [(b, s) for b, s in zip(base, last) if group in b['groups'] and None not in b['scores'][mode]]
            data = [(sum(s['scores'][mode]) - sum(b['scores'][mode])) / 8 for b, s in pairs]
            rng = random.Random(20261013)
            n = len(data)
            boots = sorted(100 * sum(rng.choices(data, k=n)) / n for _ in range(5000))
            destination[group] = {'questions': n, 'delta_pp': 100 * sum(data) / n,
                                  'paired_question_bootstrap95_pp': [boots[124], boots[4874]],
                                  'improved_questions': sum(x > 0 for x in data),
                                  'regressed_questions': sum(x < 0 for x in data),
                                  'unchanged_questions': sum(x == 0 for x in data)}
    for b, s in zip(base, last):
        bc, sc = sum(b['scores']['final_occurrence_single']), sum(s['scores']['final_occurrence_single'])
        paired_examples.append({'level': b['level'], 'id': b['id'], 'tool': b['tool'],
                                'base_correct8': bc, 's5_correct8': sc, 'delta_correct8': sc - bc})
    paired_examples.sort(key=lambda x: x['delta_correct8'], reverse=True)
    output = {'settings': {'temperature': 1, 'n': 8, 'seed': 0, 'max_tokens': 8192},
              'curves': curves, 'base_s5_final_single_comparison': comparisons,
              'base_s5_schema_consistent_comparison': schema_comparisons,
              'schema_reference_diagnostics': schema_issues,
              'question_deltas': paired_examples, 'input_manifest': manifests,
              'exact_prompt_overlaps': sum(x['exact_prompt_overlap'] for x in base),
              'limitations': [
                  'Single training and evaluation seed; bootstrap resamples whole questions, keeping eight outputs together.',
                  'Target tool not supervised means absent as a canonical training answer, not absence from schemas, skill rules or pretraining.',
                  'Literal API-name novelty is not semantic-rule novelty.',
                  'Final-occurrence parsing ignores think blocks and counts repeated JSON calls; it is a diagnostic, not an official benchmark score.',
                  'No randomized no-retention control; cannot attribute effects to retention supervision.',
                  'Processed API Bank measures one next call, not execution of a complete multi-step trajectory.',
              ]}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'TRANSFER_AUDIT.json').write_text(json.dumps(output, indent=2) + '\n')
    for model in curves:
        print(model, {g: {m: round(v, 2) for m, v in curves[model][g]['accuracy_pct'].items()} for g in ('all', 'Level2', 'Level3')})
    print('comparisons', json.dumps(comparisons, indent=2))


if __name__ == '__main__':
    main()
