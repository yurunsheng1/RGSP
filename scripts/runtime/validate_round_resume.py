#!/usr/bin/env python3
"""Read-only validation of the completed first round before starting Q2."""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.runtime.notify_round import BFCL


def validate(run, model_abbr='ministral3-8b-bf16', questioner_steps=5, solver_steps=15):
    storage = run / 'Skill-SP'
    models = storage / 'models'
    questioner = models / f'{model_abbr}_questioner_v1' / f'global_step_{questioner_steps}' / 'actor/huggingface'
    solver = models / f'{model_abbr}_solver_v1' / f'global_step_{solver_steps}' / 'actor/huggingface'
    for model in [questioner, solver]:
        for filename in ['model.safetensors', 'config.json']:
            path = model / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f'Missing completed checkpoint file: {path}')
    record = json.loads((run / 'round_1_complete.json').read_text())
    if record.get('round') != 1 or record.get('model') != str(solver):
        raise ValueError('First-round completion record does not match the Solver checkpoint')
    marker = models / f'{model_abbr}_solver_v1' / 'accepted_model_path.txt'
    if not marker.is_file() or marker.read_text().strip() != str(solver):
        raise ValueError('The completed first-round Solver was not accepted')
    evaluation = storage / 'evaluation' / str(solver).replace('/', '_')
    for name in ['api_bank', *BFCL]:
        row = json.loads((evaluation / f'accuracy_{name}.json').read_text())
        if (row.get('model') != str(solver) or row.get('dataset') != name
                or row.get('metric') != 'avg@8' or row.get('num_samples') != 8
                or int(row.get('total', 0)) <= 0):
            raise ValueError(f'First-round evaluation is incomplete: {name}')
    skills = json.loads((storage / 'skill_library/skills.json').read_text())
    if not isinstance(skills, list) or not skills:
        raise ValueError('Completed-round skill library is missing or empty')
    print(f'Validated completed round 1; resuming Questioner v2 with {len(skills)} existing skills.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--model-abbr', default='ministral3-8b-bf16')
    parser.add_argument('--questioner-steps', type=int, default=5)
    parser.add_argument('--solver-steps', type=int, default=15)
    args = parser.parse_args()
    validate(args.run_dir, args.model_abbr, args.questioner_steps, args.solver_steps)
