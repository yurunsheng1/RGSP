#!/usr/bin/env python3
"""Reuse complete avg@8 artifacts for the exact same pinned base snapshot."""
import argparse
import json
import os
import shutil
from pathlib import Path

from notify_round import BFCL

parser = argparse.ArgumentParser()
parser.add_argument('--model', required=True)
args = parser.parse_args()
key = args.model.replace('/', '_')
source_run = Path(os.environ['SKILL_SP_REUSE_BASE_EVAL_FROM'])
source = source_run / 'Skill-SP' / 'evaluation' / key
target = Path(os.environ['STORAGE_PATH']) / 'evaluation' / key
config = json.loads((source_run / 'resolved_config.json').read_text())
for setting in ('SKILL_SP_BENCHMARK_MAX_TOKENS', 'API_BANK_DATA_DIR'):
    # API_BANK_DATA_DIR is not captured in older config manifests.
    if setting in config and config[setting] != os.environ.get(setting):
        raise RuntimeError(f'Baseline configuration mismatch: {setting}')
files = []
for dataset in ['api_bank', *BFCL]:
    score = source / f'accuracy_{dataset}.json'
    results = source / f'results_{dataset}.json'
    record = json.loads(score.read_text())
    if (record['model'] != args.model or record['dataset'] != dataset
            or record['metric'] != 'avg@8' or record['num_samples'] != 8
            or record['total'] <= 0):
        raise RuntimeError(f'Invalid baseline summary: {score}')
    predictions = json.loads(results.read_text())
    if not predictions or predictions[-1].get('metric') != 'avg@8':
        raise RuntimeError(f'Invalid baseline predictions: {results}')
    files.extend([score, results])
if target.exists():
    raise RuntimeError(f'Refusing to overwrite baseline artifacts: {target}')
target.mkdir(parents=True)
for path in files:
    shutil.copy2(path, target / path.name)
(Path(os.environ['SKILL_SP_OUTPUT_DIR']) / 'baseline_reuse.json').write_text(
    json.dumps({'source': str(source), 'model': args.model, 'metric': 'avg@8',
                'files': [p.name for p in files]}, indent=2) + '\n')
print(f'Reused seven complete base benchmarks from {source}', flush=True)
