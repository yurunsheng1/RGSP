#!/usr/bin/env python3
"""Check experiment budgets and held-out separation, without filtering scores."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from skill_library.lookahead import record_key

parser = argparse.ArgumentParser()
parser.add_argument('--pool', required=True)
parser.add_argument('--manifest', required=True)
parser.add_argument('--retention', required=True)
args = parser.parse_args()
records = json.loads(Path(args.pool).read_text())
counts = Counter(str(x.get('data_source')) for x in records)
if len(records) != 4000 or counts != Counter({'skill': 2000, 'explore': 2000}):
    raise RuntimeError(f'Curriculum budget mismatch: total={len(records)}, sources={dict(counts)}')
manifest = json.loads(Path(args.manifest).read_text())
if not manifest:
    raise RuntimeError('Lookahead probes are missing')
probe_keys = {x['probe_key'] for x in manifest}
train_keys = {record_key(x) for x in records}
retention = json.loads(Path(args.retention).read_text())
if probe_keys & train_keys or probe_keys & {record_key(x) for x in retention}:
    raise RuntimeError('Held-out probes overlap training or retention')
if len(retention) != 256:
    raise RuntimeError(f'Retention budget mismatch: {len(retention)}')
print('MINISTRAL_POOL_AUDIT=pass skill=2000 explore=2000 retention=256 heldout_disjoint=true', flush=True)
