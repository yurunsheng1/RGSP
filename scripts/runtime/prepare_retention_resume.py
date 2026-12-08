"""Audit the exact saved S1 pool and raw proposals before allocating a GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from logical_reasoning.qer_retention import PARSER_VERSION, PROMPT_VERSION
from skill_library.qer_retention import dump


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(run):
    storage = run / 'Skill-SP'
    name = 'qwen3-4b-ins_skill_logical_solver_v1'
    state = json.loads((run / 'STATUS.json').read_text())
    assert state['phase'] == 'failed' and state['current_round'] == 1
    assert state['completed'] == ['base_eval', 'q1'] and 's1 exit' in state['error']
    assert not (storage / 'models' / name).exists(), 'Existing Solver state must not be retrained'
    q1 = json.loads((run / 'audit/q1_TRAINING_ACCEPTANCE.json').read_text())
    base = json.loads((run / 'audit/Base_EVAL_ACCEPTANCE.json').read_text())
    assert q1['steps'] == [1, 2, 3] and q1['finite_metrics']
    assert base['raw_scores_replayed'] and sha(Path(base['path'])) == base['sha256']
    assert sha(run / 'logs/q1.log') == q1['log_sha256']
    stem = storage / 'generated_question' / (name + '_retention.json')
    raw = Path(str(stem) + '.proposals_0.json.raw.json')
    report = Path(str(stem) + '.proposals_0.json.report.json')
    rows = json.loads(raw.read_text())
    provenance = json.loads(report.read_text())
    assert len(rows) == provenance['generated'] == 768
    assert provenance['qer_model'] == q1['model'] and provenance['round'] == 1
    assert provenance['prompt_version'] == PROMPT_VERSION
    assert not Path(str(stem) + '.recovered_proposals_0.json').exists(), 'Recovery already attempted'
    pool = storage / 'generated_question' / (name + '_filtered.json')
    assert len(json.loads(pool.read_text())) == 1920
    from datasets import load_from_disk
    dataset_root = storage / 'datasets' / name
    dataset = load_from_disk(str(dataset_root))
    assert len(dataset['train']) == 1920
    assert len(dataset.get('dev', [])) == 0
    paths = [pool, raw, report, run / 'audit/q1_TRAINING_ACCEPTANCE.json',
             run / 'audit/Base_EVAL_ACCEPTANCE.json', storage / 'logical_skill_library/skills.json']
    paths += sorted(p for p in dataset_root.rglob('*') if p.is_file())
    return {'qer': q1['model'], 'solver_parent': base['model'], 'pool_size': 1920,
            'completed_solver_updates': 0, 'parser_version': PARSER_VERSION,
            'initial_proposals_seed': 1020,
            'files': [{'path': str(p), 'sha256': sha(p)} for p in paths]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    receipt = inspect(args.run.resolve())
    path = args.run / 'audit/S1_POOL_RECOVERY_ACCEPTANCE.json'
    if args.verify:
        assert json.loads(path.read_text()) == receipt, 'Saved S1 artifacts changed'
    else:
        assert not path.exists(), 'Refusing to replace a recovery receipt'
        dump(path, receipt)
    print('Validated saved S1 pool (1920), Q1 and raw retention proposals (768).', flush=True)


if __name__ == '__main__':
    main()
