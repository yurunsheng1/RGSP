#!/usr/bin/env python3
"""Convert the authorized cached parquet to the launcher's local JSONL format."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from datasets import Dataset
    from logical_reasoning.benchmark import load_zebra_samples
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "test.jsonl"
    if destination.exists():
        raise SystemExit(f"Refusing to overwrite {destination}")
    dataset = Dataset.from_parquet(str(args.parquet))
    dataset.to_json(str(destination), force_ascii=False)
    samples = load_zebra_samples(str(args.output), require_answers=True)
    assert len(samples) == 1000
    assert len({sample["puzzle_id"] for sample in samples}) == 1000
    # Provenance is outside the loader directory, which loads all *.json* files.
    receipt = args.output.parent / "authorized_source.json"
    receipt.write_text(json.dumps({
        "source": str(args.parquet.resolve()),
        "parquet_sha256": hashlib.sha256(args.parquet.read_bytes()).hexdigest(),
        "jsonl_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "count": len(samples), "real_answers_required": True,
    }, indent=2) + "\n")
    print(f"Validated {len(samples)} authorized puzzles: {destination}")

if __name__ == "__main__":
    main()
