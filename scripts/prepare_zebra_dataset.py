import argparse
import os
import random
import shutil
import sys


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from datasets import Dataset, DatasetDict

from logical_reasoning.benchmark import load_zebra_records


def main():
    parser = argparse.ArgumentParser(description="Prepare normalized ZebraLogic records for verl.")
    parser.add_argument("--dataset_path", default=os.getenv("LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH"))
    parser.add_argument("--private_dataset_path", default=os.getenv("LOGICAL_SKILL_SP_ZEBRA_PRIVATE_DATASET_PATH"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max_records", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--allow_masked_solutions",
        action="store_true",
        help="Allow public placeholder solutions when records are used only as questioner prompt seeds.",
    )
    args = parser.parse_args()

    records = load_zebra_records(
        args.dataset_path,
        private_dataset_path=args.private_dataset_path,
        split=args.split,
        require_answers=not args.allow_masked_solutions,
    )
    if not records:
        raise RuntimeError("No ZebraLogic records were loaded.")
    if args.max_records < 0:
        raise ValueError(f"--max_records must be non-negative, got {args.max_records}")
    if args.max_records and len(records) > args.max_records:
        random.Random(args.seed).shuffle(records)
        records = records[: args.max_records]
    if os.path.exists(args.output):
        shutil.rmtree(args.output)
    DatasetDict({"train": Dataset.from_list(records)}).save_to_disk(args.output)
    print(f"Saved {len(records)} normalized ZebraLogic records to {args.output}")


if __name__ == "__main__":
    main()
