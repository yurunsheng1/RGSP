import argparse
import json
from pathlib import Path
from typing import Dict, Optional

from .api_bank import LEVELS, api_bank_data_dir, level_file, load_api_bank_records
from .grading import normalize_tool_call, tool_calls_equal


EXPECTED_LEVEL_COUNTS = {"1": 399, "2": 67, "3": 131}


def _validate_answer(answer: object, context: str) -> None:
    normalized = normalize_tool_call(answer)
    if normalized is None:
        raise ValueError(f"{context}: answer is not a valid tool call")

    if not normalized["name"].strip():
        raise ValueError(f"{context}: tool name is empty")

    payload = json.dumps(normalized, ensure_ascii=False, sort_keys=True)
    if not tool_calls_equal(normalized, payload):
        raise ValueError(f"{context}: normalized answer does not survive JSON roundtrip")


def validate_api_bank(data_dir: Optional[str] = None, *, strict_counts: bool = True) -> Dict[str, int]:
    base_dir = Path(api_bank_data_dir(data_dir))
    if not base_dir.is_dir():
        raise FileNotFoundError(f"API-Bank data directory does not exist: {base_dir}")

    counts: Dict[str, int] = {}
    for level in LEVELS:
        path = level_file(level, str(base_dir))
        if not path.is_file():
            raise FileNotFoundError(f"Missing API-Bank level file: {path}")

        with open(path, "r", encoding="utf-8") as f:
            items = json.load(f)

        if not isinstance(items, list):
            raise ValueError(f"{path}: expected a JSON list")

        expected_count = EXPECTED_LEVEL_COUNTS.get(level)
        if strict_counts and expected_count is not None and len(items) != expected_count:
            raise ValueError(f"{path}: expected {expected_count} records, found {len(items)}")

        for index, item in enumerate(items):
            context = f"{path.name}[{index}]"
            if not isinstance(item, dict):
                raise ValueError(f"{context}: expected an object")
            for key in ("system", "user", "answer"):
                if key not in item:
                    raise ValueError(f"{context}: missing required key {key!r}")
            if not str(item["system"]).strip():
                raise ValueError(f"{context}: system is empty")
            if not str(item["user"]).strip():
                raise ValueError(f"{context}: user is empty")
            _validate_answer(item["answer"], context)

        counts[level] = len(items)

    records = load_api_bank_records(data_dir=str(base_dir))
    expected_total = sum(counts.values())
    if len(records) != expected_total:
        raise ValueError(
            f"Normalized API-Bank loader returned {len(records)} records, expected {expected_total}. "
            "This usually means some answers failed tool-call normalization."
        )

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the local API-Bank placeholder/evaluation dataset.")
    parser.add_argument("--data_dir", default=None, help="API-Bank directory. Defaults to API_BANK_DATA_DIR or repo benchmarks/API-Bank.")
    parser.add_argument("--allow_count_mismatch", action="store_true", help="Validate schema but do not enforce copied benchmark counts.")
    args = parser.parse_args()

    base_dir = api_bank_data_dir(args.data_dir)
    counts = validate_api_bank(base_dir, strict_counts=not args.allow_count_mismatch)
    total = sum(counts.values())
    print(f"API-Bank data dir: {base_dir}")
    for level in LEVELS:
        print(f"  Level {level}: {counts[level]} records")
    print(f"OK: {total} API-Bank records validated.")


if __name__ == "__main__":
    main()
