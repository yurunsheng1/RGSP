import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .grading import normalize_tool_call


DEFAULT_API_BANK_DATA_DIR = str(Path(__file__).resolve().parents[1] / "benchmarks" / "API-Bank")
LEVELS = ("1", "2", "3")
REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_data_dir(path: str) -> str:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return str(candidate)

    cwd_candidate = candidate.resolve()
    if cwd_candidate.exists():
        return str(cwd_candidate)

    return str((REPO_ROOT / candidate).resolve())


def api_bank_data_dir(path: Optional[str] = None) -> str:
    return _resolve_data_dir(path or os.getenv("API_BANK_DATA_DIR") or DEFAULT_API_BANK_DATA_DIR)


def level_file(level: str, data_dir: Optional[str] = None) -> Path:
    return Path(api_bank_data_dir(data_dir)) / f"level-{level}-api_processed.json"


def load_api_bank_records(levels: Iterable[str] = LEVELS, data_dir: Optional[str] = None) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    for level in levels:
        path = level_file(str(level), data_dir)
        with open(path, "r", encoding="utf-8") as f:
            items = json.load(f)
        for index, item in enumerate(items):
            answer = normalize_tool_call(item.get("answer"))
            if answer is None:
                continue
            records.append(
                {
                    "system": item["system"],
                    "user": item["user"],
                    "answer": answer,
                    "level": f"Level{level}",
                    "id": index,
                    "other": item.get("other", {}),
                }
            )
    return records
