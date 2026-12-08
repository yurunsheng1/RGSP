import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence


EVIDENCE_VERSION = 1

SAMPLE_KEYS = (
    "system",
    "user",
    "question",
    "problem",
    "answer",
    "reference_answer",
    "majority_answer",
)
SIGNAL_KEYS = (
    "score",
    "p_hat",
    "consistency",
    "majority_count",
    "majority_score",
    "unique_majority",
    "valid_answer_count",
    "total_samples",
    "answer_counts",
    "results",
    "parsed_predictions",
    "validator_present",
    "validator_valid",
    "validator_errors",
    "validator_checks",
    "contract_valid",
    "contract_errors",
    "tool_call_format",
    "answer_tool_defined",
    "answer_evidence",
    "final_request",
    "sample_contract",
)
METADATA_KEYS = (
    "skill_id",
    "skill_name",
    "skill_description",
    "skill_example",
    "skill_reference",
    "skill_example_notes",
    "skill_added_iteration",
    "skill_source",
    "skill_disclosure_policy",
    "skill_disclosure_level",
    "source_skill_id",
    "source_skill_name",
    "source_skill_description",
    "source_skill_added_iteration",
    "data_source",
)


def record_key(record: Mapping[str, object]) -> str:
    system = str(record.get("system") or "").strip()
    user = str(record.get("user") or record.get("question") or record.get("problem") or "").strip()
    payload = f"{system}\n\n{user}".strip()
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _jsonable(value: object) -> object:
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except (TypeError, ValueError):
        return str(value)


def _selected(mapping: Mapping[str, object], keys: Sequence[str]) -> Dict[str, object]:
    output: Dict[str, object] = {}
    for key in keys:
        if key in mapping and mapping[key] not in ("", None):
            output[key] = _jsonable(mapping[key])
    return output


def build_refinement_evidence_record(
    record: Mapping[str, object],
    *,
    stage: str,
    evidence_type: str,
    filter_reason: str,
    iteration: Optional[int] = None,
    selected_answer: object = None,
    extra_signals: Optional[Mapping[str, object]] = None,
    extra_sample_fields: Optional[Mapping[str, object]] = None,
) -> Optional[Dict[str, object]]:
    """Build one per-skill refinement evidence record without imposing error labels."""
    skill_id = str(record.get("skill_id") or "").strip()
    if not skill_id:
        return None

    sample = _selected(record, SAMPLE_KEYS)
    if selected_answer not in ("", None):
        sample["selected_answer"] = _jsonable(selected_answer)
    if extra_sample_fields:
        sample.update({key: _jsonable(value) for key, value in extra_sample_fields.items() if value not in ("", None)})

    signals = _selected(record, SIGNAL_KEYS)
    if extra_signals:
        signals.update({key: _jsonable(value) for key, value in extra_signals.items() if value not in ("", None)})

    evidence: Dict[str, object] = {
        "evidence_version": EVIDENCE_VERSION,
        "stage": str(stage),
        "evidence_type": str(evidence_type),
        "filter_reason": str(filter_reason),
        "skill_id": skill_id,
        "record_key": record_key(record),
        "sample": sample,
        "signals": signals,
    }
    if iteration is not None:
        evidence["iteration"] = int(iteration)

    metadata = _selected(record, METADATA_KEYS)
    if metadata:
        evidence["metadata"] = metadata
        for key in ("skill_name", "skill_description"):
            if key in metadata:
                evidence[key] = metadata[key]
    return evidence


@contextmanager
def _evidence_append_lock(path: str):
    lock_root = os.getenv("SKILL_SP_LOCAL_LOCK_DIR", "").strip()
    if not lock_root:
        lock_root = os.path.join(tempfile.gettempdir(), "skill_skill_sp_refinement_locks")
    os.makedirs(lock_root, exist_ok=True)
    normalized_path = os.path.abspath(os.path.expanduser(path))
    digest = hashlib.sha256(normalized_path.encode("utf-8")).hexdigest()[:16]
    lock_path = os.path.join(lock_root, f"{os.path.basename(normalized_path)}.{digest}.lock")
    lock_file = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()


def append_refinement_evidence(path: str, records: Iterable[Optional[Mapping[str, object]]]) -> int:
    if not path:
        return 0

    items = [record for record in records if record]
    if not items:
        return 0

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in items)
    with _evidence_append_lock(path):
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
    return len(items)


def load_refinement_evidence(paths: Sequence[str] | str) -> List[Dict[str, object]]:
    if isinstance(paths, str):
        paths = [paths]

    records: List[Dict[str, object]] = []
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict) and item.get("skill_id"):
                    records.append(item)
    return records


def evidence_sample_for_validator(evidence: Mapping[str, object]) -> Dict[str, object]:
    sample = evidence.get("sample")
    if not isinstance(sample, dict):
        return {}
    output = {
        "system": sample.get("system", ""),
        "user": sample.get("user") or sample.get("question") or sample.get("problem") or "",
        "answer": sample.get("selected_answer", sample.get("answer", "")),
    }
    return {key: value for key, value in output.items() if value not in ("", None)}
