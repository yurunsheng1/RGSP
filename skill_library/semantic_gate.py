"""Domain-agnostic answerability checks for generated tool-call records.

The gate deliberately does not try to understand a particular domain.  It
separates records that are structurally broken from records whose semantics
are not proven by the available evidence.  The latter are ``unknown`` rather
than silently accepted, so a router can keep them in the ordinary training
pool without allowing them to influence Lookahead updates.
"""

from __future__ import annotations

import json
import re
from typing import Dict, Mapping, Tuple

from skill_library.validators import parse_tool_answer


_PLACEHOLDERS = {"", "...", "…", "todo", "tbd", "unknown", "n/a"}


def _truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "on"}


def _text(record: Mapping[str, object]) -> str:
    parts = []
    # The system prompt describes schemas and examples; it is not evidence
    # that a concrete parameter value appeared in the dialogue.
    for key in ("user", "question", "problem", "prompt"):
        value = record.get(key)
        if value not in (None, ""):
            parts.append(str(value))
    return "\n".join(parts)


def _leaves(value: object):
    if isinstance(value, Mapping):
        for item in value.values():
            yield from _leaves(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _leaves(item)
    elif value not in (None, ""):
        yield str(value).strip()


def _answer_counts(record: Mapping[str, object]) -> Tuple[int, int, int]:
    raw = record.get("answer_counts", {})
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = {}
    if not isinstance(raw, Mapping):
        return 0, 0, 0
    counts = []
    for value in raw.values():
        try:
            counts.append(int(value))
        except (TypeError, ValueError):
            continue
    counts.sort(reverse=True)
    if not counts:
        return 0, 0, 0
    return len(counts), counts[0], counts[1] if len(counts) > 1 else 0


def evaluate_record(record: Mapping[str, object]) -> Dict[str, object]:
    """Return a tri-state, domain-independent semantic assessment.

    ``valid`` means that a package validator passed, or that every answer
    parameter is literally grounded in the supplied context.  ``unknown``
    means the record may be a valid reasoning problem, but this generic gate
    cannot prove it without a domain rule or an independent semantic judge.
    ``invalid`` is reserved for structural contradictions and placeholders.
    """

    errors = []
    unknown_reasons = []
    checks: Dict[str, object] = {}
    name, params = parse_tool_answer(record)
    text = _text(record)
    checks["tool_name"] = name or ""
    checks["has_tool_name"] = bool(name)
    if not name:
        errors.append("missing_tool_name")
    elif not re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", str(record.get("system") or ""), re.I):
        errors.append("tool_not_declared_in_system")

    placeholder_values = [value for value in _leaves(params) if value.lower() in _PLACEHOLDERS]
    checks["placeholder_values"] = placeholder_values
    if placeholder_values:
        errors.append("placeholder_parameter")

    ungrounded = []
    for value in _leaves(params):
        if value.lower() in _PLACEHOLDERS:
            continue
        if value not in text:
            ungrounded.append(value)
    checks["ungrounded_values"] = ungrounded
    if ungrounded:
        unknown_reasons.append("parameter_not_literally_grounded")

    mode_count, majority_count, second_count = _answer_counts(record)
    checks["answer_mode_count"] = mode_count
    checks["majority_count"] = majority_count
    checks["second_count"] = second_count
    checks["majority_margin"] = majority_count - second_count
    if mode_count > 1 and not _truthy(record.get("unique_majority", True)):
        unknown_reasons.append("non_unique_majority")

    validator_present = _truthy(record.get("validator_present"))
    validator_valid = record.get("validator_valid")
    if validator_present and not _truthy(validator_valid):
        errors.extend(str(item) for item in (record.get("validator_errors") or ["package_validator_rejected"]))
    checks["package_validator_present"] = validator_present
    checks["package_validator_valid"] = validator_valid if validator_valid is not None else None

    if errors:
        status = "invalid"
    elif validator_present and _truthy(validator_valid):
        # A skill-local validator may know deterministic derivations that the
        # generic literal-grounding check intentionally does not attempt.
        status = "valid"
    elif not ungrounded:
        status = "valid"
    else:
        status = "unknown"

    return {
        "semantic_status": status,
        "semantic_valid": 1.0 if status == "valid" else 0.0,
        "semantic_unknown": 1.0 if status == "unknown" else 0.0,
        "semantic_errors": errors,
        "semantic_unknown_reasons": sorted(set(unknown_reasons)),
        "semantic_checks": checks,
    }


def annotate_record(record: Mapping[str, object]) -> Dict[str, object]:
    """Copy a record and attach stable gate fields for JSON artifacts."""

    annotated = dict(record)
    annotated.update(evaluate_record(record))
    return annotated
