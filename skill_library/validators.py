import json
import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


def _result(errors: Sequence[str], checks: Mapping[str, object]) -> Dict[str, object]:
    return {
        "valid": not errors,
        "errors": list(errors),
        "checks": dict(checks),
    }


def _jsonish(value: object) -> object:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return value
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return value


def _extract_json_object(text: str) -> Optional[Dict[str, object]]:
    stripped = str(text or "").strip()
    if not stripped:
        return None
    tag_match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", stripped, flags=re.DOTALL)
    if tag_match:
        stripped = tag_match.group(1)
    elif stripped.startswith("<tool_call>") and stripped.endswith("</tool_call>"):
        stripped = stripped[len("<tool_call>") : -len("</tool_call>")].strip()
    if not stripped.startswith("{"):
        object_match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
        if object_match:
            stripped = object_match.group(0)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_tool_answer(sample: Mapping[str, object]) -> Tuple[Optional[str], Dict[str, object]]:
    answer = sample.get("answer", sample.get("reference_answer", ""))
    if isinstance(answer, dict):
        parsed = answer
    else:
        parsed = _extract_json_object(str(answer))
    if not isinstance(parsed, dict):
        return None, {}
    name = parsed.get("name")
    params = parsed.get("parameters", {})
    if not isinstance(params, dict):
        params = {}
    return str(name) if name not in ("", None) else None, dict(params)


def sample_text(sample: Mapping[str, object]) -> str:
    parts = []
    for key in ("system", "user", "question", "problem", "prompt"):
        value = sample.get(key)
        if value not in ("", None):
            parts.append(str(value))
    return "\n".join(parts)


def _value_in_text(value: object, text: str) -> bool:
    if value in ("", None):
        return False
    if isinstance(value, (list, tuple, set)):
        return all(_value_in_text(item, text) for item in value)
    if isinstance(value, dict):
        return all(_value_in_text(item, text) for item in value.values())
    value_text = str(value).strip()
    return bool(value_text) and value_text in text


def validate_tool_skill(
    sample: Mapping[str, object],
    *,
    allowed_tools: Sequence[str],
    required_params: Optional[Mapping[str, Sequence[str]]] = None,
    forbidden_tools: Sequence[str] = (),
    grounded_params: Sequence[str] = (),
    date_params: Sequence[str] = (),
    datetime_params: Sequence[str] = (),
    no_extra_params: bool = False,
) -> Dict[str, object]:
    errors: List[str] = []
    checks: Dict[str, object] = {}
    name, params = parse_tool_answer(sample)
    text = sample_text(sample)
    allowed = set(allowed_tools)
    forbidden = set(forbidden_tools)
    required = dict(required_params or {})

    checks["tool_name"] = name or ""
    checks["allowed_tool"] = name in allowed
    if name not in allowed:
        errors.append(f"unexpected_tool:{name}")
    if name in forbidden:
        errors.append(f"forbidden_tool:{name}")

    expected_params = tuple(required.get(name or "", ()))
    missing = [param for param in expected_params if param not in params or params.get(param) in ("", None)]
    checks["missing_params"] = missing
    if missing:
        errors.append("missing_params:" + ",".join(missing))
    if no_extra_params and expected_params:
        extra = sorted(set(params) - set(expected_params))
        checks["extra_params"] = extra
        if extra:
            errors.append("extra_params:" + ",".join(extra))

    ungrounded = [
        param
        for param in grounded_params
        if param in params and not _value_in_text(params.get(param), text)
    ]
    checks["ungrounded_params"] = ungrounded
    if ungrounded:
        errors.append("ungrounded_params:" + ",".join(ungrounded))

    bad_dates = [
        param
        for param in date_params
        if param in params and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(params.get(param)))
    ]
    checks["bad_date_params"] = bad_dates
    if bad_dates:
        errors.append("bad_date_params:" + ",".join(bad_dates))

    bad_datetimes = [
        param
        for param in datetime_params
        if param in params and not re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", str(params.get(param)))
    ]
    checks["bad_datetime_params"] = bad_datetimes
    if bad_datetimes:
        errors.append("bad_datetime_params:" + ",".join(bad_datetimes))

    return _result(errors, checks)


def _as_list(value: object) -> List[object]:
    value = _jsonish(value)
    if isinstance(value, list):
        return value
    if value in ("", None):
        return []
    return [value]


def _as_kwargs_list(value: object) -> List[Dict[str, object]]:
    items = _as_list(value)
    normalized = []
    for item in items:
        item = _jsonish(item)
        normalized.append(dict(item) if isinstance(item, dict) else {})
    return normalized


def if_instruction_ids(sample: Mapping[str, object]) -> List[str]:
    return [str(item) for item in _as_list(sample.get("instruction_id_list"))]


def _literal_values(value: object) -> Iterable[str]:
    value = _jsonish(value)
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key) == "relation":
                continue
            yield from _literal_values(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _literal_values(item)
    elif value not in ("", None):
        yield str(value)


def validate_if_skill(
    sample: Mapping[str, object],
    *,
    required_ids: Sequence[str],
    optional_ids: Sequence[str] = (),
    prompt_contains: Sequence[str] = (),
    check_kwargs_visible: bool = True,
) -> Dict[str, object]:
    errors: List[str] = []
    checks: Dict[str, object] = {}
    prompt = str(sample.get("prompt") or sample.get("user") or "")
    prompt_lower = prompt.lower()
    instruction_ids = if_instruction_ids(sample)
    kwargs_list = _as_kwargs_list(sample.get("kwargs"))
    required = set(required_ids)
    allowed = required | set(optional_ids)

    missing = sorted(required - set(instruction_ids))
    unexpected = sorted(set(instruction_ids) - allowed)
    checks["instruction_ids"] = instruction_ids
    checks["missing_instruction_ids"] = missing
    checks["unexpected_instruction_ids"] = unexpected
    if missing:
        errors.append("missing_instruction_ids:" + ",".join(missing))
    if unexpected:
        errors.append("unexpected_instruction_ids:" + ",".join(unexpected))
    if len(instruction_ids) != len(kwargs_list):
        errors.append("instruction_kwargs_length_mismatch")

    missing_prompt_terms = [term for term in prompt_contains if str(term).lower() not in prompt_lower]
    checks["missing_prompt_terms"] = missing_prompt_terms
    if missing_prompt_terms:
        errors.append("missing_prompt_terms:" + ",".join(missing_prompt_terms))

    if check_kwargs_visible:
        invisible = []
        for kwargs in kwargs_list:
            for value in _literal_values(kwargs):
                if str(value).lower() not in prompt_lower:
                    invisible.append(value)
        checks["kwargs_not_visible"] = invisible
        if invisible:
            errors.append("kwargs_not_visible:" + ",".join(invisible[:5]))

    return _result(errors, checks)
