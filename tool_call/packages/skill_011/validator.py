import re

from skill_library.validators import parse_tool_answer, sample_text


def _flatten(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _flatten(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _flatten(item)
    elif value not in ("", None):
        yield str(value)


def _result(errors, checks):
    return {"valid": not errors, "errors": list(errors), "checks": dict(checks)}


def validate_sample(sample):
    errors = []
    checks = {}
    system = str(sample.get("system") or "")
    text = sample_text(sample)
    name, params = parse_tool_answer(sample)

    checks["tool_name"] = name or ""
    checks["has_params"] = bool(params)
    checks["has_required_signal"] = "required" in system.lower()
    checks["answer_tool_defined"] = bool(name and name.lower() in system.lower())

    if not name:
        errors.append("missing_tool_name")
    elif name.lower() not in system.lower():
        errors.append("answer_tool_not_defined")
    if not params:
        errors.append("missing_parameters")
    if "required" not in system.lower():
        errors.append("missing_required_parameter_signal")

    placeholder_values = [
        value
        for value in _flatten(params)
        if value.strip() in {"...", "... ...", "TODO", "None"}
    ]
    checks["placeholder_values"] = placeholder_values
    if placeholder_values:
        errors.append("placeholder_parameter_values")

    value_hits = 0
    values = [value for value in _flatten(params) if len(value.strip()) >= 2]
    lowered_text = text.lower()
    for value in values:
        lowered = value.lower()
        tokens = [token for token in re.split(r"[^a-z0-9]+", lowered) if len(token) >= 2]
        if lowered in lowered_text or (tokens and all(token in lowered_text for token in tokens)):
            value_hits += 1
    checks["grounded_value_rate"] = value_hits / len(values) if values else 1.0
    if values and checks["grounded_value_rate"] < 0.5:
        errors.append("answer_values_lack_grounding")

    return _result(errors, checks)
