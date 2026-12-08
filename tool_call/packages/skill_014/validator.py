from skill_library.validators import parse_tool_answer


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
    lowered = system.lower()
    name, params = parse_tool_answer(sample)

    checks["tool_name"] = name or ""
    checks["answer_tool_defined"] = bool(name and name.lower() in lowered)
    checks["has_required_signal"] = "required" in lowered
    checks["has_default_or_optional_signal"] = "default" in lowered or "optional" in lowered
    checks["parameter_count"] = len(params)
    checks["placeholder_values"] = [
        value for value in _flatten(params) if value.strip() in {"...", "... ...", "TODO"}
    ]

    if not name:
        errors.append("missing_tool_name")
    elif name.lower() not in lowered:
        errors.append("answer_tool_not_defined")
    if not checks["has_required_signal"]:
        errors.append("missing_required_signal")
    if not checks["has_default_or_optional_signal"]:
        errors.append("missing_default_or_optional_signal")
    if not params:
        errors.append("missing_parameters")
    if checks["placeholder_values"]:
        errors.append("placeholder_parameter_values")

    return _result(errors, checks)
