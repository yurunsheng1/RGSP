from skill_library.validators import parse_tool_answer


def _flatten(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _flatten(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _flatten(item)
    elif value not in ("", None):
        yield value


def _result(errors, checks):
    return {"valid": not errors, "errors": list(errors), "checks": dict(checks)}


def validate_sample(sample):
    errors = []
    checks = {}
    system = str(sample.get("system") or "")
    lowered = system.lower()
    name, params = parse_tool_answer(sample)
    values = list(_flatten(params))

    checks["tool_name"] = name or ""
    checks["answer_tool_defined"] = bool(name and name.lower() in lowered)
    checks["has_language_hint"] = any(term in lowered for term in ("java", "javascript", "language-specific"))
    checks["has_string_representation_hint"] = "string representation" in lowered
    checks["string_answer_value_count"] = sum(1 for value in values if isinstance(value, str) and value.strip())

    if not name:
        errors.append("missing_tool_name")
    elif name.lower() not in lowered:
        errors.append("answer_tool_not_defined")
    if not checks["has_language_hint"]:
        errors.append("missing_language_type_hint")
    if not checks["has_string_representation_hint"]:
        errors.append("missing_string_representation_hint")
    if checks["string_answer_value_count"] < 1:
        errors.append("missing_string_answer_value")

    return _result(errors, checks)
