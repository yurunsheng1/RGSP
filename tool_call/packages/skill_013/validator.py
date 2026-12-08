from skill_library.validators import parse_tool_answer


def _has_nested(value):
    if isinstance(value, dict):
        return any(isinstance(item, (dict, list)) for item in value.values())
    if isinstance(value, list):
        return any(isinstance(item, (dict, list)) for item in value)
    return False


def _result(errors, checks):
    return {"valid": not errors, "errors": list(errors), "checks": dict(checks)}


def validate_sample(sample):
    errors = []
    checks = {}
    system = str(sample.get("system") or "")
    lowered = system.lower()
    name, params = parse_tool_answer(sample)

    nested_terms = ("properties", "items", "dict", "array", "object", "preferences", "filters", "settings", "payload")
    checks["tool_name"] = name or ""
    checks["answer_tool_defined"] = bool(name and name.lower() in lowered)
    checks["has_nested_schema_signal"] = any(term in lowered for term in nested_terms)
    checks["has_nested_answer_parameter"] = _has_nested(params)

    if not name:
        errors.append("missing_tool_name")
    elif name.lower() not in lowered:
        errors.append("answer_tool_not_defined")
    if not checks["has_nested_schema_signal"]:
        errors.append("missing_nested_schema_signal")
    if not checks["has_nested_answer_parameter"]:
        errors.append("missing_nested_answer_parameter")

    return _result(errors, checks)
