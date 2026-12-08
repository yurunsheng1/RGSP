import re

from skill_library.validators import parse_tool_answer, sample_text


def _result(errors, checks):
    return {"valid": not errors, "errors": list(errors), "checks": dict(checks)}


def _tool_count(system):
    numbered = re.findall(r"(?im)^\s*\d+\.\s*Name\s*:", system)
    if numbered:
        return len(numbered)
    return len(re.findall(r"(?i)\bName\s*:", system))


def validate_sample(sample):
    errors = []
    checks = {}
    system = str(sample.get("system") or "")
    user = str(sample.get("user") or "")
    text = sample_text(sample)
    name, params = parse_tool_answer(sample)
    tool_count = _tool_count(system)
    lowered_user = " ".join(user.lower().split())

    checks["tool_name"] = name or ""
    checks["tool_count"] = tool_count
    checks["answer_tool_defined"] = bool(name and name.lower() in system.lower())
    checks["has_final_request"] = "one tool call" in lowered_user or "only make one tool call" in lowered_user
    checks["has_parameters"] = bool(params)
    checks["context_length"] = len(text)

    if tool_count < 2:
        errors.append("not_enough_candidate_tools")
    if not name:
        errors.append("missing_tool_name")
    elif name.lower() not in system.lower():
        errors.append("answer_tool_not_defined")
    if not checks["has_final_request"]:
        errors.append("missing_final_one_tool_call_request")
    if not params:
        errors.append("missing_parameters")

    return _result(errors, checks)
