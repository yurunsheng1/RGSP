import ast
import json
from typing import Any, Dict, List

from .grading import normalize_tool_call


def _contains_tool_call_contract(system: str) -> bool:
    lowered = system.lower()
    return "<tool_call>" in lowered and "</tool_call>" in lowered


def _final_request_is_explicit(user: str) -> bool:
    lowered = " ".join(user.lower().split())
    return any(
        phrase in lowered
        for phrase in (
            "one tool call",
            "single tool call",
            "only make one tool call",
            "exactly one tool call",
            "please only make one tool call",
        )
    )


def _answer_tool_is_defined(system: str, answer: Any) -> bool:
    call = normalize_tool_call(answer)
    if call is None:
        return False
    return call["name"].lower() in system.lower()


def _flatten_parameter_values(value: Any) -> List[str]:
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [str(value)]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if (stripped.startswith("[") and stripped.endswith("]")) or (
            stripped.startswith("{") and stripped.endswith("}")
        ):
            for loader in (json.loads, ast.literal_eval):
                try:
                    parsed = loader(stripped)
                except Exception:
                    continue
                return _flatten_parameter_values(parsed)
        return [stripped]
    if isinstance(value, dict):
        values: List[str] = []
        for item in value.values():
            values.extend(_flatten_parameter_values(item))
        return values
    if isinstance(value, (list, tuple, set)):
        values = []
        for item in value:
            values.extend(_flatten_parameter_values(item))
        return values
    return [str(value)]


def _value_is_checkable(value: str) -> bool:
    stripped = value.strip()
    if len(stripped) < 3:
        return False
    if stripped.lower() in {"true", "false", "none", "null"}:
        return False
    return True


def answer_evidence_score(system: str, user: str, answer: Any) -> float:
    call = normalize_tool_call(answer)
    if call is None:
        return 0.0

    context = f"{system}\n{user}".lower()
    values = [
        value
        for value in _flatten_parameter_values(call.get("parameters", {}))
        if _value_is_checkable(value)
    ]
    if not values:
        return 1.0

    found = 0
    for value in values:
        lowered = value.lower()
        if lowered in context:
            found += 1
            continue
        tokens = [token for token in lowered.replace("_", " ").replace("-", " ").split() if len(token) >= 3]
        if tokens and all(token in context for token in tokens):
            found += 1
    return found / len(values)


def check_task_sample_contract(sample: Dict[str, object]) -> Dict[str, object]:
    system = str(sample.get("system") or "")
    user = str(sample.get("user") or "")
    answer = sample.get("answer")

    tool_call_format = 1.0 if _contains_tool_call_contract(system) else 0.0
    answer_tool_defined = 1.0 if _answer_tool_is_defined(system, answer) else 0.0
    answer_evidence = answer_evidence_score(system, user, answer)
    final_request = 1.0 if _final_request_is_explicit(user) else 0.0

    errors = []
    if tool_call_format < 1.0:
        errors.append("system_missing_tool_call_output_contract")
    if answer_tool_defined < 1.0:
        errors.append("answer_tool_not_defined_in_system")
    if answer_evidence < 0.5:
        errors.append("answer_parameters_lack_context_evidence")
    if final_request < 1.0:
        errors.append("user_missing_final_one_tool_call_request")

    sample_contract = (tool_call_format + answer_tool_defined + answer_evidence + final_request) / 4.0
    return {
        "tool_call_format": tool_call_format,
        "answer_tool_defined": answer_tool_defined,
        "answer_evidence": answer_evidence,
        "final_request": final_request,
        "sample_contract": sample_contract,
        "contract_valid": 1.0 if not errors else 0.0,
        "contract_errors": errors,
    }
