import ast
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional


TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
CODE_FENCE_RE = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)
PLAIN_JSON_TOOL_CALL_COMPAT_MODES = {"granite", "plain_json", "json"}


@dataclass
class ToolCallStats:
    majority_answer: object
    majority_count: int
    majority_score: float
    unique_majority: bool
    p_hat: float
    consistency: bool
    valid_answer_count: int
    total_samples: int
    answer_counts: Dict[str, int]
    parsed_predictions: List[object]


def _strip_code_fence(text: str) -> str:
    stripped = str(text or "").strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            first = lines[0].strip()
            if first == "```" or first.startswith("```json"):
                return "\n".join(lines[1:-1]).strip()
    return stripped


def _loads_object(text: str) -> Any:
    payload = _strip_code_fence(text)
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return ast.literal_eval(payload)


def _plain_json_tool_call_compat_enabled(accept_plain_json: Optional[bool] = None) -> bool:
    if accept_plain_json is not None:
        return accept_plain_json
    mode = os.getenv("SKILL_SP_TOOL_CALL_COMPAT_MODE", "").strip().lower()
    return mode in PLAIN_JSON_TOOL_CALL_COMPAT_MODES


def _contains_ellipsis(value: Any) -> bool:
    if value is Ellipsis:
        return True
    if isinstance(value, dict):
        return any(_contains_ellipsis(key) or _contains_ellipsis(item) for key, item in value.items())
    if isinstance(value, (list, tuple, set)):
        return any(_contains_ellipsis(item) for item in value)
    return False


def _is_json_compatible(value: Any) -> bool:
    if value is None or isinstance(value, (str, int, float, bool)):
        return True
    if isinstance(value, list):
        return all(_is_json_compatible(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _is_json_compatible(item) for key, item in value.items())
    return False


def normalize_tool_call(value: Any) -> Optional[Dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = _loads_object(value)
        except Exception:
            return None

    if isinstance(value, list):
        if not value:
            return None
        value = value[0]

    if not isinstance(value, dict):
        return None

    if _contains_ellipsis(value):
        return None

    name = value.get("name")
    if name is None:
        return None

    parameters = value.get("parameters")
    if parameters is None:
        parameters = value.get("arguments")
    if parameters is None:
        parameters = {}
    if isinstance(parameters, str):
        try:
            parsed_parameters = _loads_object(parameters)
            if isinstance(parsed_parameters, dict):
                parameters = parsed_parameters
        except Exception:
            pass
    if not isinstance(parameters, dict):
        return None

    if _contains_ellipsis(parameters) or not _is_json_compatible(parameters):
        return None

    return {"name": str(name), "parameters": parameters}


def _normalize_plain_json_tool_call(value: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(value, dict):
        return None
    if "name" not in value or ("parameters" not in value and "arguments" not in value):
        return None
    return normalize_tool_call(value)


def _plain_json_payload_tool_calls(value: Any) -> List[Dict[str, Any]]:
    if isinstance(value, list):
        calls: List[Dict[str, Any]] = []
        for item in value:
            calls.extend(_plain_json_payload_tool_calls(item))
        return calls

    if not isinstance(value, dict):
        return []

    calls = []
    wrapped_calls = value.get("tool_calls")
    if isinstance(wrapped_calls, list):
        for item in wrapped_calls:
            calls.extend(_plain_json_payload_tool_calls(item))

    normalized = _normalize_plain_json_tool_call(value)
    if normalized is not None:
        calls.append(normalized)
    return calls


def _balanced_jsonish_objects(text: str) -> Iterable[str]:
    start: Optional[int] = None
    depth = 0
    in_string = False
    escaped = False

    for index, char in enumerate(text or ""):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                yield text[start : index + 1]
                start = None


def _plain_json_candidates(text: str) -> Iterable[str]:
    raw = str(text or "").strip()
    if not raw:
        return []

    candidates = [raw]
    candidates.extend(match.group(1).strip() for match in CODE_FENCE_RE.finditer(raw))
    candidates.extend(_balanced_jsonish_objects(raw))
    return candidates


def _parse_plain_json_tool_calls(text: str) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    seen_calls = set()
    seen = set()
    for candidate in _plain_json_candidates(text):
        candidate = candidate.strip().rstrip(",")
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        try:
            payload = _loads_object(candidate)
        except Exception:
            continue
        for call in _plain_json_payload_tool_calls(payload):
            key = json.dumps(call, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            if key not in seen_calls:
                seen_calls.add(key)
                calls.append(call)
    return calls


def _parse_jsonish_lines(block: str) -> Iterable[Any]:
    block = block.strip()
    if not block:
        return []

    candidates: List[Any] = []
    try:
        parsed = _loads_object(block)
        if isinstance(parsed, list):
            candidates.extend(parsed)
        else:
            candidates.append(parsed)
        return candidates
    except Exception:
        pass

    for line in block.splitlines():
        line = line.strip().rstrip(",")
        if not line:
            continue
        try:
            candidates.append(_loads_object(line))
        except Exception:
            continue
    return candidates


def parse_tool_calls(text: str, *, accept_plain_json: Optional[bool] = None) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    for block in TOOL_CALL_RE.findall(text or ""):
        for candidate in _parse_jsonish_lines(block):
            normalized = normalize_tool_call(candidate)
            if normalized is not None:
                calls.append(normalized)
    if calls or not _plain_json_tool_call_compat_enabled(accept_plain_json):
        return calls
    return _parse_plain_json_tool_calls(text)


def tool_call_key(value: Any) -> str:
    normalized = normalize_tool_call(value)
    if normalized is None:
        return ""
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def tool_calls_equal(lhs: Any, rhs: Any) -> bool:
    lhs_call = normalize_tool_call(lhs)
    rhs_call = normalize_tool_call(rhs)
    if lhs_call is None or rhs_call is None:
        return False
    return lhs_call == rhs_call


def has_matching_tool_call(predicted_calls: Iterable[Any], reference_call: Any) -> bool:
    return any(tool_calls_equal(predicted, reference_call) for predicted in predicted_calls)


def response_format_valid(
    response: str,
    require_think: bool = False,
    require_single_call: bool = False,
    *,
    accept_plain_json: Optional[bool] = None,
) -> bool:
    if require_think and not re.search(r"<think>.*?</think>", response or "", flags=re.DOTALL):
        return False
    calls = parse_tool_calls(response or "", accept_plain_json=accept_plain_json)
    if require_single_call:
        return len(calls) == 1
    return bool(calls)


def score_tool_call_response(
    response: str,
    reference_call: Any,
    *,
    require_think: bool = False,
    require_single_call: bool = False,
    accept_plain_json: Optional[bool] = None,
) -> Dict[str, float]:
    calls = parse_tool_calls(response or "", accept_plain_json=accept_plain_json)
    format_score = 1.0 if response_format_valid(
        response,
        require_think=require_think,
        require_single_call=require_single_call,
        accept_plain_json=accept_plain_json,
    ) else 0.0
    accuracy_score = 1.0 if has_matching_tool_call(calls, reference_call) else 0.0
    return {"format": format_score, "accuracy": accuracy_score}


def summarize_tool_call_predictions(
    raw_outputs: List[str],
    reference_call: Any,
    *,
    accept_plain_json: Optional[bool] = None,
) -> ToolCallStats:
    total_samples = len(raw_outputs)
    parsed_predictions: List[object] = []
    answer_counts: Counter[str] = Counter()
    key_to_call: Dict[str, Dict[str, Any]] = {}
    correct_count = 0

    for output in raw_outputs:
        calls = parse_tool_calls(output or "", accept_plain_json=accept_plain_json)
        first_call = calls[0] if calls else None
        parsed_predictions.append(first_call)
        if first_call is not None:
            key = tool_call_key(first_call)
            if key:
                answer_counts[key] += 1
                key_to_call[key] = first_call
        if has_matching_tool_call(calls, reference_call):
            correct_count += 1

    if answer_counts:
        majority_key = max(answer_counts, key=answer_counts.get)
        majority_answer: object = key_to_call[majority_key]
        majority_count = answer_counts[majority_key]
        unique_majority = sum(1 for count in answer_counts.values() if count == majority_count) == 1
    else:
        majority_answer = ""
        majority_count = 0
        unique_majority = False

    majority_score = majority_count / total_samples if total_samples else 0.0
    p_hat = correct_count / total_samples if total_samples else 0.0
    consistency = tool_calls_equal(majority_answer, reference_call)

    return ToolCallStats(
        majority_answer=majority_answer,
        majority_count=majority_count,
        majority_score=majority_score,
        unique_majority=unique_majority,
        p_hat=p_hat,
        consistency=consistency,
        valid_answer_count=sum(answer_counts.values()),
        total_samples=total_samples,
        answer_counts=dict(answer_counts),
        parsed_predictions=parsed_predictions,
    )
