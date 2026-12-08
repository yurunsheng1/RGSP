import ast
import json
import re
from typing import Any, Dict, Optional

from .grading import normalize_tool_call


SAMPLE_RE = re.compile(r"<sample>(.*?)</sample>", re.DOTALL)
TAGGED_FIELD_RES = {
    field: re.compile(rf"<{field}>\s*(.*?)\s*</{field}>", re.DOTALL)
    for field in ("system", "user", "answer")
}
# Ministral sometimes emits the requested JSON object with raw newlines in
# quoted system/user values (and occasionally uses backticks as delimiters).
# Keep this fallback scoped to the questioner sample envelope.  The semantic
# sample contract is still checked by check_task_sample_contract downstream.
LOOSE_FIELD_RE = re.compile(
    r"(?m)^[ \t]{0,8}[\"'`]?(?P<field>system|user|answer)[\"'`]?[ \t]*:"
)


def _strip_code_fence(text: str) -> str:
    stripped = str(text or "").strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _loads_object(text: str) -> Any:
    payload = _strip_code_fence(text)
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return ast.literal_eval(payload)


def _extract_json_payload(text: str) -> str:
    matches = SAMPLE_RE.findall(text or "")
    if matches:
        return matches[-1].strip()

    stripped = _strip_code_fence(text)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def _extract_tagged_sample(text: str) -> Optional[Dict[str, object]]:
    matches = list(SAMPLE_RE.finditer(text or ""))
    if not matches:
        return None

    payload = matches[-1].group(1)
    fields = {}
    field_matches = {}
    for field, pattern in TAGGED_FIELD_RES.items():
        matches = list(pattern.finditer(payload))
        if len(matches) != 1 or not matches[0].group(1).strip():
            return None
        field_matches[field] = matches[0]
        fields[field] = matches[0].group(1).strip()

    system_match = field_matches["system"]
    user_match = field_matches["user"]
    answer_match = field_matches["answer"]
    if not (system_match.end() <= user_match.start() and user_match.end() <= answer_match.start()):
        return None
    outside_fields = "".join(
        (
            payload[: system_match.start()],
            payload[system_match.end() : user_match.start()],
            payload[user_match.end() : answer_match.start()],
            payload[answer_match.end() :],
        )
    )
    if outside_fields.strip():
        return None

    try:
        answer = json.loads(str(fields["answer"]))
    except json.JSONDecodeError:
        return None
    answer = normalize_tool_call(answer)
    if answer is None:
        return None

    return {
        "system": str(fields["system"]),
        "user": str(fields["user"]),
        "answer": answer,
    }


def _decode_loose_string(raw: str) -> str:
    """Decode a JSON-ish string whose newlines/quotes were not escaped."""
    value = str(raw or "").strip().rstrip(",").strip()
    if len(value) >= 2 and value[0] in "\"'`" and value[-1] == value[0]:
        value = value[1:-1]

    decoded = []
    index = 0
    escape_map = {
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "b": "\b",
        "f": "\f",
        "\\": "\\",
        "/": "/",
        "\"": "\"",
        "'": "'",
        "`": "`",
    }
    while index < len(value):
        char = value[index]
        if char != "\\" or index + 1 >= len(value):
            decoded.append(char)
            index += 1
            continue
        escaped = value[index + 1]
        if escaped == "u" and index + 5 < len(value):
            codepoint = value[index + 2 : index + 6]
            try:
                decoded.append(chr(int(codepoint, 16)))
                index += 6
                continue
            except ValueError:
                pass
        decoded.append(escape_map.get(escaped, "\\" + escaped))
        index += 2
    return "".join(decoded).strip()


def _extract_balanced_object(text: str) -> Optional[str]:
    """Extract the first balanced object, allowing JSON-ish string values."""
    start = str(text or "").find("{")
    if start < 0:
        return None

    depth = 0
    quote: Optional[str] = None
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in "\"'`":
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _repair_common_unquoted_dates(text: str) -> str:
    """Repair date/time scalar values occasionally emitted without quotes."""
    return re.sub(
        r"(:\s*)(\d{4}-\d{2}-\d{2}(?:T[^,}\s]+)?)(?=\s*[,}])",
        r'\1"\2"',
        text,
    )


def _loads_loose_object(raw: str) -> Any:
    candidates = []
    stripped = str(raw or "").strip()
    if stripped:
        candidates.append(stripped.rstrip(",").strip())
    balanced = _extract_balanced_object(stripped)
    if balanced and balanced not in candidates:
        candidates.append(balanced)

    for candidate in candidates:
        repaired = _repair_common_unquoted_dates(candidate)
        for payload in (candidate, repaired):
            for loader in (json.loads, ast.literal_eval):
                try:
                    value = loader(payload)
                except Exception:
                    continue
                if isinstance(value, dict):
                    return value
    return None


def _extract_loose_sample(text: str) -> Optional[Dict[str, object]]:
    """Parse a JSON-ish <sample> object while preserving strict semantics."""
    payload = _extract_json_payload(text)
    matches = list(LOOSE_FIELD_RE.finditer(payload))
    if not matches:
        return None

    system_matches = [match for match in matches if match.group("field") == "system"]
    answer_matches = [match for match in matches if match.group("field") == "answer"]
    if not system_matches or not answer_matches:
        return None

    system_match = system_matches[0]
    answer_match = answer_matches[-1]
    user_matches = [
        match
        for match in matches
        if match.group("field") == "user"
        and system_match.end() < match.start() < answer_match.start()
    ]
    if not user_matches:
        return None
    user_match = user_matches[-1]

    system = _decode_loose_string(payload[system_match.end() : user_match.start()])
    user = _decode_loose_string(payload[user_match.end() : answer_match.start()])
    answer = _loads_loose_object(payload[answer_match.end() :])
    answer = normalize_tool_call(answer)
    if not system or not user or answer is None:
        return None
    return {"system": system, "user": user, "answer": answer}


def parse_task_sample(text: str) -> Optional[Dict[str, object]]:
    tagged = _extract_tagged_sample(text)
    if tagged is not None:
        return tagged

    try:
        data = _loads_object(_extract_json_payload(text))
    except Exception:
        data = None

    if not isinstance(data, dict):
        return _extract_loose_sample(text)

    system = str(data.get("system") or "").strip()
    user = str(data.get("user") or "").strip()
    answer = normalize_tool_call(data.get("answer"))
    if not system or not user or answer is None:
        return _extract_loose_sample(text)

    return {"system": system, "user": user, "answer": answer}


def inspect_task_sample_format(text: str) -> Dict[str, float]:
    raw = str(text or "")
    stripped = raw.strip()
    sample_matches = list(SAMPLE_RE.finditer(raw))
    sample_open_count = raw.count("<sample>")
    sample_close_count = raw.count("</sample>")
    envelope = float(
        len(sample_matches) == 1
        and sample_open_count == 1
        and sample_close_count == 1
    )

    if sample_matches:
        match = sample_matches[-1]
        payload = match.group(1)
        clean_output = float(not raw[: match.start()].strip() and not raw[match.end() :].strip())
    else:
        payload = stripped
        clean_output = 0.0

    tagged_values: Dict[str, str] = {}
    for field, pattern in TAGGED_FIELD_RES.items():
        matches = list(pattern.finditer(payload))
        tagged_values[field] = matches[0].group(1).strip() if len(matches) == 1 else ""

    system_section = float(bool(tagged_values["system"]))
    user_section = float(bool(tagged_values["user"]))
    answer_section = float(bool(tagged_values["answer"]))
    answer_json = 0.0
    if tagged_values["answer"]:
        try:
            parsed_answer = json.loads(tagged_values["answer"])
        except json.JSONDecodeError:
            parsed_answer = None
        answer_json = float(normalize_tool_call(parsed_answer) is not None)

    parsed_sample = parse_task_sample(raw)
    if parsed_sample is not None and not all(tagged_values.values()):
        system_section = 1.0
        user_section = 1.0
        answer_section = 1.0
        answer_json = 1.0

    format_progress = min(
        1.0,
        0.15 * envelope
        + 0.20 * system_section
        + 0.20 * user_section
        + 0.15 * answer_section
        + 0.20 * answer_json
        + 0.10 * clean_output,
    )
    return {
        "sample_envelope": envelope,
        "system_section": system_section,
        "user_section": user_section,
        "answer_section": answer_section,
        "answer_json": answer_json,
        "clean_output": clean_output,
        "format_progress": format_progress,
    }


def task_sample_is_valid(text: str) -> bool:
    return parse_task_sample(text) is not None
