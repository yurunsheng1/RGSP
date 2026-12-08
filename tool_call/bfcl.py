import ast
import json
import math
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .grading import parse_tool_calls


VERSION_PREFIX = "BFCL_v4"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BFCL_REPO_DIR = REPO_ROOT / "benchmarks" / "BFCL"
DEFAULT_BFCL_CATEGORIES = (
    "simple_python",
    "simple_java",
    "simple_javascript",
    "multiple",
    "live_simple",
    "live_multiple",
)

PYTHON_TYPE_MAPPING = {
    "string": str,
    "integer": int,
    "float": float,
    "boolean": bool,
    "array": list,
    "tuple": list,
    "dict": dict,
    "any": str,
}
JAVA_TYPE_CONVERSION = {
    "byte": int,
    "short": int,
    "integer": int,
    "float": float,
    "double": float,
    "long": int,
    "boolean": bool,
    "char": str,
    "Array": list,
    "ArrayList": list,
    "Set": set,
    "HashMap": dict,
    "Hashtable": dict,
    "Queue": list,
    "Stack": list,
    "String": str,
    "any": str,
}
JS_TYPE_CONVERSION = {
    "String": str,
    "integer": int,
    "float": float,
    "Bigint": int,
    "Boolean": bool,
    "dict": dict,
    "array": list,
    "any": str,
}
PYTHON_NESTED_TYPE_CHECK_LIST = {"array", "tuple"}
NESTED_CONVERSION_TYPE_LIST = {"Array", "ArrayList", "array"}


def default_bfcl_repo_dir(path: Optional[str] = None) -> Path:
    if path:
        return Path(path).expanduser()
    env_path = os.getenv("BFCL_REPO_DIR") or os.getenv("BFCL_REPO_PATH")
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_BFCL_REPO_DIR


def _bfcl_data_dir(repo_dir: Optional[str] = None) -> Path:
    return default_bfcl_repo_dir(repo_dir) / "bfcl_eval" / "data"


def _category_paths(category: str, repo_dir: Optional[str] = None) -> Tuple[Path, Path]:
    data_dir = _bfcl_data_dir(repo_dir)
    prompt_path = data_dir / f"{VERSION_PREFIX}_{category}.json"
    answer_path = data_dir / "possible_answer" / f"{VERSION_PREFIX}_{category}.json"
    if not prompt_path.exists() or not answer_path.exists():
        raise FileNotFoundError(
            f"Missing BFCL data files for {category}. Expected {prompt_path} and {answer_path}. "
            "Set BFCL_REPO_DIR if the BFCL checkout is elsewhere."
        )
    return prompt_path, answer_path


def _read_jsonl(path: Path) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _is_java(category: str) -> bool:
    return "java" in category and "javascript" not in category


def _is_javascript(category: str) -> bool:
    return "javascript" in category


def _language_hint(category: str) -> str:
    if _is_java(category):
        return " Note that the provided function is in Java 8 SDK syntax."
    if _is_javascript(category):
        return " Note that the provided function is in JavaScript syntax."
    return " Note that the provided function is in Python 3 syntax."


def _add_language_specific_hint(functions: List[Dict[str, object]], category: str) -> List[Dict[str, object]]:
    functions = deepcopy(functions)
    for function in functions:
        function["description"] = str(function.get("description", "")) + _language_hint(category)
        parameters = function.get("parameters", {})
        if not isinstance(parameters, dict):
            continue
        properties = parameters.get("properties", {})
        if not isinstance(properties, dict):
            continue

        if _is_java(category):
            for value in properties.values():
                if not isinstance(value, dict):
                    continue
                original_type = str(value.get("type", "any"))
                if original_type == "any":
                    value["description"] = str(value.get("description", "")) + (
                        " This parameter can be of any type of Java object in string representation."
                    )
                else:
                    value["description"] = str(value.get("description", "")) + (
                        f" This is Java {original_type} type parameter in string representation."
                    )
                if original_type in {"ArrayList", "Array"}:
                    items = value.get("items")
                    if isinstance(items, dict):
                        value["description"] += (
                            f" The list elements are of type {items.get('type', 'any')}; "
                            "they are not in string representation."
                        )
                    value.pop("items", None)
                value["type"] = "string"

        elif _is_javascript(category):
            for value in properties.values():
                if not isinstance(value, dict):
                    continue
                original_type = str(value.get("type", "any"))
                if original_type == "any":
                    value["description"] = str(value.get("description", "")) + (
                        " This parameter can be of any type of JavaScript object in string representation."
                    )
                else:
                    value["description"] = str(value.get("description", "")) + (
                        f" This is JavaScript {original_type} type parameter in string representation."
                    )
                if original_type == "array":
                    items = value.get("items")
                    if isinstance(items, dict):
                        value["description"] += (
                            f" The list elements are of type {items.get('type', 'any')}; "
                            "they are not in string representation."
                        )
                    value.pop("items", None)
                if original_type == "dict" and isinstance(value.get("properties"), dict):
                    value["description"] += (
                        " The dictionary entries have the following schema; they are not in string representation. "
                        + json.dumps(value["properties"], ensure_ascii=False)
                    )
                    value.pop("properties", None)
                value["type"] = "string"
    return functions


def _format_tool_block(functions: List[Dict[str, object]]) -> str:
    lines = ["**Available Tools**", "In your response, you can use the following tools:"]
    for index, function in enumerate(functions, start=1):
        parameters = function.get("parameters", {})
        properties = {}
        required: List[object] = []
        if isinstance(parameters, dict):
            properties = parameters.get("properties", {})
            if not isinstance(properties, dict):
                properties = {}
            raw_required = parameters.get("required", [])
            if isinstance(raw_required, list):
                required = raw_required
        lines.extend(
            [
                f"{index}. Name: {function.get('name', '')}",
                f"Description: {function.get('description', '')}",
                f"Parameters: {repr(properties)}",
                f"Required Parameters: {repr(required)}",
            ]
        )
    return "\n".join(lines)


def build_solver_style_system(functions: List[Dict[str, object]]) -> str:
    return (
        "You are a helpful multi-turn dialogue assistant capable of leveraging tool calls to solve user tasks "
        "and provide structured chat responses.\n\n"
        f"{_format_tool_block(functions)}\n\n"
        "**Steps for Each Turn**\n"
        "1. **Think:** Recall relevant context and analyze the current user goal.\n"
        "2. **Decide on Tool Usage:** If a tool is needed, specify the tool and its parameters.\n"
        "3. **Respond Appropriately:** If a response is needed, generate one while maintaining consistency across user queries.\n\n"
        "**Output Format**\n"
        "```plaintext\n"
        "<think> Your thoughts and reasoning </think>\n"
        "<tool_call>\n"
        '{"name": "Tool name", "parameters": {"Parameter name": "Parameter content", "... ...": "... ..."}}\n'
        "</tool_call>\n"
        "<response> AI's final response </response>\n"
        "```\n\n"
        "**Important Notes**\n"
        "1. You must always include the `<think>` field to outline your reasoning. "
        "For this task, provide exactly one `<tool_call>` block and do not include a final `<response>`.\n"
        "2. The tool call must be a JSON object with a `name` field and a `parameters` field containing a dictionary. "
        "If no parameters are needed, leave the `parameters` field as an empty dictionary.\n"
        "3. Refer to the dialogue records in the history. Use only values grounded by the user request, "
        "the tool descriptions, or previous observations."
    )


def _question_turn_messages(entry: Dict[str, object]) -> List[Dict[str, str]]:
    question = entry.get("question")
    if not isinstance(question, list) or not question:
        return []
    first_turn = question[0]
    if not isinstance(first_turn, list):
        return []
    messages = []
    for message in first_turn:
        if isinstance(message, dict):
            messages.append(
                {
                    "role": str(message.get("role", "user")),
                    "content": str(message.get("content", "")),
                }
            )
    return messages


def _messages_to_dialogue_history(messages: List[Dict[str, str]]) -> str:
    lines = ["**Dialogue Records History**"]
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        if role == "assistant":
            lines.append(f"<response>{content}</response>")
        elif role == "tool":
            lines.append(f"<obs>{content}</obs>")
        elif role != "system":
            lines.append(f"<user>{content}</user>")
    lines.extend(
        [
            "",
            "<user> Based on our conversation above, please only make one tool call to solve my need.</user>",
            "",
        ]
    )
    return "\n".join(lines)


def build_bfcl_messages(entry: Dict[str, object], functions: List[Dict[str, object]]) -> List[Dict[str, str]]:
    messages = _question_turn_messages(entry)
    extra_system = "\n\n".join(message["content"] for message in messages if message.get("role") == "system").strip()
    system = build_solver_style_system(functions)
    if extra_system:
        system = f"{system}\n\nAdditional system context from the benchmark:\n{extra_system}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": _messages_to_dialogue_history(messages)},
    ]


def _canonical_answer(ground_truth: object) -> List[Dict[str, object]]:
    def choose_value(value: object) -> object:
        if isinstance(value, list):
            chosen: object = ""
            for item in value:
                if item != "":
                    chosen = item
                    break
            return normalize_nested(chosen)
        return normalize_nested(value)

    def normalize_nested(value: object) -> object:
        if isinstance(value, dict):
            return {str(key): choose_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [normalize_nested(item) for item in value]
        return value

    if not isinstance(ground_truth, list):
        return []
    answers = []
    for item in ground_truth:
        if not isinstance(item, dict) or len(item) != 1:
            continue
        name = next(iter(item))
        raw_params = item[name]
        params: Dict[str, object] = {}
        if isinstance(raw_params, dict):
            for param, values in raw_params.items():
                if not isinstance(values, list):
                    values = [values]
                chosen = choose_value(values)
                if chosen == "":
                    continue
                params[str(param)] = chosen
        answers.append({"name": str(name), "parameters": params})
    return answers


def load_bfcl_records(category: str, repo_dir: Optional[str] = None) -> List[Dict[str, object]]:
    if category not in DEFAULT_BFCL_CATEGORIES:
        raise ValueError(f"Unsupported BFCL category for this integration: {category}")

    prompt_path, answer_path = _category_paths(category, repo_dir=repo_dir)
    entries = _read_jsonl(prompt_path)
    answers = {str(item["id"]): item for item in _read_jsonl(answer_path)}
    records: List[Dict[str, object]] = []

    for entry in entries:
        entry_id = str(entry.get("id", ""))
        answer_item = answers.get(entry_id)
        ground_truth = answer_item.get("ground_truth") if isinstance(answer_item, dict) else None
        raw_functions = entry.get("function")
        if not entry_id or ground_truth is None or not isinstance(raw_functions, list):
            continue
        prompt_functions = _add_language_specific_hint(raw_functions, category)
        messages = build_bfcl_messages(entry, prompt_functions)
        records.append(
            {
                "id": entry_id,
                "system": messages[0]["content"],
                "user": messages[1]["content"],
                "answer": _canonical_answer(ground_truth),
                "level": category,
                "bfcl_category": category,
                "bfcl_messages": messages,
                "bfcl_prompt_function": prompt_functions,
                "bfcl_function": deepcopy(raw_functions),
                "bfcl_ground_truth": ground_truth,
            }
        )
    return records


def _strip_code_fence(text: str) -> str:
    stripped = str(text or "").strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _extract_json_calls(text: str) -> Optional[List[Dict[str, Dict[str, object]]]]:
    stripped = _strip_code_fence(text)
    match = re.search(r"\[\s*{.*}\s*\]", stripped, flags=re.DOTALL)
    if match:
        payload_text = match.group(0)
    else:
        object_match = re.search(r"{.*}", stripped, flags=re.DOTALL)
        if not object_match:
            return None
        payload_text = object_match.group(0)
    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError:
        return None
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list):
        return None
    calls = []
    for item in payload:
        if not isinstance(item, dict):
            return None
        if "function" in item or "name" in item:
            name = item.get("function") or item.get("name")
            parameters = item.get("parameters")
            if parameters is None:
                parameters = item.get("arguments", {})
            if not isinstance(name, str) or not isinstance(parameters, dict):
                return None
            calls.append({name: parameters})
            continue
        if len(item) == 1:
            name = next(iter(item))
            parameters = item[name]
            if isinstance(name, str) and isinstance(parameters, dict):
                calls.append({name: parameters})
                continue
        return None
    return calls


def _resolve_ast_value(value: ast.AST) -> object:
    if isinstance(value, ast.Constant):
        if value.value is Ellipsis:
            return "..."
        return value.value
    if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.USub):
        operand = _resolve_ast_value(value.operand)
        return -operand if isinstance(operand, (int, float)) else ast.unparse(value)
    if isinstance(value, ast.List):
        return [_resolve_ast_value(item) for item in value.elts]
    if isinstance(value, ast.Tuple):
        return tuple(_resolve_ast_value(item) for item in value.elts)
    if isinstance(value, ast.Dict):
        return {
            _resolve_ast_value(key): _resolve_ast_value(item)
            for key, item in zip(value.keys, value.values)
        }
    if isinstance(value, ast.Name):
        return value.id
    if isinstance(value, ast.Call):
        if value.keywords:
            return _resolve_ast_call(value)
        return ast.unparse(value)
    if isinstance(value, (ast.BinOp, ast.Subscript, ast.Attribute)):
        return ast.unparse(value)
    raise ValueError(f"Unsupported AST value type: {type(value)!r}")


def _resolve_ast_call(call: ast.Call) -> Dict[str, Dict[str, object]]:
    func_parts = []
    func = call.func
    while isinstance(func, ast.Attribute):
        func_parts.append(func.attr)
        func = func.value
    if isinstance(func, ast.Name):
        func_parts.append(func.id)
    else:
        raise ValueError(f"Unsupported function expression: {ast.dump(call.func)}")
    function_name = ".".join(reversed(func_parts))
    return {function_name: {keyword.arg: _resolve_ast_value(keyword.value) for keyword in call.keywords}}


def _extract_python_calls(text: str) -> Optional[List[Dict[str, Dict[str, object]]]]:
    stripped = _strip_code_fence(text).strip("` \n")
    if not stripped:
        return None
    if not stripped.startswith("["):
        stripped = "[" + stripped
    if not stripped.endswith("]"):
        stripped = stripped + "]"
    try:
        parsed = ast.parse(stripped, mode="eval")
    except SyntaxError:
        return None
    if not isinstance(parsed.body, (ast.List, ast.Tuple)):
        return None
    calls = []
    for elem in parsed.body.elts:
        if not isinstance(elem, ast.Call):
            return None
        calls.append(_resolve_ast_call(elem))
    return calls


def parse_bfcl_response(text: str) -> List[Dict[str, Dict[str, object]]]:
    xml_calls = []
    for call in parse_tool_calls(text):
        name = call.get("name")
        parameters = call.get("parameters", {})
        if isinstance(name, str) and isinstance(parameters, dict):
            xml_calls.append({name: parameters})
    if xml_calls:
        return xml_calls

    for parser in (_extract_python_calls, _extract_json_calls):
        try:
            calls = parser(text)
        except Exception:
            calls = None
        if calls is not None:
            return calls
    return []


def _get_possible_answer_type(possible_answer: List[object]) -> Optional[type]:
    for answer in possible_answer:
        if answer != "":
            return type(answer)
    return None


def _standardize_string(value: str) -> str:
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", value).lower().replace("'", '"')


def _string_checker(model_output: str, possible_answer: List[object]) -> bool:
    standardized = [
        _standardize_string(item)
        for item in possible_answer
        if isinstance(item, str)
    ]
    return _standardize_string(model_output) in standardized


def _list_checker(model_output: object, possible_answer: List[object]) -> bool:
    if isinstance(model_output, tuple):
        model_output = list(model_output)
    if not isinstance(model_output, list):
        return False
    standardized_model = [_standardize_string(item) if isinstance(item, str) else item for item in model_output]
    standardized_answers = []
    for answer in possible_answer:
        if not isinstance(answer, list):
            continue
        standardized_answers.append(
            [_standardize_string(item) if isinstance(item, str) else item for item in answer]
        )
    return standardized_model in standardized_answers


def _dict_checker(model_output: object, possible_answers: List[object]) -> bool:
    if not isinstance(model_output, dict):
        return False
    for possible_answer in possible_answers:
        if possible_answer == "" or not isinstance(possible_answer, dict):
            continue
        failed = False
        for key, value in model_output.items():
            if key not in possible_answer:
                failed = True
                break
            standardize_value = _standardize_string(value) if isinstance(value, str) else value
            expected_values = possible_answer[key]
            if not isinstance(expected_values, list):
                expected_values = [expected_values]
            standardized_expected = [
                _standardize_string(item) if isinstance(item, str) else item
                for item in expected_values
            ]
            if standardize_value not in standardized_expected:
                failed = True
                break
        for key, expected_values in possible_answer.items():
            if not isinstance(expected_values, list):
                expected_values = [expected_values]
            if key not in model_output and "" not in expected_values:
                failed = True
                break
        if not failed:
            return True
    return False


def _list_dict_checker(model_output: object, possible_answers: List[object]) -> bool:
    if not isinstance(model_output, list):
        return False
    for possible_answer in possible_answers:
        if not isinstance(possible_answer, list) or len(model_output) != len(possible_answer):
            continue
        if all(_dict_checker(item, [expected]) for item, expected in zip(model_output, possible_answer)):
            return True
    return False


def _parse_java_boolean(value: str) -> bool:
    return value == "true"


def _parse_java_value(value_str: str) -> object:
    if value_str == "true":
        return True
    if value_str == "false":
        return False
    if value_str.startswith('"') and value_str.endswith('"'):
        return value_str[1:-1]
    if re.match(r"^-?\d+[lL]$", value_str):
        return int(value_str[:-1])
    if re.match(r"^-?\d+(\.\d+)?([eE][+-]?\d+)?[fF]$", value_str):
        return float(re.sub(r"[fF]$", "", value_str))
    try:
        return int(value_str)
    except ValueError:
        try:
            return float(value_str)
        except ValueError:
            return value_str


def _parse_java_array(input_str: str, nested_type: Optional[str] = None) -> object:
    match = re.search(r"new\s+\w+\[\]\s*\{(.*?)\}", input_str)
    if not match:
        return input_str
    elements_str = match.group(1)
    if nested_type:
        return [
            _java_type_converter(item.strip(), nested_type)
            for item in elements_str.split(",")
            if item.strip()
        ]
    return [_parse_java_value(item.strip()) for item in elements_str.split(",") if item.strip()]


def _parse_java_arraylist(input_str: str, nested_type: Optional[str] = None) -> object:
    match_as_list = re.search(r"new\s+ArrayList<\w*>\(Arrays\.asList\((.+?)\)\)", input_str)
    if match_as_list:
        elements = []
        for element_str in match_as_list.group(1).split(","):
            element_str = element_str.strip()
            if nested_type == "char":
                element = element_str[1:-1]
            elif nested_type == "String":
                element = element_str[1:-1]
            else:
                element = _java_type_converter(element_str, nested_type) if nested_type else _parse_java_value(element_str)
            elements.append(element)
        return elements

    match_add = re.search(r"new\s+ArrayList<\w*>\(\)\s*\{\{\s*(.+?)\s*\}\}", input_str, re.DOTALL)
    if match_add:
        elements = []
        for value_str in re.findall(r"add\((.+?)\)", match_add.group(1)):
            value_str = value_str.strip()
            if nested_type == "char":
                value = value_str[1:-1]
            elif nested_type == "String":
                value = value_str[1:-1]
            else:
                value = _java_type_converter(value_str, nested_type) if nested_type else _parse_java_value(value_str)
            elements.append(value)
        return elements

    if re.search(r"new\s+ArrayList<\w*>\(\)", input_str):
        return []
    return input_str


def _parse_java_hashmap(input_str: str) -> object:
    match = re.search(r"new\s+HashMap<.*?>\s*\(\)\s*\{\s*\{?\s*(.*?)\s*\}?\s*\}", input_str, re.DOTALL)
    if match:
        elements: Dict[str, object] = {}
        puts_str = match.group(1)
        for key, value in re.findall(r"put\(\"(.*?)\",\s*(.*?)\)", puts_str):
            elements[key] = _parse_java_value(value.strip())
        return elements
    if re.search(r"new\s+HashMap<.*?>\s*\(\)", input_str):
        return {}
    return input_str


def _java_type_converter(value: object, expected_type: str, nested_type: Optional[str] = None) -> object:
    value = str(value)
    if expected_type in {"byte", "short", "integer"}:
        return int(value) if re.match(r"^-?\d+$", value) else str(value)
    if expected_type == "float":
        return float(re.sub(r"[fF]$", "", value)) if re.match(r"^-?\d+(\.\d+)?([eE][+-]?\d+)?[fF]$", value) else str(value)
    if expected_type == "double":
        return float(value) if re.match(r"^-?\d+(\.\d+)?([eE][+-]?\d+)?$", value) else str(value)
    if expected_type == "long":
        return int(re.sub(r"[lL]$", "", value)) if re.match(r"^-?\d+[lL]$", value) else str(value)
    if expected_type == "boolean":
        return _parse_java_boolean(value) if value in {"true", "false"} else str(value)
    if expected_type == "char":
        return value if re.match(r"^\'.$\'", value) else str(value)
    if expected_type == "ArrayList":
        return _parse_java_arraylist(value, nested_type)
    if expected_type == "Array":
        return _parse_java_array(value, nested_type)
    if expected_type == "HashMap":
        return _parse_java_hashmap(value)
    return str(value)


def _parse_js_value(value_str: str) -> object:
    value_str = value_str.strip()
    if value_str == "true":
        return True
    if value_str == "false":
        return False
    if (value_str.startswith('"') and value_str.endswith('"')) or (value_str.startswith("'") and value_str.endswith("'")):
        return value_str[1:-1]
    try:
        return int(value_str)
    except ValueError:
        try:
            return float(value_str)
        except ValueError:
            return value_str


def _parse_js_collection(code: str, type_str: str, nested_type: Optional[str] = None) -> object:
    code = code.strip()
    if type_str == "array":
        array_2d_pattern = r"\[\s*\[.*?\]\s*(,\s*\[.*?\]\s*)*\]|\bnew\s+Array\(\s*\[.*?\]\s*(,\s*\[.*?\]\s*)*\)"
        array_pattern = r"\[(.*?)\]|\bnew\s+Array\((.*?)\)"
        array_2d_match = re.match(array_2d_pattern, code)
        try:
            if array_2d_match:
                inner_arrays = re.findall(r"\[(.*?)\]", array_2d_match.group(0))
                output = []
                for idx, inner_array_str in enumerate(inner_arrays):
                    inner_array_str = inner_array_str.strip()
                    if idx == 0 and inner_array_str.startswith("["):
                        inner_array_str = inner_array_str[1:]
                    output.append([_parse_js_value(item.strip()) for item in inner_array_str.split(",")])
                return output
            array_match = re.match(array_pattern, code)
            if not array_match:
                return code
            elements_str = (array_match.group(1) if array_match.group(1) is not None else array_match.group(2) or "").strip()
            elements = elements_str.split(",") if elements_str else []
            if nested_type:
                return [
                    _js_type_converter(item.strip(), nested_type, "String")
                    if item.strip().startswith(("'", '"'))
                    else _js_type_converter(item.strip(), nested_type)
                    for item in elements
                ]
            return [_parse_js_value(item.strip()) for item in elements]
        except Exception:
            return code
    if type_str == "dict":
        if code == "{}":
            return {}
        match = re.match(r"\{(.*?)\}", code)
        if not match:
            return code
        try:
            output: Dict[str, object] = {}
            pairs = re.findall(r"([^:]+):\s*(.*?)(?:,\s*(?=[^,]+:)|$)", match.group(1))
            for key, value in pairs:
                clean_key = key.strip().strip("'\"")
                clean_value = value.strip()
                if clean_value.startswith("[") and clean_value.endswith("]"):
                    output[clean_key] = _parse_js_collection(clean_value, "array")
                elif clean_value.startswith("{") and clean_value.endswith("}"):
                    output[clean_key] = _parse_js_collection(clean_value, "dict")
                else:
                    output[clean_key] = _parse_js_value(clean_value.strip("'\""))
            return output
        except Exception:
            return code
    return code


def _js_type_converter(value: object, expected_type: str, nested_type: Optional[str] = None) -> object:
    value = str(value)
    if expected_type == "String":
        if not ((value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'"))):
            return str(value)
        return value[1:-1]
    if expected_type == "integer":
        return int(value) if re.match(r"^-?\d+$", value) else str(value)
    if expected_type == "float":
        return float(value) if re.match(r"^-?\d+(\.\d+)?$", value) else str(value)
    if expected_type == "Bigint":
        return int(value[:-1]) if re.match(r"^-?\d+n$", value) else str(value)
    if expected_type == "Boolean":
        return value == "true" if value in {"true", "false"} else str(value)
    if expected_type in {"dict", "array"}:
        return _parse_js_collection(value, expected_type, nested_type)
    return str(value)


def _type_check(
    value: object,
    possible_answer: List[object],
    expected_type_description: str,
    expected_type_converted: type,
    nested_type_converted: Optional[type],
) -> Tuple[bool, bool]:
    is_variable = False
    possible_answer_type = _get_possible_answer_type(possible_answer)
    if possible_answer_type is not None and possible_answer_type != expected_type_converted:
        is_variable = True

    if type(value) == expected_type_converted:
        if nested_type_converted is None:
            return True, is_variable
        for possible_answer_item in possible_answer:
            if not isinstance(possible_answer_item, list):
                continue
            if all(type(item) == nested_type_converted for item in value):
                return True, is_variable
        return False, is_variable

    if possible_answer_type is not None and type(value) == possible_answer_type:
        return True, True
    return False, is_variable


def _expected_nested_type(param_details: Dict[str, object], param: str, mapping: Dict[str, type]) -> Optional[type]:
    details = param_details.get(param, {})
    if not isinstance(details, dict):
        return None
    items = details.get("items")
    if not isinstance(items, dict):
        return None
    return mapping.get(str(items.get("type", "")))


def _single_function_matches(
    func_description: Dict[str, object],
    model_output: Dict[str, Dict[str, object]],
    possible_answer: Dict[str, Dict[str, List[object]]],
    category: str,
) -> bool:
    if len(model_output) != 1 or len(possible_answer) != 1:
        return False
    func_name = str(func_description.get("name", ""))
    if func_name not in model_output:
        return False

    parameters = func_description.get("parameters", {})
    if not isinstance(parameters, dict):
        return False
    param_details = parameters.get("properties", {})
    if not isinstance(param_details, dict):
        param_details = {}
    required_params = parameters.get("required", [])
    if not isinstance(required_params, list):
        required_params = []

    model_params = model_output[func_name]
    possible_params = next(iter(possible_answer.values()))
    if not isinstance(model_params, dict) or not isinstance(possible_params, dict):
        return False

    for param in required_params:
        possible_values = possible_params.get(param, [])
        if not isinstance(possible_values, list):
            possible_values = [possible_values]
        if param not in model_params and "" not in possible_values:
            return False

    for param, original_value in model_params.items():
        if param not in param_details or param not in possible_params:
            return False
        full_param_details = param_details[param]
        if not isinstance(full_param_details, dict):
            return False
        possible_values = possible_params[param]
        if not isinstance(possible_values, list):
            possible_values = [possible_values]

        expected_type_description = str(full_param_details.get("type", "any"))
        value = original_value
        nested_type_converted = None

        if _is_java(category):
            expected_type_converted = JAVA_TYPE_CONVERSION.get(expected_type_description, str)
            if type(value) != str:
                return False
            nested_type = None
            if expected_type_description in NESTED_CONVERSION_TYPE_LIST:
                items = full_param_details.get("items")
                if isinstance(items, dict):
                    nested_type = str(items.get("type", "any"))
                    nested_type_converted = JAVA_TYPE_CONVERSION.get(nested_type)
            value = _java_type_converter(value, expected_type_description, nested_type)
        elif _is_javascript(category):
            expected_type_converted = JS_TYPE_CONVERSION.get(expected_type_description, str)
            if type(value) != str:
                return False
            nested_type = None
            if expected_type_description in NESTED_CONVERSION_TYPE_LIST:
                items = full_param_details.get("items")
                if isinstance(items, dict):
                    nested_type = str(items.get("type", "any"))
                    nested_type_converted = JS_TYPE_CONVERSION.get(nested_type)
            value = _js_type_converter(value, expected_type_description, nested_type)
        else:
            expected_type_converted = PYTHON_TYPE_MAPPING.get(expected_type_description, str)
            if expected_type_description in PYTHON_NESTED_TYPE_CHECK_LIST:
                nested_type_converted = _expected_nested_type(param_details, param, PYTHON_TYPE_MAPPING)
            if expected_type_description == "tuple" and isinstance(value, tuple):
                value = list(value)
            if expected_type_description == "float" and type(value) == int:
                value = float(value)

        type_valid, is_variable = _type_check(
            value,
            possible_values,
            expected_type_description,
            expected_type_converted,
            nested_type_converted,
        )
        if not type_valid:
            return False

        if not is_variable:
            if expected_type_converted == dict:
                if not _dict_checker(value, possible_values):
                    return False
                continue
            if expected_type_converted == list and nested_type_converted == dict:
                if not _list_dict_checker(value, possible_values):
                    return False
                continue
            if expected_type_converted == str:
                if not _string_checker(value, possible_values):
                    return False
                continue
            if expected_type_converted == list:
                if not _list_checker(value, possible_values):
                    return False
                continue

        if expected_type_description == "float":
            numeric_values = [
                float(item)
                for item in possible_values
                if isinstance(item, (int, float)) and not isinstance(item, bool)
            ]
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if any(math.isclose(float(value), expected, rel_tol=1e-9, abs_tol=1e-12) for expected in numeric_values):
                    continue
        if value not in possible_values:
            return False

    for param, possible_values in possible_params.items():
        if not isinstance(possible_values, list):
            possible_values = [possible_values]
        if param not in model_params and "" not in possible_values:
            return False
    return True


def _find_function(functions: List[Dict[str, object]], name: str) -> Optional[Dict[str, object]]:
    for function in functions:
        if function.get("name") == name:
            return function
    return None


def score_bfcl_response(response: str, record: Dict[str, object]) -> int:
    predicted_calls = parse_bfcl_response(response)
    ground_truth = record.get("bfcl_ground_truth", record.get("answer"))
    functions = record.get("bfcl_function", [])
    category = str(record.get("bfcl_category", record.get("level", "")))
    if not isinstance(ground_truth, list) or not isinstance(functions, list):
        return 0
    if len(predicted_calls) != len(ground_truth):
        return 0
    if len(ground_truth) != 1:
        return 0

    expected_name = next(iter(ground_truth[0])) if isinstance(ground_truth[0], dict) and ground_truth[0] else ""
    function = _find_function(functions, str(expected_name))
    if function is None:
        return 0
    return 1 if _single_function_matches(function, predicted_calls[0], ground_truth[0], category) else 0
