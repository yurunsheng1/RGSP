import json
import os
from pathlib import Path
from typing import Dict, List, Optional

from skill_library.disclosure import format_skill_block
from skill_library.package_library import load_solver_rules_for_skill_id, package_root_for_library


_DEFAULT_TOOL_CALL_PACKAGE_ROOT = Path(__file__).resolve().parent / "packages"


def default_solver_system_prompt() -> str:
    return (
        "You are a helpful multi-turn dialogue assistant capable of selecting the next tool call. "
        "Read the available tools and dialogue history, then output exactly one tool call when a tool is needed. "
        "The tool call must be inside <tool_call>...</tool_call> tags."
    )


def _questioner_prompt_parts(skill: Optional[Dict[str, object]], disclosure_level: Optional[str]) -> Dict[str, str]:
    skill_text = format_skill_block(skill, disclosure_level=disclosure_level)
    skill_example_guidance = (
        "Treat any examples in the skill card as pattern descriptions, not as values to copy. "
        if skill
        else ""
    )
    tool_dialog_style_guidance = (
        "Match the target tool-use dialogue style as closely as possible. "
        "Write the system field like a realistic task prompt: a short assistant intro, an Available Tools section, "
        "compact parameter schemas, and brief turn instructions. "
        "Write the user field like a dialogue history, using `**Dialogue Records History**` and turn markers such as "
        "`<user>`, `<response>`, and, when needed, `<tool_call>` / `<obs>` blocks. "
        "Use either one-turn or multi-turn states. For one-turn states, include exactly one substantive user task turn "
        "before the required final one-tool-call request; do not add artificial assistant replies or observations. "
        "For multi-turn states, prefer 2-4 turns only when the task is naturally multi-step. "
        "Vary across realistic domains such as scheduling, account management, finance, health, search, reminders, "
        "messaging, developer tools, maps, weather, travel, media, commerce, and productivity. "
    )
    next_step_guidance = (
        "If the dialogue describes a longer workflow, the answer must be the immediate next tool call in that workflow, "
        "not the final end-state action."
    )
    task_spec = (
        "Create fresh synthetic names, ids, tokens, credentials, emails, dates, coordinates, salaries, and other constants for each sample.\n\n"
        "Your generated sample must contain:\n"
        "1. system: a complete assistant instruction including available tools, parameter schemas, and the exact solver output contract below.\n"
        "2. user: a dialogue history ending with the exact final request 'Based on our conversation above, please only make one tool call to solve my need.'\n"
        "3. answer: the single correct next tool call as an object with name and parameters.\n\n"
        "The generated system field must tell the solver to think through the tool choice and parameters first, "
        "then finish with exactly one tool call in this format:\n"
        '<tool_call>{"name": "ToolName", "parameters": {...}}</tool_call>\n'
        "The final answer must be exactly this tagged tool-call form, with no extra text after the closing </tool_call> tag.\n\n"
        "Use realistic tool names and parameter values. Include distractor tools when useful. "
        "Dates, times, ids, tokens, emails, coordinates, numeric values, and parameter strings must be internally consistent and explicitly grounded. "
        "Every nontrivial answer parameter value must appear in the generated system, user dialogue, or prior observation; "
        "if a value is normalized, include the normalized value in the dialogue or observation too. "
        "Do not infer hidden emails, ids, confidence scores, default distances, or optional parameters. "
        "Only include optional parameters in the answer when the tool schema and dialogue make the exact value necessary and unambiguous. "
        "If the task depends on a previous observation, include the prior <tool_call> and <obs> in the dialogue history.\n\n"
        "Output exactly one valid JSON object wrapped in <sample> tags and nothing else. "
        "Use ordinary double-quoted JSON strings: escape every newline inside system/user as \\n, "
        "escape embedded double quotes, quote every date/time scalar, and do not use backticks, Markdown fences, "
        "comments, or trailing text inside the sample envelope.\n"
        "<sample>\n"
        "{\n"
        '  "system": "...",\n'
        '  "user": "...",\n'
        '  "answer": {"name": "ToolName", "parameters": {"param": "value"}}\n'
        "}\n"
        "</sample>"
    )
    return {
        "skill_text": skill_text,
        "skill_example_guidance": skill_example_guidance,
        "tool_dialog_style_guidance": tool_dialog_style_guidance,
        "next_step_guidance": next_step_guidance,
        "task_spec": task_spec,
    }


def build_questioner_messages(
    skill: Optional[Dict[str, object]] = None,
    *,
    disclosure_level: Optional[str] = None,
) -> List[Dict[str, str]]:
    parts = _questioner_prompt_parts(skill, disclosure_level)
    system = (
        "You generate training samples for a tool-call prediction task.\n"
        "Each sample must describe a realistic tool-use dialogue state where the assistant must make exactly one next tool call. "
        "The sample must be solvable from the provided tool descriptions and dialogue history without executing any tool.\n\n"
        f"{parts['skill_text']}"
        f"{parts['skill_example_guidance']}"
        f"{parts['tool_dialog_style_guidance']}"
        f"{parts['next_step_guidance']}\n\n"
        f"{parts['task_spec']}"
    )
    user = "Generate one new tool-call prediction sample now."
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _candidate_solver_package_roots(
    *,
    package_root: Optional[str] = None,
    library_path: Optional[str] = None,
) -> List[str]:
    roots: List[str] = []

    def add(path: object) -> None:
        text = str(path or "").strip()
        if text and text not in roots:
            roots.append(text)

    add(package_root)
    add(os.getenv("SKILL_SP_PACKAGE_LIBRARY_PATH"))
    if library_path:
        add(package_root_for_library(library_path))
    add(package_root_for_library(None))
    add(_DEFAULT_TOOL_CALL_PACKAGE_ROOT)
    return roots


def _load_oracle_solver_skill(
    source_item: Dict[str, object],
    *,
    package_root: Optional[str] = None,
    library_path: Optional[str] = None,
) -> Dict[str, object]:
    skill_id = str(source_item.get("skill_id") or "").strip()
    if not skill_id:
        return {}
    for root in _candidate_solver_package_roots(package_root=package_root, library_path=library_path):
        guidance = load_solver_rules_for_skill_id(skill_id, root)
        if guidance:
            return guidance
    return {}


def build_skill_guided_solver_system(
    base_system: str,
    source_item: Dict[str, object],
    *,
    package_root: Optional[str] = None,
    library_path: Optional[str] = None,
) -> str:
    oracle_skill = _load_oracle_solver_skill(
        source_item,
        package_root=package_root,
        library_path=library_path,
    )
    if oracle_skill:
        return (
            f"{base_system}\n\n"
            "Oracle solver skill selected from this sample's skill_id. "
            "Use it as procedural guidance for the current dialogue only. "
            "Extract tool names and parameter values from the current system, dialogue history, and observations; "
            "do not copy literal values from the skill text.\n\n"
            f"Skill id: {oracle_skill.get('skill_id', '')}\n"
            f"Skill name: {oracle_skill.get('skill_name', '')}\n"
            f"Description: {oracle_skill.get('skill_description', '')}\n\n"
            f"Solver rules:\n{oracle_skill.get('solver_rules', '')}"
        )

    skill_fields = {
        "skill_id": source_item.get("skill_id"),
        "skill_name": source_item.get("skill_name"),
        "skill_description": source_item.get("skill_description"),
        "skill_reference": source_item.get("skill_reference"),
    }
    if not any(value for value in skill_fields.values()):
        return base_system

    guidance = {
        key: value for key, value in skill_fields.items() if value not in ("", None)
    }
    return (
        f"{base_system}\n\n"
        "You may use the following tool-use pattern guidance to interpret the current dialogue state. "
        "Solve only the current dialogue; do not copy values from the guidance.\n"
        f"{json.dumps(guidance, ensure_ascii=False, indent=2)}"
    )
