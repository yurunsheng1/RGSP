from typing import Dict, List, Optional

from tool_call.prompts import build_questioner_messages as build_tool_questioner_messages


SKILL_GRANULARITY_GUIDANCE = (
    "A skill should be a reusable reference card for a family of "
    "tool-call prediction states. It must identify the trigger pattern, required dialogue "
    "evidence, tool-selection rule, parameter-filling rule, and answer checks. It should not "
    "be merely a broad domain name, a single API name, or a one-off set of exact constants."
)

SKILL_RUBRIC = (
    "A good induced skill must be written as a role-neutral operational rule for a family of tool-call states. "
    "It should specify: (1) Trigger: the situation where the pattern applies; "
    "(2) Required evidence: exact dialogue turns, observations, schema fields, or user constraints "
    "that must be present; (3) Tool rule: how to choose the correct tool over plausible distractors; "
    "(4) Parameter rule: how required parameters should be copied, normalized, derived, or rejected "
    "when missing; (5) Answer checks: concrete checks that verify the answer is a single "
    "valid tool call with the right tool and parameters. The skill should describe a family of "
    "nontrivial dialogue states, not just this exact dialogue."
)

SKILL_SKIP_CRITERIA = (
    "Choose SKIP if the candidate pattern is only a broad domain label, a single tool name, "
    "ordinary schema copying with no real disambiguation, a replacement of names/ids/dates/tokens, "
    "a restatement of the verified answer, or a rule tied to one exact dialogue. Also choose SKIP "
    "if dialogue states from this skill would likely be trivial, ambiguous, underspecified, or "
    "solvable by simply matching one obvious tool name in the user request. Choose SKIP if the "
    "verified tool call itself appears unsupported by the dialogue or observations, uses a tool not "
    "defined in the system, misses required parameters, invents parameter values without evidence, "
    "violates the tool schema, or if you are unsure whether the verified tool call is correct."
)


def build_questioner_messages(
    skill: Dict[str, object],
    *,
    disclosure_level: str | None = None,
) -> List[Dict[str, str]]:
    return build_tool_questioner_messages(skill, disclosure_level=disclosure_level)


def _source_skill_block(source_skill: Optional[Dict[str, object]]) -> str:
    if not source_skill:
        return ""

    lines = ["Optional related skill metadata:"]
    for key in ("id", "name", "description", "example"):
        value = str(source_skill.get(key, "")).strip()
        if value:
            lines.append(f"{key}: {value}")
    return "\n".join(lines) + "\n\n"


def build_skill_induction_messages(
    scenario: str,
    answer: str,
    notes: str = "",
    source_skill: Optional[Dict[str, object]] = None,
) -> List[Dict[str, str]]:
    notes_block = f"Reference reasoning notes:\n{notes}\n\n" if notes else ""
    user = (
        "Given the following tool-call dialogue state and its correct next tool call, decide whether "
        "there is a reusable role-neutral skill card worth recording. "
        "Focus only on the task pattern visible in the dialogue state: what evidence makes the tool "
        "choice correct, how parameters should be copied or normalized, and what checks would make "
        "similar dialogue states valid. "
        "The output must describe the tool-use pattern itself, with no commentary about why this "
        "record exists, who will use the card, or any external context beyond the dialogue and tools.\n\n"
        f"{_source_skill_block(source_skill)}"
        f"Dialogue state:\n{scenario}\n\n"
        f"Correct next tool call:\n{answer}\n\n"
        f"{notes_block}"
        f"Granularity requirement: {SKILL_GRANULARITY_GUIDANCE}\n"
        f"Skill quality rubric: {SKILL_RUBRIC}\n"
        f"Skip criteria: {SKILL_SKIP_CRITERIA}\n"
        "Avoid broad labels such as scheduling, authentication, search, or recommendation. "
        "Avoid overly narrow skills that only describe exact names, ids, dates, or tokens.\n\n"
        "First perform a correctness sanity check on the correct next tool call using only the system, "
        "dialogue history, observations, and tool schemas in the dialogue state. If the tool choice or any "
        "required parameter is unsupported, schema-invalid, ambiguous, or likely wrong, choose SKIP. "
        "Then decide whether this dialogue state is worth turning into a new skill. Choose SKIP if "
        "the answer fails the correctness check, or if the pattern fails the skip criteria or cannot "
        "satisfy the quality rubric. "
        "Choose INDUCE only if the dialogue state reveals a reusable tool-selection or parameter-filling "
        "pattern that is specific enough to guide future dialogue states while still generalizing "
        "beyond this exact dialogue.\n\n"
        "If you choose SKIP, output ONLY this valid JSON object:\n"
        "{\n"
        '  "action": "skip",\n'
        '  "reason": "why this dialogue state is incorrect, unsupported, low-value, too simple, too generic, or too tied to exact constants"\n'
        "}\n\n"
        "If you choose INDUCE, output ONLY this valid JSON object. The final three keys are optional but preferred "
        "when the pattern suggests concrete generation advice, solver-facing guidance, or deterministic validation:\n"
        "{\n"
        '  "action": "induce",\n'
        '  "reason": "why this dialogue state warrants a new reusable skill and represents a nontrivial pattern",\n'
        '  "novelty": "whether this is a refinement, specialization, combination, or new tool-use pattern",\n'
        '  "name": "short but specific tool-use method name",\n'
        '  "description": "2-3 sentence summary of the reusable tool-call pattern",\n'
        '  "reference": "Use these section labels: Trigger, Required evidence, Distractors, Tool rule, Parameter rule, Answer checks",\n'
        '  "generator_hints": "optional short advice for generating diverse new samples from this pattern",\n'
        '  "solver_rules": "optional solver-facing rules with these section labels: Recognition, Evidence to extract, Decision rule, Parameter rule, Final check",\n'
        '  "validator_spec": "optional deterministic checks a validate_sample(sample) implementation should perform"\n'
        "}"
    )
    return [{"role": "user", "content": user}]
