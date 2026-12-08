import json
from typing import Dict, List, Mapping, Sequence


def _json_block(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)


def build_refinement_proposer_messages(packet: Mapping[str, object]) -> List[Dict[str, str]]:
    user = (
        "You are reviewing and, when justified, refining one reusable tool-call skill package. "
        "Use the available evidence directly; do not invent or require a fixed failure taxonomy. "
        "The negative cases include raw filtered-out or failed samples with their original solver, validator, "
        "contract, and filter signals. Treat filter_reason and signals as context, not as predefined labels. "
        "A package may have no examples from the current iteration; in that case, inspect it for clear internal "
        "inconsistencies or missing executable support and otherwise choose keep.\n\n"
        "Goal: identify package-level weaknesses and propose reasonable, generalizable improvements. "
        "The package serves both the questioner and the solver/filter side. Questioner-facing files include "
        "SKILL.md, rules.md, generator_hints.md, and examples.jsonl. Solver/filter-facing files include "
        "solver_rules.md, validator_spec.md, and validator.py. Files listed under read_only_context_files expose "
        "existing schemas and promotion tests; use them as constraints but do not propose edits to them.\n\n"
        "Constraints:\n"
        "- Do not mention external benchmark names, test-set names, or evaluation-suite names.\n"
        "- Preserve positive anchors unless there is strong evidence that an anchor is invalid.\n"
        "- Prefer recurring package-level issues over one-sample rewrites.\n"
        "- Keep proposed changes coherent across the package files.\n\n"
        "If the packet's truncation.truncated field is true, treat the affected fields as incomplete context. "
        "Do not invent missing file content; either propose a targeted change that is still justified by visible "
        "evidence, or choose keep.\n\n"
        "Output ONLY a JSON object with this schema:\n"
        "{\n"
        '  "action": "keep" | "update",\n'
        '  "package_weakness": "concrete weakness or missing coverage, or why no update is needed",\n'
        '  "motivating_evidence": ["negative evidence ids or short references"],\n'
        '  "positive_anchors_to_preserve": ["positive anchor ids or short references"],\n'
        '  "recommended_updates": [{"path": "rules.md", "change": "specific package-level change"}],\n'
        '  "probe_ideas": [{"name": "short probe name", "sample": {"system": "...", "user": "...", "answer": "..."} }],\n'
        '  "overfit_risks": ["sample-specific change to avoid"]\n'
        "}\n\n"
        "Refinement evidence packet:\n"
        f"{_json_block(packet)}"
    )
    return [{"role": "user", "content": user}]


def build_refinement_synthesis_messages(
    *,
    skill_id: str,
    package_snapshot: Mapping[str, str],
    positive_anchors: Sequence[Mapping[str, object]],
    proposer_outputs: Sequence[Mapping[str, object]],
) -> List[Dict[str, str]]:
    payload = {
        "skill_id": skill_id,
        "package_snapshot": package_snapshot,
        "positive_anchors": list(positive_anchors),
        "proposer_outputs": list(proposer_outputs),
    }
    user = (
        "Synthesize multiple independent refinement proposals for one tool-call skill package. "
        "Choose one coherent final proposal. It may update questioner-facing files, solver/filter-facing files, "
        "or both. Prefer recurring package-level issues and generalizable fixes, and reject sample-specific "
        "overfitting. If the proposals do not justify a package update, choose keep.\n\n"
        "Constraints:\n"
        "- Do not mention external benchmark names, test-set names, or evaluation-suite names.\n"
        "- A final update must provide full replacement content for each changed file.\n"
        "- A final update must include at least one local probe sample that should pass the package sample "
        "validation contract (`validator.py` or `checker.py::validate_sample`).\n"
        "- Preserve the skill id and package metadata unless the package snapshot is already invalid.\n\n"
        "If any proposer relied on a truncated packet, use only visible evidence and the full package snapshot below "
        "for final file content. Reject proposals that appear to invent hidden truncated content.\n\n"
        "Output ONLY a JSON object with this schema:\n"
        "{\n"
        '  "action": "keep" | "update",\n'
        '  "package_weakness": "concrete weakness being fixed, or why no update is needed",\n'
        '  "motivating_evidence": ["evidence references used"],\n'
        '  "positive_anchors_preserved": ["anchor references preserved"],\n'
        '  "updates": [{"path": "rules.md", "content": "full replacement file content"}],\n'
        '  "probes": [{"name": "short probe name", "sample": {"system": "...", "user": "...", "answer": "..."}, "expected_validator_valid": true}]\n'
        "}\n\n"
        "Synthesis input:\n"
        f"{_json_block(payload)}"
    )
    return [{"role": "user", "content": user}]
