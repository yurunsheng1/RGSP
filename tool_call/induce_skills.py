import argparse
import json
import os
import random
import re
from typing import Dict, List

from utils.vllm_utils import gemma4_vllm_compat_kwargs, llm_context_kwargs, shutdown_vllm_model, trust_remote_code_enabled
from skill_library.library import append_skill_if_new, ensure_skill_library, is_granular_skill, parse_induced_skill_payload

from .skill_prompts import build_skill_induction_messages


REQUIRED_REFERENCE_SECTIONS = (
    "Trigger",
    "Required evidence",
    "Tool rule",
    "Parameter rule",
    "Answer checks",
)
REQUIRED_SOLVER_RULE_SECTIONS = (
    "Recognition",
    "Evidence to extract",
    "Decision rule",
    "Parameter rule",
    "Final check",
)


def _to_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _signal_score_from_p_hat(p_hat: float) -> float:
    return max(0.0, 1.0 - 2.0 * abs(p_hat - 0.5))


def _missing_section_labels(text: object, labels: tuple[str, ...]) -> List[str]:
    value = str(text or "")
    missing = []
    for label in labels:
        pattern = rf"(?im)^\s*(?:#+\s*)?(?:[-*]\s*)?{re.escape(label)}\s*:"
        if re.search(pattern, value) is None:
            missing.append(label)
    return missing


def _section_text(value: object) -> str:
    if not isinstance(value, dict):
        return str(value or "").strip()

    lines = []
    for key, item in value.items():
        label = str(key).strip()
        if not label:
            continue
        if isinstance(item, (dict, list)):
            body = json.dumps(item, ensure_ascii=False, sort_keys=True)
        else:
            body = str(item).strip()
        lines.append(f"{label}: {body}")
    return "\n\n".join(lines).strip()


def _fallback_solver_rules(name: str, description: str, reference: str) -> str:
    return (
        "Recognition:\n"
        f"- Use this solver skill when the current dialogue matches this pattern: {description.strip()}\n\n"
        "Evidence to extract:\n"
        "- Extract only values grounded in the current system prompt, dialogue history, and prior observations.\n"
        "- Use the package rules below to identify required evidence and reject unsupported values.\n\n"
        "Decision rule:\n"
        "- Choose the next tool according to the Tool rule in the package rules below.\n"
        "- Do not complete a later workflow step when the pattern requires an immediate intermediate tool call.\n\n"
        "Parameter rule:\n"
        "- Fill parameters from explicit dialogue or observation evidence only.\n"
        "- Apply the normalization and missing-value rules stated in the package rules below.\n\n"
        "Final check:\n"
        "- Return exactly one tool call.\n"
        "- Verify the selected tool and every required parameter against the Answer checks in the package rules.\n\n"
        "Package rules:\n"
        f"{reference.strip()}"
    )


def _prepare_induced_skill_payload(parsed: Dict[str, object]) -> tuple[Dict[str, object] | None, str]:
    reference = _section_text(parsed.get("reference", ""))
    missing_reference = _missing_section_labels(reference, REQUIRED_REFERENCE_SECTIONS)
    if missing_reference:
        return None, "reference_missing_sections:" + ",".join(missing_reference)

    prepared = dict(parsed)
    prepared["reference"] = reference
    solver_rules = _section_text(prepared.get("solver_rules", ""))
    if solver_rules:
        missing_solver = _missing_section_labels(solver_rules, REQUIRED_SOLVER_RULE_SECTIONS)
        if missing_solver:
            return None, "solver_rules_missing_sections:" + ",".join(missing_solver)
        prepared["solver_rules"] = solver_rules
    else:
        prepared["solver_rules"] = _fallback_solver_rules(
            str(prepared.get("name", "")).strip(),
            str(prepared.get("description", "")).strip(),
            reference,
        )
    return prepared, ""


def _selected_notes_from_record(record: Dict[str, object]) -> str:
    reference_notes = str(record.get("reference_notes") or "").strip()
    verified_solver_notes = str(record.get("verified_solver_notes") or record.get("solver_notes") or "").strip()
    fallback_notes = str(record.get("example_notes") or record.get("skill_example_notes") or "").strip()

    if reference_notes:
        return reference_notes
    if verified_solver_notes:
        return verified_solver_notes
    return fallback_notes


def _source_skill_from_record(record: Dict[str, object]) -> Dict[str, object]:
    source_skill = {
        "id": record.get("skill_id"),
        "name": record.get("skill_name"),
        "description": record.get("skill_description"),
        "example": record.get("skill_example"),
        "added_iteration": record.get("skill_added_iteration"),
    }
    return {key: value for key, value in source_skill.items() if value not in ("", None)}


def _load_verified_samples(path: str) -> List[Dict[str, object]]:
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)

    samples = []
    for record in records:
        if record.get("system") and record.get("user"):
            scenario = (
                "System prompt:\n"
                f"{record['system']}\n\n"
                "Dialogue history:\n"
                f"{record['user']}"
            )
        else:
            scenario = record.get("scenario") or record.get("question")
        answer = record.get("reference_answer") or record.get("answer")
        notes = _selected_notes_from_record(record)
        if scenario and answer:
            answer_text = json.dumps(answer, ensure_ascii=False, sort_keys=True) if isinstance(answer, (dict, list)) else str(answer)
            p_hat = _to_float(record.get("p_hat", record.get("score")), default=0.0)
            sample = {
                "scenario": str(scenario),
                "answer": answer_text,
                "notes": str(notes).strip(),
                "p_hat": p_hat,
                "signal_score": _signal_score_from_p_hat(p_hat),
            }
            source_skill = _source_skill_from_record(record)
            if source_skill:
                sample["source_skill"] = source_skill
            samples.append(sample)
    return samples


def _example_notes_from_verified_sample(sample: Dict[str, object]) -> str:
    tool_name, parameter_keys = _extract_tool_call_shape(sample.get("answer"))
    if tool_name:
        if parameter_keys:
            parameter_text = ", ".join(parameter_keys[:8])
            if len(parameter_keys) > 8:
                parameter_text += ", ..."
            answer_note = f"Answer shape: {tool_name} with parameters {parameter_text}."
        else:
            answer_note = f"Answer shape: {tool_name} with arguments grounded in the dialogue."
    else:
        answer_note = "Answer shape: exactly one immediate tool call matching the skill rules."

    guidance = "Use fresh synthetic values; do not reuse literal values from the source sample."
    return f"{answer_note}\n\n{guidance}"


def _compact_text(value: object, max_chars: int) -> str:
    text = " ".join(str(value or "").split())
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def _extract_tool_call_shape(value: object) -> tuple[str, List[str]]:
    if isinstance(value, str):
        try:
            return _extract_tool_call_shape(json.loads(value))
        except json.JSONDecodeError:
            return "", []
    if not isinstance(value, dict):
        return "", []

    name = str(value.get("name") or "").strip()
    parameters = value.get("parameters")
    if name:
        keys = sorted(str(key) for key in parameters) if isinstance(parameters, dict) else []
        return name, keys

    for nested_key in ("answer", "tool_call", "reference_answer"):
        nested = value.get(nested_key)
        if isinstance(nested, (dict, str)):
            nested_name, nested_keys = _extract_tool_call_shape(nested)
            if nested_name:
                return nested_name, nested_keys
    return "", []


def _questioner_facing_example(description: object, answer: object) -> str:
    description_text = _compact_text(description, 320)
    tool_name, parameter_keys = _extract_tool_call_shape(answer)
    if tool_name:
        if parameter_keys:
            parameter_text = ", ".join(parameter_keys[:8])
            if len(parameter_keys) > 8:
                parameter_text += ", ..."
            answer_summary = (
                f"The correct next tool is {tool_name} with parameters such as {parameter_text}, "
                "all grounded in the current dialogue or observations."
            )
        else:
            answer_summary = f"The correct next tool is {tool_name}, with arguments grounded in the current dialogue or observations."
    else:
        answer_summary = "The correct answer is exactly one immediate tool call matching the skill rules."
    return (
        "Typical dialogue: a fresh synthetic tool-call state matching this skill pattern: "
        f"{description_text}. Include the required tool schema, dialogue evidence, and any prior observations needed by the rules. "
        "End with the standard final request for exactly one immediate next tool call. "
        f"{answer_summary} Do not reuse literal names, ids, credentials, dates, or other values from the source sample."
    )


def _apply_chat_template(tokenizer, messages):
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            add_special_tokens=True,
        )
    return "\n".join(f"{message['role']}: {message['content']}" for message in messages)


def _write_report(report: List[Dict[str, object]], output_report: str | None) -> None:
    if not output_report:
        return

    os.makedirs(os.path.dirname(os.path.abspath(output_report)), exist_ok=True)
    with open(output_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Induce new tool-call skills from verified samples.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--input", type=str, required=True, help="JSON file with verified samples.")
    parser.add_argument("--skill_library_path", type=str, default=None)
    parser.add_argument("--iteration", type=int, required=True, help="Iteration recorded for newly added skills.")
    parser.add_argument("--max_samples", type=int, default=0, help="Maximum verified samples to try; <=0 means all.")
    parser.add_argument("--candidate_batch_size", type=int, default=50)
    parser.add_argument("--min_new_skills", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=int(
            os.getenv(
                "SKILL_SP_INDUCTION_MAX_TOKENS",
                os.getenv("SKILL_SP_GENERATE_MAX_TOKENS", "16384"),
            )
        ),
    )
    parser.add_argument("--duplicate_threshold", type=float, default=0.33)
    parser.add_argument("--output_report", type=str, default=None)
    args = parser.parse_args()

    library_path = ensure_skill_library(args.skill_library_path)
    samples = _load_verified_samples(args.input)
    rng = random.Random(args.seed)
    rng.shuffle(samples)
    samples.sort(key=lambda sample: float(sample.get("signal_score", 0.0)), reverse=True)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]

    if not samples:
        message = f"No verified samples found in {args.input}; skill library unchanged."
        print(message)
        return

    import vllm
    from transformers import AutoTokenizer

    trust_remote_code = trust_remote_code_enabled()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trust_remote_code)
    model = vllm.LLM(
        model=args.model,
        tokenizer=args.model,
        seed=args.seed,
        trust_remote_code=trust_remote_code,
        **llm_context_kwargs(require_enable_env=True),
        **gemma4_vllm_compat_kwargs(args.model),
    )
    sampling_params = vllm.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        n=1,
        stop_token_ids=[tokenizer.eos_token_id],
    )

    report = []
    added_count = 0
    attempted_count = 0
    target_new_skills = max(0, args.min_new_skills)
    batch_size = max(1, args.candidate_batch_size)

    for start in range(0, len(samples), batch_size):
        batch_samples = samples[start : start + batch_size]
        prompts = [
            _apply_chat_template(
                tokenizer,
                build_skill_induction_messages(
                    sample["scenario"],
                    sample["answer"],
                    sample.get("notes", ""),
                    source_skill=sample.get("source_skill"),
                ),
            )
            for sample in batch_samples
        ]
        responses = model.generate(prompts, sampling_params=sampling_params, use_tqdm=True)

        for sample, response in zip(batch_samples, responses):
            attempted_count += 1
            text = response.outputs[0].text if response.outputs else ""
            parsed = parse_induced_skill_payload(text)
            if parsed is None:
                report.append({"status": "parse_failed", "raw": text, **sample})
                continue

            if parsed.get("action") == "skip":
                report.append(
                    {
                        "status": "skipped",
                        "reason": parsed["reason"],
                        "raw": text,
                        **sample,
                    }
                )
                continue

            prepared, rejection_reason = _prepare_induced_skill_payload(parsed)
            if prepared is None:
                report.append(
                    {
                        "status": "content_rejected",
                        "reason": rejection_reason,
                        "raw": text,
                        **sample,
                    }
                )
                continue
            parsed = prepared

            name = parsed["name"]
            description = parsed["description"]
            reference = parsed["reference"]
            induction_reason = parsed["reason"]
            induction_novelty = parsed["novelty"]
            example = _questioner_facing_example(description, sample["answer"])
            example_notes = _example_notes_from_verified_sample(sample)
            if not is_granular_skill(name, description):
                report.append(
                    {
                        "status": "granularity_rejected",
                        "name": name,
                        "description": description,
                        "reason": induction_reason,
                        "novelty": induction_novelty,
                        **sample,
                    }
                )
                continue

            source_skill = sample.get("source_skill") or {}
            extra_fields = {
                "source": "skill_induction",
                "example_notes": example_notes,
                "induction_reason": induction_reason,
                "induction_novelty": induction_novelty,
            }
            for optional_key in ("generator_hints", "validator_spec", "solver_rules"):
                if parsed.get(optional_key):
                    extra_fields[optional_key] = parsed[optional_key]
            for source_key, target_key in (
                ("id", "source_skill_id"),
                ("name", "source_skill_name"),
                ("description", "source_skill_description"),
                ("example", "source_skill_example"),
                ("added_iteration", "source_skill_added_iteration"),
            ):
                if source_key in source_skill:
                    extra_fields[target_key] = source_skill[source_key]

            try:
                added, skill, duplicate_score = append_skill_if_new(
                    name=name,
                    description=description,
                    example=example,
                    added_iteration=args.iteration,
                    path=library_path,
                    threshold=args.duplicate_threshold,
                    reference=reference,
                    extra_fields=extra_fields,
                )
            except Exception as exc:
                report.append(
                    {
                        "status": "write_failed",
                        "name": name,
                        "description": description,
                        "reason": str(exc),
                        "novelty": induction_novelty,
                        **sample,
                    }
                )
                continue
            if added:
                added_count += 1
            report.append(
                {
                    "status": "added" if added else "duplicate",
                    "skill": skill,
                    "duplicate_score": duplicate_score,
                    "reason": induction_reason,
                    "novelty": induction_novelty,
                    **sample,
                }
            )

            if target_new_skills and added_count >= target_new_skills:
                break

        if target_new_skills and added_count >= target_new_skills:
            break

    _write_report(report, args.output_report)

    if target_new_skills and added_count < target_new_skills:
        print(
            "Skill induction finished below the requested new-skill target: "
            f"added {added_count}, required {target_new_skills}, "
            f"attempted {attempted_count}/{len(samples)} verified samples."
        )

    print(
        f"Skill induction complete: added {added_count} new skills to {library_path} "
        f"after attempting {attempted_count}/{len(samples)} verified samples."
    )
    shutdown_vllm_model(model)


if __name__ == "__main__":
    main()
