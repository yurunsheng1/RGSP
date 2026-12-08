import argparse
import copy
import importlib.util
import json
import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from utils.vllm_utils import gemma4_vllm_compat_kwargs, llm_context_kwargs, shutdown_vllm_model, trust_remote_code_enabled
from skill_library.library import load_skill_library
from skill_library.package_library import (
    load_package_library,
    load_skill_package,
    package_dir_for_skill,
    package_root_for_library,
    run_skill_validator,
)

from .refinement_evidence import evidence_sample_for_validator, load_refinement_evidence
from .refinement_prompts import build_refinement_proposer_messages, build_refinement_synthesis_messages


QUESTIONER_FACING_FILES = {"SKILL.md", "rules.md", "generator_hints.md", "examples.jsonl"}
SOLVER_FILTER_FACING_FILES = {"solver_rules.md", "validator_spec.md", "validator.py"}
ALLOWED_UPDATE_FILES = QUESTIONER_FACING_FILES | SOLVER_FILTER_FACING_FILES
READ_ONLY_CONTEXT_FILES = {"checker.py", "sample_schema.json", "tests.jsonl", "stats.json"}
DEFAULT_CONTEXT_WINDOW_TOKENS = 262144
DEFAULT_PACKETS_PER_SKILL = 4
DEFAULT_POSITIVE_ANCHORS_PER_PACKET = 8
DEFAULT_NEGATIVE_CASES_PER_PACKET = 16
DEFAULT_CONTEXT_MAX_RECORDS = 32
DEFAULT_MAX_STRING_CHARS = 12000
DEFAULT_MAX_PROMPT_TOKENS = 65536
DEFAULT_MAX_OUTPUT_TOKENS = 16384
FORBIDDEN_LEAKAGE_TERMS = (
    "bfcl",
    "berkeley function calling",
    "api-bank",
    "api bank",
    "benchmark",
    "test set",
    "evaluation set",
    "evaluation suite",
)


def _strip_code_fence(text: str) -> str:
    stripped = str(text or "").strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def parse_json_payload(text: str) -> Optional[Dict[str, object]]:
    payload = _strip_code_fence(text)
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        start = payload.find("{")
        end = payload.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            data = json.loads(payload[start : end + 1])
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


def _write_json(path: str, payload: object) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(text.rstrip() + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def _truncate_with_report(
    value: object,
    max_string_chars: int,
    *,
    path: str,
) -> Tuple[object, List[Dict[str, object]]]:
    if isinstance(value, str):
        if max_string_chars > 0 and len(value) > max_string_chars:
            return (
                value[:max_string_chars] + f"...<truncated {len(value) - max_string_chars} chars>",
                [
                    {
                        "path": path,
                        "original_chars": len(value),
                        "kept_chars": max_string_chars,
                    }
                ],
            )
        return value, []
    if isinstance(value, list):
        output = []
        reports: List[Dict[str, object]] = []
        for index, item in enumerate(value):
            truncated_item, item_reports = _truncate_with_report(
                item,
                max_string_chars,
                path=f"{path}[{index}]",
            )
            output.append(truncated_item)
            reports.extend(item_reports)
        return output, reports
    if isinstance(value, dict):
        output = {}
        reports: List[Dict[str, object]] = []
        for key, item in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            truncated_item, item_reports = _truncate_with_report(
                item,
                max_string_chars,
                path=child_path,
            )
            output[str(key)] = truncated_item
            reports.extend(item_reports)
        return output, reports
    return value, []


def _truncate_value(value: object, max_string_chars: int) -> object:
    truncated, _ = _truncate_with_report(value, max_string_chars, path="")
    return truncated


def _package_snapshot(package_dir: Path) -> Dict[str, str]:
    snapshot: Dict[str, str] = {}
    for filename in sorted(ALLOWED_UPDATE_FILES | READ_ONLY_CONTEXT_FILES):
        path = package_dir / filename
        if path.exists() and path.is_file():
            snapshot[filename] = path.read_text(encoding="utf-8")
    return snapshot


def _group_by_skill(records: Iterable[Mapping[str, object]]) -> Dict[str, List[Mapping[str, object]]]:
    grouped: Dict[str, List[Mapping[str, object]]] = {}
    for record in records:
        skill_id = str(record.get("skill_id") or "").strip()
        if not skill_id:
            continue
        grouped.setdefault(skill_id, []).append(record)
    return grouped


def load_refinement_skills(package_root: str, skill_library_path: str = "") -> List[Dict[str, object]]:
    package_skills = load_package_library(package_root, load_level="full")
    if not skill_library_path:
        return package_skills
    active_skills = load_skill_library(skill_library_path, create=False)
    active_ids = {str(skill.get("id") or "").strip() for skill in active_skills}
    return [skill for skill in package_skills if str(skill.get("id") or "").strip() in active_ids]


def _evidence_item(
    prefix: str,
    index: int,
    evidence: Mapping[str, object],
    max_string_chars: int,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    item = {
        "id": f"{prefix}_{index:03d}",
        "stage": evidence.get("stage", ""),
        "filter_reason": evidence.get("filter_reason", ""),
        "record_key": evidence.get("record_key", ""),
    }
    sample, sample_reports = _truncate_with_report(
        evidence.get("sample", {}),
        max_string_chars,
        path=f"{prefix}_{index:03d}.sample",
    )
    signals, signal_reports = _truncate_with_report(
        evidence.get("signals", {}),
        max_string_chars,
        path=f"{prefix}_{index:03d}.signals",
    )
    item["sample"] = sample
    item["signals"] = signals
    return item, sample_reports + signal_reports


def _chunk_window(items: Sequence[Mapping[str, object]], start: int, size: int) -> List[Mapping[str, object]]:
    if not items or size <= 0:
        return []
    return list(items[start : start + size])


def build_refinement_packets(
    evidence_records: Sequence[Mapping[str, object]],
    skills: Sequence[Mapping[str, object]],
    *,
    package_root: str,
    packets_per_skill: int = DEFAULT_PACKETS_PER_SKILL,
    positive_anchors_per_packet: int = DEFAULT_POSITIVE_ANCHORS_PER_PACKET,
    negative_cases_per_packet: int = DEFAULT_NEGATIVE_CASES_PER_PACKET,
    context_max_records: int = DEFAULT_CONTEXT_MAX_RECORDS,
    seed: int = 1,
    max_string_chars: int = DEFAULT_MAX_STRING_CHARS,
) -> List[Dict[str, object]]:
    skills_by_id = {str(skill.get("id") or "").strip(): skill for skill in skills}
    grouped = _group_by_skill(evidence_records)
    rng = random.Random(seed)
    packets: List[Dict[str, object]] = []
    packets_per_skill = max(1, packets_per_skill)
    positive_anchors_per_packet = max(0, positive_anchors_per_packet)
    negative_cases_per_packet = max(1, negative_cases_per_packet)

    for skill_id in sorted(skills_by_id):
        skill = skills_by_id[skill_id]
        if not skill_id:
            continue
        package_dir = package_dir_for_skill(dict(skill), package_root)
        if not (package_dir / "SKILL.md").exists():
            continue

        skill_records = list(grouped.get(skill_id, []))
        positives = [record for record in skill_records if record.get("evidence_type") == "positive_anchor"]
        negatives = [record for record in skill_records if record.get("evidence_type") != "positive_anchor"]
        rng.shuffle(positives)
        rng.shuffle(negatives)

        if context_max_records > 0:
            reserved_negative_slots = 1 if negatives else 0
            anchor_limit = min(
                len(positives),
                positive_anchors_per_packet,
                max(0, context_max_records - reserved_negative_slots),
            )
            negative_limit = min(
                len(negatives),
                negative_cases_per_packet,
                max(0, context_max_records - anchor_limit),
            )
        else:
            anchor_limit = min(len(positives), positive_anchors_per_packet)
            negative_limit = min(len(negatives), negative_cases_per_packet)
        selected_anchors = positives[:anchor_limit]
        if negatives and negative_limit > 0:
            needed_packets = (len(negatives) + negative_limit - 1) // negative_limit
            packet_count = min(packets_per_skill, needed_packets)
        else:
            packet_count = 1

        for packet_index in range(packet_count):
            start = packet_index * max(1, negative_limit)
            selected_negatives = _chunk_window(negatives, start, negative_limit)
            package_files, truncation_reports = _truncate_with_report(
                _package_snapshot(package_dir),
                max_string_chars,
                path="package_files",
            )
            positive_items = []
            for index, evidence in enumerate(selected_anchors):
                item, reports = _evidence_item("positive", index + 1, evidence, max_string_chars)
                positive_items.append(item)
                truncation_reports.extend(reports)
            negative_items = []
            for index, evidence in enumerate(selected_negatives):
                item, reports = _evidence_item(
                    "negative",
                    start + index + 1,
                    evidence,
                    max_string_chars,
                )
                negative_items.append(item)
                truncation_reports.extend(reports)
            packet = {
                "packet_id": f"{skill_id}__refine_{packet_index + 1:02d}",
                "skill": {
                    "id": skill.get("id", skill_id),
                    "name": skill.get("name", ""),
                    "description": skill.get("description", ""),
                },
                "package_files": package_files,
                "positive_anchors": positive_items,
                "raw_negative_cases": negative_items,
                "evidence_summary": {
                    "positive_total": len(positives),
                    "negative_total": len(negatives),
                    "positive_in_packet": len(positive_items),
                    "negative_in_packet": len(negative_items),
                    "negative_covered_across_packets": min(len(negatives), packet_count * negative_limit),
                },
                "truncation": {
                    "truncated": bool(truncation_reports),
                    "items": truncation_reports,
                    "max_string_chars": max_string_chars,
                },
                "instructions": {
                    "fixed_failure_taxonomy_required": False,
                    "allowed_update_files": sorted(ALLOWED_UPDATE_FILES),
                    "read_only_context_files": sorted(READ_ONLY_CONTEXT_FILES),
                },
            }
            packets.append(packet)
    return packets


def _proposal_updates(proposal: Mapping[str, object]) -> List[Dict[str, str]]:
    updates = proposal.get("updates", [])
    if not isinstance(updates, list):
        return []
    output = []
    for update in updates:
        if not isinstance(update, dict):
            continue
        path = str(update.get("path") or "").strip()
        content = str(update.get("content") or "")
        if path:
            output.append({"path": path, "content": content})
    return output


def _proposal_probes(proposal: Mapping[str, object]) -> List[Dict[str, object]]:
    probes = proposal.get("probes", [])
    return [probe for probe in probes if isinstance(probe, dict)] if isinstance(probes, list) else []


def _contains_forbidden_leakage(text: str) -> List[str]:
    lowered = text.lower()
    return [term for term in FORBIDDEN_LEAKAGE_TERMS if term in lowered]


def _examples_jsonl_valid(package_dir: Path) -> bool:
    examples_path = package_dir / "examples.jsonl"
    if not examples_path.exists():
        return True
    with open(examples_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                return False
            if not isinstance(item, dict):
                return False
    return True


def _skill_md_issues(package_dir: Path, expected_skill_id: str) -> List[str]:
    path = package_dir / "SKILL.md"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return [f"skill_md_unreadable:{exc}"]
    if not text.startswith("---\n"):
        return ["skill_md_missing_frontmatter"]
    end = text.find("\n---", 4)
    if end == -1:
        return ["skill_md_unterminated_frontmatter"]
    try:
        metadata = json.loads(text[4:end].strip())
    except json.JSONDecodeError as exc:
        return [f"skill_md_frontmatter_invalid:{exc}"]
    if not isinstance(metadata, dict):
        return ["skill_md_frontmatter_not_object"]

    issues = []
    if str(metadata.get("id") or "").strip() != expected_skill_id:
        issues.append("skill_md_id_changed")
    for key in ("name", "description"):
        if not str(metadata.get(key) or "").strip():
            issues.append(f"skill_md_missing_{key}")
    try:
        int(metadata.get("added_iteration"))
    except (TypeError, ValueError):
        issues.append("skill_md_invalid_added_iteration")
    return issues


def _sample_schema_issues(package_dir: Path) -> List[str]:
    path = package_dir / "sample_schema.json"
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"sample_schema_invalid:{exc}"]
    return [] if isinstance(payload, dict) else ["sample_schema_not_object"]


def _read_jsonl(path: Path) -> List[Dict[str, object]]:
    records = []
    if not path.exists():
        return records
    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                records.append({"_line_number": line_number, "_json_error": str(exc)})
                continue
            if isinstance(item, dict):
                item["_line_number"] = line_number
                records.append(item)
            else:
                records.append({"_line_number": line_number, "_json_error": "expected_object"})
    return records


def _load_module(path: Path):
    module_name = f"skill_refinement_checker_{path.parent.name}_{abs(hash(str(path)))}"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load checker module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _result_is_valid(result: object) -> bool:
    if isinstance(result, dict):
        if "valid" in result:
            return bool(result.get("valid"))
        if "score" in result:
            try:
                return float(result.get("score") or 0.0) >= 1.0
            except (TypeError, ValueError):
                return False
    return bool(result)


def _run_package_local_tests(package_dir: Path) -> List[str]:
    tests_path = package_dir / "tests.jsonl"
    if not tests_path.exists():
        return []
    tests = _read_jsonl(tests_path)
    if not tests:
        return ["package_tests_empty"]

    checker_path = package_dir / "checker.py"
    if not checker_path.exists():
        return [f"package_tests_missing_checker:{checker_path}"]

    issues: List[str] = []
    try:
        checker = _load_module(checker_path)
    except Exception as exc:
        return [f"package_checker_load_failed:{exc}"]

    validate_sample = getattr(checker, "validate_sample", None)
    check_response = getattr(checker, "check_response", None)
    if validate_sample is None and check_response is None:
        return [f"package_checker_missing_functions:{checker_path}"]

    for item in tests:
        line_number = item.get("_line_number", "?")
        if item.get("_json_error"):
            issues.append(f"package_test_line_{line_number}:json_invalid:{item['_json_error']}")
            continue

        sample = item.get("sample")
        if not isinstance(sample, dict):
            issues.append(f"package_test_line_{line_number}:missing_sample")
            continue

        if validate_sample is not None:
            try:
                sample_valid = _result_is_valid(validate_sample(dict(sample)))
            except Exception as exc:
                issues.append(f"package_test_line_{line_number}:sample_validation_error:{exc}")
                continue
            expected_sample_valid = bool(item.get("expected_sample_valid", item.get("expected_validator_valid", True)))
            if sample_valid != expected_sample_valid:
                issues.append(f"package_test_line_{line_number}:sample_validation_unexpected")

        if check_response is None:
            continue

        response_cases = []
        if "positive_response" in item:
            response_cases.append(("positive_response", item.get("positive_response"), True))
        for index, response in enumerate(item.get("negative_responses") or [], start=1):
            response_cases.append((f"negative_response_{index}", response, False))
        if "response" in item:
            response_cases.append(
                (
                    "response",
                    item.get("response"),
                    bool(item.get("expected_response_valid", item.get("expected_checker_valid", True))),
                )
            )

        for case_name, response, expected_valid in response_cases:
            try:
                response_valid = _result_is_valid(check_response(dict(sample), str(response or "")))
            except Exception as exc:
                issues.append(f"package_test_line_{line_number}:{case_name}_error:{exc}")
                continue
            if response_valid != expected_valid:
                issues.append(f"package_test_line_{line_number}:{case_name}_unexpected")

    return issues


def _validate_samples(
    skill: Mapping[str, object],
    samples: Sequence[Mapping[str, object]],
    *,
    expected_valid: bool = True,
) -> List[str]:
    issues = []
    checker_loaded = False
    checker_validate_sample = None
    checker_load_issue = ""
    for index, sample in enumerate(samples, start=1):
        if not sample.get("system") or not sample.get("user") or "answer" not in sample:
            issues.append(f"sample_{index}_missing_system_user_or_answer")
            continue
        result = run_skill_validator(dict(skill), dict(sample))
        if float(result.get("validator_present", 0.0) or 0.0) >= 1.0:
            valid = float(result.get("validator_valid", 0.0) or 0.0) >= 1.0
            validation_errors = result.get("validator_errors", [])
        else:
            if not checker_loaded:
                checker_loaded = True
                package_path = str(skill.get("skill_package_path") or "").strip()
                checker_path = Path(package_path) / "checker.py" if package_path else None
                if checker_path is None or not checker_path.exists():
                    checker_load_issue = "validator_and_checker_missing"
                else:
                    try:
                        checker = _load_module(checker_path)
                        checker_validate_sample = getattr(checker, "validate_sample", None)
                        if checker_validate_sample is None:
                            checker_load_issue = "checker_missing_validate_sample"
                    except Exception as exc:
                        checker_load_issue = f"checker_load_failed:{exc}"
            if checker_validate_sample is None:
                issues.append(f"sample_{index}_{checker_load_issue or 'validation_contract_missing'}")
                continue
            try:
                checker_result = checker_validate_sample(dict(sample))
            except Exception as exc:
                issues.append(f"sample_{index}_checker_validation_error:{exc}")
                continue
            valid = _result_is_valid(checker_result)
            validation_errors = checker_result.get("errors", []) if isinstance(checker_result, dict) else []
        if valid != expected_valid:
            issues.append(f"sample_{index}_validation_unexpected:{validation_errors}")
    return issues


def validate_refinement_proposal(
    proposal: Mapping[str, object],
    skill: Mapping[str, object],
    *,
    package_root: str,
    positive_anchors: Sequence[Mapping[str, object]],
    apply: bool = False,
) -> Dict[str, object]:
    action = str(proposal.get("action") or "keep").strip().lower()
    if action == "keep":
        return {"accepted": True, "status": "kept", "issues": []}
    if action != "update":
        return {"accepted": False, "status": "rejected", "issues": [f"invalid_action:{action}"]}

    issues: List[str] = []
    updates = _proposal_updates(proposal)
    probes = _proposal_probes(proposal)
    if not updates:
        issues.append("missing_updates")
    if not probes:
        issues.append("missing_defect_specific_probes")
    if not str(proposal.get("package_weakness") or "").strip():
        issues.append("missing_package_weakness")
    if not isinstance(proposal.get("motivating_evidence"), list) or not proposal.get("motivating_evidence"):
        issues.append("missing_motivating_evidence")
    if positive_anchors and (
        not isinstance(proposal.get("positive_anchors_preserved"), list)
        or not proposal.get("positive_anchors_preserved")
    ):
        issues.append("missing_positive_anchors_preserved")

    update_text = json.dumps(proposal, ensure_ascii=False, sort_keys=True)
    leaked = _contains_forbidden_leakage(update_text)
    if leaked:
        issues.append("forbidden_leakage_terms:" + ",".join(leaked))

    update_paths = [update["path"] for update in updates]
    if len(update_paths) != len(set(update_paths)):
        issues.append("duplicate_update_paths")
    for update in updates:
        path = update["path"]
        if Path(path).name != path or path not in ALLOWED_UPDATE_FILES:
            issues.append(f"disallowed_update_path:{path}")
        if not update["content"].strip():
            issues.append(f"empty_update_content:{path}")

    source_package_dir = package_dir_for_skill(dict(skill), package_root)
    if not (source_package_dir / "SKILL.md").exists():
        issues.append(f"missing_source_package:{source_package_dir}")
    if issues:
        return {"accepted": False, "status": "rejected", "issues": issues}

    with tempfile.TemporaryDirectory(prefix="skill-refine-") as tmp_dir:
        temp_package_dir = Path(tmp_dir) / source_package_dir.name
        shutil.copytree(source_package_dir, temp_package_dir)
        for update in updates:
            _write_text_atomic(temp_package_dir / update["path"], update["content"])

        try:
            refined_skill = load_skill_package(str(temp_package_dir), load_level="full")
        except Exception as exc:
            issues.append(f"package_schema_invalid:{exc}")
            return {"accepted": False, "status": "rejected", "issues": issues}

        expected_skill_id = str(skill.get("id") or "")
        if str(refined_skill.get("id") or "") != expected_skill_id:
            issues.append("skill_id_changed")
        issues.extend(_skill_md_issues(temp_package_dir, expected_skill_id))
        if not _examples_jsonl_valid(temp_package_dir):
            issues.append("examples_jsonl_invalid")
        issues.extend(_sample_schema_issues(temp_package_dir))
        issues.extend(_run_package_local_tests(temp_package_dir))

        anchor_samples = [evidence_sample_for_validator(anchor) for anchor in positive_anchors]
        anchor_samples = [sample for sample in anchor_samples if sample]
        issues.extend(f"positive_anchor_{issue}" for issue in _validate_samples(refined_skill, anchor_samples))

        probe_samples = []
        for probe in probes:
            sample = probe.get("sample")
            if isinstance(sample, dict):
                probe_samples.append(sample)
            else:
                issues.append(f"probe_missing_sample:{probe.get('name', '')}")
        issues.extend(f"probe_{issue}" for issue in _validate_samples(refined_skill, probe_samples))

        if issues:
            return {"accepted": False, "status": "rejected", "issues": issues}

    if apply:
        for update in updates:
            _write_text_atomic(source_package_dir / update["path"], update["content"])

    return {
        "accepted": True,
        "status": "applied" if apply else "accepted",
        "issues": [],
        "updated_files": [update["path"] for update in updates],
        "probe_count": len(probes),
    }


def _apply_chat_template(tokenizer, messages: Sequence[Mapping[str, str]]) -> str:
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            add_special_tokens=True,
        )
    return "\n".join(f"{message['role']}: {message['content']}" for message in messages)


def _prompt_token_count(tokenizer, prompt: str) -> int:
    encoded = tokenizer(prompt, add_special_tokens=False)
    input_ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
    return len(input_ids)


def _fit_refinement_packet(packet, tokenizer, max_prompt_tokens: int):
    fitted = copy.deepcopy(packet)
    original_positive_count = len(fitted.get("positive_anchors", []))
    original_negative_count = len(fitted.get("raw_negative_cases", []))

    while True:
        evidence_summary = fitted.get("evidence_summary")
        if isinstance(evidence_summary, dict):
            evidence_summary["positive_after_prompt_fit"] = len(fitted.get("positive_anchors", []))
            evidence_summary["negative_after_prompt_fit"] = len(fitted.get("raw_negative_cases", []))
        messages = build_refinement_proposer_messages(fitted)
        prompt = _apply_chat_template(tokenizer, messages)
        prompt_tokens = _prompt_token_count(tokenizer, prompt)
        if max_prompt_tokens <= 0 or prompt_tokens <= max_prompt_tokens:
            break
        if fitted.get("raw_negative_cases"):
            fitted["raw_negative_cases"].pop()
            continue
        if fitted.get("positive_anchors"):
            fitted["positive_anchors"].pop()
            continue
        break

    fit_report = {
        "prompt_tokens": prompt_tokens,
        "positive_kept": len(fitted.get("positive_anchors", [])),
        "positive_dropped": original_positive_count - len(fitted.get("positive_anchors", [])),
        "negative_kept": len(fitted.get("raw_negative_cases", [])),
        "negative_dropped": original_negative_count - len(fitted.get("raw_negative_cases", [])),
        "fits_prompt_limit": max_prompt_tokens <= 0 or prompt_tokens <= max_prompt_tokens,
    }
    fitted["prompt_fit"] = fit_report
    return fitted, messages


def _load_generation_backend(args):
    # Keep standalone refinement aligned with the other vLLM entry points.
    # This sets the project's safe DeepGEMM warmup default before vLLM reads
    # its environment and also carries over any explicitly enabled context
    # limits.
    context_kwargs = llm_context_kwargs(require_enable_env=True)

    import vllm
    from transformers import AutoTokenizer

    trust_remote_code = trust_remote_code_enabled()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trust_remote_code)
    llm_kwargs = {
        "model": args.model,
        "tokenizer": args.model,
        "seed": args.seed,
        "trust_remote_code": trust_remote_code,
        **context_kwargs,
        **gemma4_vllm_compat_kwargs(args.model),
    }
    effective_max_model_len = args.max_model_len
    if effective_max_model_len <= 0 and args.max_prompt_tokens > 0:
        effective_max_model_len = args.max_prompt_tokens + max(0, args.max_tokens)
    if effective_max_model_len > 0 and effective_max_model_len <= max(0, args.max_tokens):
        raise ValueError("max_model_len must be greater than max_tokens")
    if effective_max_model_len > 0:
        llm_kwargs["max_model_len"] = effective_max_model_len
    model = vllm.LLM(**llm_kwargs)
    sampling_kwargs = {
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "n": 1,
    }
    if tokenizer.eos_token_id is not None:
        sampling_kwargs["stop_token_ids"] = [tokenizer.eos_token_id]
    sampling_params = vllm.SamplingParams(**sampling_kwargs)
    return tokenizer, model, sampling_params, effective_max_model_len


def _generate_json_outputs(
    args,
    messages: Sequence[Sequence[Mapping[str, str]]],
    *,
    tokenizer,
    model,
    sampling_params,
) -> List[Dict[str, object]]:
    prompts = [_apply_chat_template(tokenizer, message) for message in messages]
    token_counts = [_prompt_token_count(tokenizer, prompt) for prompt in prompts]
    prompt_limit = int(getattr(args, "runtime_prompt_limit", args.max_prompt_tokens))
    outputs: List[Dict[str, object]] = [
        {
            "parsed": None,
            "raw": "",
            "error": f"prompt_too_long:{count}>{prompt_limit}",
            "prompt_tokens": count,
        }
        if prompt_limit > 0 and count > prompt_limit
        else {"parsed": None, "raw": "", "error": "", "prompt_tokens": count}
        for count in token_counts
    ]
    valid_indices = [index for index, output in enumerate(outputs) if not output["error"]]
    if not valid_indices:
        return outputs

    responses = model.generate(
        [prompts[index] for index in valid_indices],
        sampling_params=sampling_params,
        use_tqdm=True,
    )
    for index, response in zip(valid_indices, responses):
        text = response.outputs[0].text if response.outputs else ""
        parsed = parse_json_payload(text)
        outputs[index].update(
            {
                "parsed": parsed,
                "raw": text,
                "error": "" if parsed else "json_parse_failed",
            }
        )
    return outputs


def _settings_report(args, *, effective_max_model_len: int) -> Dict[str, object]:
    prompt_limit = int(getattr(args, "runtime_prompt_limit", args.max_prompt_tokens))
    return {
        "model": args.model,
        "apply": bool(args.apply),
        "packets_per_skill": args.packets_per_skill,
        "positive_anchors_per_packet": args.positive_anchors_per_packet,
        "negative_cases_per_packet": args.negative_cases_per_packet,
        "context_max_records": args.context_max_records,
        "max_string_chars": args.max_string_chars,
        "configured_max_prompt_tokens": args.max_prompt_tokens,
        "effective_max_prompt_tokens": prompt_limit,
        "max_output_tokens": args.max_tokens,
        "max_model_len": effective_max_model_len,
        "context_window_tokens": args.context_window_tokens,
        "unused_context_reserve_tokens": max(0, args.context_window_tokens - effective_max_model_len),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
    }


def _skill_anchor_evidence(
    packets: Sequence[Mapping[str, object]],
    source_records: Sequence[Mapping[str, object]] = (),
) -> Dict[str, List[Mapping[str, object]]]:
    source_by_key = {
        (str(record.get("skill_id") or "").strip(), str(record.get("record_key") or "")): record
        for record in source_records
        if record.get("evidence_type") == "positive_anchor"
    }
    anchors: Dict[str, List[Mapping[str, object]]] = {}
    seen: Dict[str, set[str]] = {}
    for packet in packets:
        skill = packet.get("skill")
        if not isinstance(skill, dict):
            continue
        skill_id = str(skill.get("id") or "").strip()
        if not skill_id:
            continue
        anchors.setdefault(skill_id, [])
        seen.setdefault(skill_id, set())
        for anchor in packet.get("positive_anchors", []):
            if not isinstance(anchor, dict):
                continue
            key = str(anchor.get("record_key") or anchor.get("id") or "")
            if key in seen[skill_id]:
                continue
            seen[skill_id].add(key)
            source = source_by_key.get((skill_id, key))
            sample = source.get("sample", {}) if source else anchor.get("sample", {})
            anchors[skill_id].append(
                {
                    "skill_id": skill_id,
                    "record_key": key,
                    "sample": sample,
                }
            )
    return anchors


def main() -> None:
    parser = argparse.ArgumentParser(description="Refine tool-call skill packages from retained example evidence.")
    parser.add_argument("--model", type=str, default=os.getenv("SKILL_SP_REFINEMENT_MODEL", ""))
    parser.add_argument("--evidence", nargs="+", required=True, help="One or more refinement evidence JSONL files.")
    parser.add_argument("--skill_library_path", type=str, default=os.getenv("SKILL_SP_LIBRARY_PATH", ""))
    parser.add_argument("--package_library_path", type=str, default=os.getenv("SKILL_SP_PACKAGE_LIBRARY_PATH", ""))
    parser.add_argument("--output_packets", type=str, default="")
    parser.add_argument("--output_report", type=str, default="")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--apply", action="store_true", default=os.getenv("SKILL_SP_REFINEMENT_APPLY", "0") == "1")
    parser.add_argument("--packets_per_skill", type=int, default=int(os.getenv("SKILL_SP_REFINEMENT_PACKETS_PER_SKILL", str(DEFAULT_PACKETS_PER_SKILL))))
    parser.add_argument("--positive_anchors_per_packet", type=int, default=int(os.getenv("SKILL_SP_REFINEMENT_POSITIVE_ANCHORS", str(DEFAULT_POSITIVE_ANCHORS_PER_PACKET))))
    parser.add_argument("--negative_cases_per_packet", type=int, default=int(os.getenv("SKILL_SP_REFINEMENT_NEGATIVE_CASES", str(DEFAULT_NEGATIVE_CASES_PER_PACKET))))
    parser.add_argument("--context_max_records", type=int, default=int(os.getenv("SKILL_SP_REFINEMENT_CONTEXT_MAX_RECORDS", str(DEFAULT_CONTEXT_MAX_RECORDS))))
    parser.add_argument("--max_string_chars", type=int, default=int(os.getenv("SKILL_SP_REFINEMENT_MAX_STRING_CHARS", str(DEFAULT_MAX_STRING_CHARS))))
    parser.add_argument("--max_prompt_tokens", type=int, default=int(os.getenv("SKILL_SP_REFINEMENT_MAX_PROMPT_TOKENS", str(DEFAULT_MAX_PROMPT_TOKENS))))
    parser.add_argument("--max_tokens", type=int, default=int(os.getenv("SKILL_SP_REFINEMENT_MAX_TOKENS", str(DEFAULT_MAX_OUTPUT_TOKENS))))
    parser.add_argument(
        "--context_window_tokens",
        type=int,
        default=int(os.getenv("SKILL_SP_REFINEMENT_CONTEXT_WINDOW_TOKENS", str(DEFAULT_CONTEXT_WINDOW_TOKENS))),
        help="Advertised model context window used to validate refinement budgets.",
    )
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=int(os.getenv("SKILL_SP_REFINEMENT_MAX_MODEL_LEN", "0")),
        help="vLLM total context length; <=0 uses max_prompt_tokens + max_tokens.",
    )
    parser.add_argument("--temperature", type=float, default=float(os.getenv("SKILL_SP_REFINEMENT_TEMPERATURE", "0.2")))
    parser.add_argument("--top_p", type=float, default=float(os.getenv("SKILL_SP_REFINEMENT_TOP_P", "0.95")))
    parser.add_argument("--seed", type=int, default=int(os.getenv("SKILL_SP_REFINEMENT_SEED", "1")))
    args = parser.parse_args()

    package_root = args.package_library_path or package_root_for_library(args.skill_library_path or None)
    skills = load_refinement_skills(package_root, args.skill_library_path)
    evidence_records = load_refinement_evidence(args.evidence)
    packets = build_refinement_packets(
        evidence_records,
        skills,
        package_root=package_root,
        packets_per_skill=args.packets_per_skill,
        positive_anchors_per_packet=args.positive_anchors_per_packet,
        negative_cases_per_packet=args.negative_cases_per_packet,
        context_max_records=args.context_max_records,
        seed=args.seed,
        max_string_chars=args.max_string_chars,
    )
    if args.output_packets:
        _write_json(args.output_packets, packets)
    print(f"REFINEMENT_EVIDENCE_RECORDS={len(evidence_records)}")
    print(f"REFINEMENT_PACKETS={len(packets)}")

    effective_max_model_len = args.max_model_len
    if effective_max_model_len <= 0 and args.max_prompt_tokens > 0:
        effective_max_model_len = args.max_prompt_tokens + max(0, args.max_tokens)
    if effective_max_model_len > 0 and effective_max_model_len <= max(0, args.max_tokens):
        parser.error("--max_model_len must be greater than --max_tokens.")
    if args.context_window_tokens > 0 and effective_max_model_len > args.context_window_tokens:
        parser.error("--max_model_len exceeds --context_window_tokens.")
    args.runtime_prompt_limit = args.max_prompt_tokens
    if effective_max_model_len > 0:
        model_prompt_limit = max(0, effective_max_model_len - max(0, args.max_tokens))
        if args.runtime_prompt_limit <= 0:
            args.runtime_prompt_limit = model_prompt_limit
        else:
            args.runtime_prompt_limit = min(args.runtime_prompt_limit, model_prompt_limit)
    settings = _settings_report(args, effective_max_model_len=effective_max_model_len)
    if args.dry_run or not args.model or not packets:
        if args.output_report:
            _write_json(
                args.output_report,
                {
                    "status": "dry_run" if args.dry_run else "no_model_or_no_packets",
                    "evidence_records": len(evidence_records),
                    "packets": len(packets),
                    "skills": len(skills),
                    "settings": settings,
                },
            )
        return

    tokenizer, model, sampling_params, effective_max_model_len = _load_generation_backend(args)
    if effective_max_model_len > 0:
        model_prompt_limit = max(0, effective_max_model_len - max(0, args.max_tokens))
        args.runtime_prompt_limit = min(args.runtime_prompt_limit, model_prompt_limit)
    settings = _settings_report(args, effective_max_model_len=effective_max_model_len)
    fitted_packets = []
    proposer_messages = []
    for packet in packets:
        fitted_packet, messages = _fit_refinement_packet(
            packet,
            tokenizer,
            args.runtime_prompt_limit,
        )
        fitted_packets.append(fitted_packet)
        proposer_messages.append(messages)
    packets = fitted_packets
    if args.output_packets:
        _write_json(args.output_packets, packets)
    proposer_outputs = _generate_json_outputs(
        args,
        proposer_messages,
        tokenizer=tokenizer,
        model=model,
        sampling_params=sampling_params,
    )
    packet_reports = []
    proposals_by_skill: Dict[str, List[Mapping[str, object]]] = {}
    for packet, output in zip(packets, proposer_outputs):
        skill = packet.get("skill", {})
        skill_id = str(skill.get("id") if isinstance(skill, dict) else "").strip()
        parsed = output["parsed"]
        packet_reports.append(
            {
                "packet_id": packet.get("packet_id", ""),
                "skill_id": skill_id,
                "status": "parsed" if parsed else output.get("error") or "parse_failed",
                "prompt_tokens": output.get("prompt_tokens", 0),
                "proposal": parsed,
                "raw": output["raw"] if not parsed else "",
            }
        )
        if skill_id and isinstance(parsed, dict):
            proposals_by_skill.setdefault(skill_id, []).append(parsed)

    skills_by_id = {str(skill.get("id") or "").strip(): skill for skill in skills}
    anchors_by_skill = _skill_anchor_evidence(packets)
    validation_anchors_by_skill = _skill_anchor_evidence(packets, evidence_records)
    synthesis_messages = []
    synthesis_skill_ids = []
    for skill_id, proposals in sorted(proposals_by_skill.items()):
        skill = skills_by_id.get(skill_id)
        if not skill:
            continue
        package_dir = package_dir_for_skill(dict(skill), package_root)
        synthesis_skill_ids.append(skill_id)
        synthesis_messages.append(
            build_refinement_synthesis_messages(
                skill_id=skill_id,
                package_snapshot=_package_snapshot(package_dir),
                positive_anchors=anchors_by_skill.get(skill_id, []),
                proposer_outputs=proposals,
            )
        )

    synthesis_outputs = (
        _generate_json_outputs(
            args,
            synthesis_messages,
            tokenizer=tokenizer,
            model=model,
            sampling_params=sampling_params,
        )
        if synthesis_messages
        else []
    )
    promotion_reports = []
    for skill_id, output in zip(synthesis_skill_ids, synthesis_outputs):
        parsed = output["parsed"]
        if not isinstance(parsed, dict):
            promotion_reports.append(
                {
                    "skill_id": skill_id,
                    "status": output.get("error") or "synthesis_parse_failed",
                    "prompt_tokens": output.get("prompt_tokens", 0),
                    "raw": output["raw"],
                }
            )
            continue
        result = validate_refinement_proposal(
            parsed,
            skills_by_id[skill_id],
            package_root=package_root,
            positive_anchors=validation_anchors_by_skill.get(skill_id, []),
            apply=args.apply,
        )
        promotion_reports.append(
            {
                "skill_id": skill_id,
                "prompt_tokens": output.get("prompt_tokens", 0),
                "proposal": parsed,
                **result,
            }
        )

    report = {
        "evidence_records": len(evidence_records),
        "packets": len(packets),
        "skills": len(skills),
        "packet_reports": packet_reports,
        "promotions": promotion_reports,
        "applied": bool(args.apply),
        "settings": settings,
    }
    if args.output_report:
        _write_json(args.output_report, report)
    accepted = sum(1 for item in promotion_reports if item.get("accepted"))
    applied = sum(1 for item in promotion_reports if item.get("status") == "applied")
    print(f"REFINEMENT_SYNTHESIS_SKILLS={len(synthesis_skill_ids)}")
    print(f"REFINEMENT_ACCEPTED={accepted}")
    print(f"REFINEMENT_APPLIED={applied}")
    shutdown_vllm_model(model)


if __name__ == "__main__":
    main()
