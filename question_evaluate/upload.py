import os
import shutil
import argparse
import json
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from datasets import Dataset, DatasetDict
from tool_call.refinement_evidence import append_refinement_evidence, build_refinement_evidence_record

STORAGE_PATH = os.getenv("STORAGE_PATH")


def _build_dataset(records):
    if records:
        return Dataset.from_list(records)
    return Dataset.from_dict({"system": [], "user": [], "answer": [], "score": []})


parser = argparse.ArgumentParser()
parser.add_argument("--dataset_name", type=str, default="")
parser.add_argument("--max_score", type=float, default=0.7)
parser.add_argument("--min_score", type=float, default=0.3)
parser.add_argument("--experiment_name", type=str, default="Qwen_Qwen3-4B-Base_all")
parser.add_argument("--num_shards", type=int, default=8)
parser.add_argument("--score_key", type=str, default="score")
parser.add_argument("--answer_source", choices=["answer", "reference", "majority"], default="answer")
parser.add_argument("--require_consistency", action="store_true")
parser.add_argument("--require_unique_majority", action="store_true")
parser.add_argument(
    "--reject_perfect_majority",
    action="store_true",
    help="Drop samples where every evaluated solver response agrees with the reference answer.",
)
parser.add_argument("--disable_score_filter", action="store_true")
parser.add_argument("--filtered_output", type=str, default="")
parser.add_argument("--keep_result_files", action="store_true")
parser.add_argument("--update_skill_stats", action="store_true")
parser.add_argument("--skill_library_path", type=str, default="")
parser.add_argument("--iteration", type=int, default=None)
parser.add_argument("--prune_easy_skills", action="store_true")
parser.add_argument("--easy_skill_min_attempts", type=int, default=8)
parser.add_argument("--easy_skill_avg_p_hat_threshold", type=float, default=0.75)
parser.add_argument("--easy_skill_too_easy_rate_threshold", type=float, default=0.6)
parser.add_argument("--retired_skill_output", type=str, default="")
parser.add_argument("--merge_filtered_output", action="store_true")
parser.add_argument("--target_size", type=int, default=0)
parser.add_argument("--preserve_over_target", action="store_true")
parser.add_argument("--cumulative_output", type=str, default="")
parser.add_argument("--removed_problem_output", type=str, default="")
parser.add_argument("--data_source", type=str, default="")
parser.add_argument("--use_skill_validators", action="store_true")
parser.add_argument("--package_library_path", type=str, default="")
parser.add_argument(
    "--observe_skill_validators_for_refinement",
    action=argparse.BooleanOptionalAction,
    default=os.getenv("SKILL_SP_REFINEMENT_OBSERVE_VALIDATORS", "1") == "1",
    help="Record validator signals for refinement evidence without enforcing validator rejection.",
)
parser.add_argument(
    "--refinement_evidence_output",
    type=str,
    default=os.getenv("SKILL_SP_REFINEMENT_EVIDENCE_OUTPUT", ""),
    help="Optional JSONL path for per-skill refinement evidence.",
)
parser.add_argument("--log_wandb", action="store_true")
args = parser.parse_args()

if not STORAGE_PATH:
    raise RuntimeError("STORAGE_PATH must be set before uploading solver training data.")

dataset_name = args.dataset_name or args.experiment_name
local_dataset_path = os.path.join(STORAGE_PATH, "datasets", dataset_name)
os.makedirs(os.path.dirname(local_dataset_path), exist_ok=True)

datas = []
found_result_files = 0
missing_result_files = []
for i in range(args.num_shards):
    result_path = f"{STORAGE_PATH}/generated_question/{args.experiment_name}_{i}_results.json"
    try:
        with open(result_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if not isinstance(data, list):
                raise ValueError(f"Result shard {args.experiment_name}_{i}_results.json must contain a JSON list.")
            found_result_files += 1
            datas.extend(data)
    except OSError:
        print(f"File {args.experiment_name}_{i}_results.json not found")
        missing_result_files.append(result_path)
        continue

if missing_result_files:
    raise RuntimeError(
        "Missing evaluated question result shard file(s): "
        + ", ".join(missing_result_files)
    )

if found_result_files == 0:
    raise RuntimeError(
        "No evaluated question result shard files were found. "
        f"Expected shard files under {os.path.join(STORAGE_PATH, 'generated_question')} "
        f"for experiment {args.experiment_name}."
    )

if not datas:
    print(
        "Warning: evaluated result shard files were found, but they contained no scored samples. "
        "The outer data collection loop may need another attempt."
    )

updated_skill_attempts = 0
updated_skill_count = 0
retired_skill_count = 0

if not args.keep_result_files and os.getenv("SKILL_SP_KEEP_ACQUISITION_RESULTS", "0") != "1":
    for i in range(args.num_shards):
        try:
            os.remove(f"{STORAGE_PATH}/generated_question/{args.experiment_name}_{i}_results.json")
        except OSError:
            print(f"File {args.experiment_name}_{i}_results.json not found")
            continue

def _select_answer(data):
    if args.answer_source == "reference":
        return data.get("reference_answer", data.get("answer", ""))
    if args.answer_source == "majority":
        return data.get("majority_answer", data.get("answer", ""))
    return data.get("answer", "")


def _load_existing_filtered_records():
    if not args.merge_filtered_output or not args.filtered_output:
        return []
    if not os.path.exists(args.filtered_output):
        return []

    with open(args.filtered_output, "r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError(f"Existing filtered output must be a JSON list: {args.filtered_output}")
    return records


def _deduplicate_records(records):
    deduped = []
    seen = set()
    for record in records:
        key = _record_key(record)
        if not key:
            deduped.append(record)
            continue
        if key in seen:
            continue
        seen.add(key)
        deduped.append(record)
    return deduped


def _load_json_records(path):
    if not path or not os.path.exists(path):
        return []

    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list at {path}")
    return records


def _load_removed_problem_keys(path):
    if not path or not os.path.exists(path):
        return set()

    removed = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = str(item.get("problem_key") or "").strip() or _record_key(item)
            if key:
                removed.add(key)
            raw_user = str(item.get("user") or item.get("problem") or item.get("question") or "").strip()
            if raw_user:
                removed.add(raw_user)
    return removed


def _filter_removed_records(records, removed_problem_keys):
    if not removed_problem_keys:
        return records
    return [
        record
        for record in records
        if _record_key(record) not in removed_problem_keys
    ]


def _record_key(record):
    system = str(record.get("system") or "").strip()
    user = str(record.get("user") or record.get("question") or record.get("problem") or "").strip()
    return f"{system}\n\n{user}".strip()


def _answer_is_empty(answer):
    return answer in ("", "None", None) or answer == {}


def _serialize_answer(answer):
    if isinstance(answer, (dict, list)):
        return json.dumps(answer, ensure_ascii=False, sort_keys=True)
    return answer


PASSTHROUGH_RECORD_KEYS = (
    "reference_answer",
    "majority_answer",
    "majority_count",
    "majority_score",
    "unique_majority",
    "p_hat",
    "consistency",
    "valid_answer_count",
    "total_samples",
    "answer_counts",
    "sample_contract",
    "tool_call_format",
    "answer_tool_defined",
    "answer_evidence",
    "final_request",
    "reference_notes",
    "verified_solver_notes",
    "skill_id",
    "skill_name",
    "skill_description",
    "skill_example",
    "skill_reference",
    "skill_example_notes",
    "skill_added_iteration",
    "skill_source",
    "skill_disclosure_policy",
    "skill_disclosure_level",
    "source_skill_id",
    "source_skill_name",
    "source_skill_description",
    "source_skill_added_iteration",
)


REFINEMENT_TRAJECTORY_SIGNAL_KEYS = (
    "results",
    "parsed_predictions",
)


def _build_record(data, answer=None, score=None):
    selected_answer = _select_answer(data) if answer is None else answer
    system = data.get("system", "")
    user = data.get("user") or data.get("question") or data.get("problem") or ""
    record = {"system": system, "user": user, "answer": _serialize_answer(selected_answer)}
    if score is not None:
        record["score"] = score
    elif "score" in data:
        record["score"] = data.get("score")
    data_source = args.data_source or data.get("data_source")
    if data_source:
        record["data_source"] = str(data_source)
    for key in PASSTHROUGH_RECORD_KEYS:
        if key in data:
            value = data[key]
            if key in {"reference_answer", "majority_answer", "answer_counts"}:
                value = _serialize_answer(value)
            record[key] = value
    return record


def _dataset_validator_result(validator_result):
    output = {}
    for key in ("validator_present", "validator_valid", "validator_path"):
        if key in validator_result:
            output[key] = validator_result[key]
    if "validator_errors" in validator_result:
        output["validator_errors"] = _serialize_answer(validator_result.get("validator_errors") or [])
    return output


def _contract_metrics(record):
    if not record.get("system") or not record.get("user") or _answer_is_empty(record.get("answer")):
        return {
            "contract_valid": 0.0,
            "contract_errors": ["invalid_sample_format"],
        }
    try:
        from tool_call.contracts import check_task_sample_contract

        return check_task_sample_contract(record)
    except Exception as exc:
        return {
            "contract_valid": 0.0,
            "contract_errors": [f"contract_check_failed:{exc}"],
        }


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else 0.0


def _rate(count, total):
    return float(count) / float(total) if total else 0.0


def _is_truthy(value):
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _count_truthy(records, key):
    return sum(1 for record in records if _is_truthy(record.get(key, False)))


def _count_by_key(records, key):
    counts = {}
    for record in records:
        value = str(record.get(key) or "").strip()
        if not value:
            continue
        counts[value] = counts.get(value, 0) + 1
    return counts


def _is_perfect_majority_match(record):
    if not _is_truthy(record.get("consistency", False)):
        return False

    total_samples = _to_float(record.get("total_samples"))
    majority_count = _to_float(record.get("majority_count"))
    if total_samples is not None and total_samples > 0 and majority_count is not None:
        return majority_count >= total_samples

    majority_score = _to_float(record.get("majority_score"))
    return majority_score is not None and majority_score >= 1.0


def _validators_enabled():
    return args.use_skill_validators or os.getenv("SKILL_SP_VALIDATORS_ENABLED", "0") == "1"


def _refinement_observes_validators():
    return bool(args.refinement_evidence_output) and args.observe_skill_validators_for_refinement


def _load_validator_skills():
    if not _validators_enabled() and not _refinement_observes_validators():
        return {}
    from skill_library.package_library import load_generation_skill_library

    return {
        str(skill.get("id")): skill
        for skill in load_generation_skill_library(
            args.skill_library_path or None,
            package_root=args.package_library_path or None,
        )
    }


_VALIDATOR_SKILLS = _load_validator_skills()


def _validate_with_skill_package(record):
    if not _VALIDATOR_SKILLS:
        return {
            "validator_present": 0.0,
            "validator_valid": 1.0,
            "validator_errors": [],
            "validator_checks": {},
        }
    skill_id = str(record.get("skill_id") or "").strip()
    skill = _VALIDATOR_SKILLS.get(skill_id)
    if not skill:
        return {
            "validator_present": 0.0,
            "validator_valid": 1.0,
            "validator_errors": [],
            "validator_checks": {},
        }
    from skill_library.package_library import run_skill_validator

    return run_skill_validator(
        skill,
        record,
        package_root=args.package_library_path or None,
        library_path=args.skill_library_path or None,
    )


def _add_refinement_evidence(
    evidence_records,
    data,
    *,
    evidence_type,
    filter_reason,
    record=None,
    score=None,
    answer=None,
    validator_result=None,
    contract_result=None,
):
    if not args.refinement_evidence_output:
        return
    candidate = record or _build_record(data, answer=answer, score=score)
    contract = contract_result if contract_result is not None else _contract_metrics(candidate)
    extra_signals = {}
    for key in REFINEMENT_TRAJECTORY_SIGNAL_KEYS:
        if key in data:
            extra_signals[key] = data[key]
    if validator_result:
        extra_signals.update(validator_result)
    if contract:
        extra_signals.update(contract)
    evidence_records.append(
        build_refinement_evidence_record(
            candidate,
            stage="solver_upload",
            evidence_type=evidence_type,
            filter_reason=filter_reason,
            iteration=args.iteration,
            selected_answer=candidate.get("answer"),
            extra_signals=extra_signals,
        )
    )


def _build_upload_metrics(dataset_records, removed_problem_keys):
    total_count = len(datas)
    score_values = [_to_float(record.get(args.score_key, record.get("score"))) for record in datas]
    majority_score_values = [_to_float(record.get("majority_score")) for record in datas]
    p_hat_values = [_to_float(record.get("p_hat")) for record in datas]
    valid_answer_counts = [_to_float(record.get("valid_answer_count")) for record in datas]
    selected_answers = [_select_answer(record) for record in datas]
    empty_answer_count = sum(1 for answer in selected_answers if _answer_is_empty(answer))

    metrics = {
        "solver_data/evaluated_count": total_count,
        "solver_data/result_shard_files_found": found_result_files,
        "solver_data/filtered_count": len(filtered_datas),
        "solver_data/dataset_count": len(dataset_records),
        "solver_data/cumulative_pool_size": len(dataset_records) if args.cumulative_output else 0,
        "solver_data/filter_retention_rate": _rate(len(filtered_datas), total_count),
        "solver_data/dataset_retention_rate": _rate(len(dataset_records), total_count),
        "solver_data/empty_answer_count": empty_answer_count,
        "solver_data/empty_answer_rate": _rate(empty_answer_count, total_count),
        "solver_data/unique_majority_rate": _rate(_count_truthy(datas, "unique_majority"), total_count),
        "solver_data/consistency_rate": _rate(_count_truthy(datas, "consistency"), total_count),
        "solver_data/score_mean": _mean(score_values),
        "solver_data/majority_score_mean": _mean(majority_score_values),
        "solver_data/p_hat_mean": _mean(p_hat_values),
        "solver_data/valid_answer_count_mean": _mean(valid_answer_counts),
        "solver_data/min_score_filter": args.min_score,
        "solver_data/max_score_filter": args.max_score,
        "solver_data/disable_score_filter": int(args.disable_score_filter),
        "solver_data/require_consistency": int(args.require_consistency),
        "solver_data/require_unique_majority": int(args.require_unique_majority),
        "solver_data/reject_perfect_majority": int(args.reject_perfect_majority),
        "solver_data/perfect_majority_rejected_count": perfect_majority_rejected_count,
        "solver_data/perfect_majority_rejected_rate": _rate(perfect_majority_rejected_count, total_count),
        "solver_data/skill_validators_enabled": int(_validators_enabled()),
        "solver_data/refinement_validator_observation": int(_refinement_observes_validators()),
        "solver_data/validator_present_count": validator_present_count,
        "solver_data/validator_rejected_count": validator_rejected_count,
        "solver_data/validator_observed_rejected_count": validator_observed_rejected_count,
        "solver_data/validator_present_rate": _rate(validator_present_count, total_count),
        "solver_data/validator_rejected_rate": _rate(validator_rejected_count, total_count),
        "solver_data/validator_observed_rejected_rate": _rate(validator_observed_rejected_count, total_count),
        "solver_data/removed_problem_total": len(removed_problem_keys),
        "solver_data/target_size": args.target_size,
        "solver_data/preserve_over_target": int(args.preserve_over_target),
        "solver_data/updated_skill_attempts": updated_skill_attempts,
        "solver_data/updated_skill_count": updated_skill_count,
        "solver_data/retired_skill_count": retired_skill_count,
    }
    for source, count in _count_by_key(dataset_records, "data_source").items():
        metrics[f"solver_data/source_{source}_count"] = count
        metrics[f"solver_data/source_{source}_rate"] = _rate(count, len(dataset_records))
    for level, count in _count_by_key(dataset_records, "skill_disclosure_level").items():
        metrics[f"solver_data/disclosure_{level}_count"] = count
        metrics[f"solver_data/disclosure_{level}_rate"] = _rate(count, len(dataset_records))
    return metrics


def _wandb_logging_configured():
    return bool(os.getenv("WANDB_API_KEY") or os.getenv("WANDB_MODE") == "offline")


def _maybe_log_wandb(metrics):
    if not args.log_wandb:
        return

    if not _wandb_logging_configured():
        print("Set WANDB_API_KEY or WANDB_MODE=offline to log solver data metrics; skipping wandb.")
        return

    try:
        import wandb
    except ImportError:
        print("wandb is not installed; skip solver data metrics logging.")
        return

    try:
        run = wandb.init(
            project=os.getenv("WANDB_PROJECT", "Skill-SP"),
            name=f"{dataset_name}_solver_data",
            group=dataset_name,
            job_type="solver-data-upload",
            config={
                "experiment_name": args.experiment_name,
                "dataset_name": dataset_name,
                "score_key": args.score_key,
                "answer_source": args.answer_source,
                "num_shards": args.num_shards,
                "iteration": args.iteration,
                "cumulative_output": args.cumulative_output,
                "removed_problem_output": args.removed_problem_output,
            },
            reinit=True,
        )
        step = args.iteration if args.iteration is not None else 0
        wandb.log(metrics, step=step)
        run.finish()
    except Exception as exc:
        print(f"Failed to log solver data metrics to wandb: {exc}")


filtered_datas = []
refinement_evidence_records = []
perfect_majority_rejected_count = 0
validator_rejected_count = 0
validator_observed_rejected_count = 0
validator_present_count = 0
for data in datas:
    score = data.get(args.score_key, data.get("score"))
    answer = _select_answer(data)
    if score is None:
        _add_refinement_evidence(
            refinement_evidence_records,
            data,
            evidence_type="raw_negative",
            filter_reason="missing_score",
            answer=answer,
        )
        continue
    try:
        score = float(score)
    except (TypeError, ValueError):
        _add_refinement_evidence(
            refinement_evidence_records,
            data,
            evidence_type="raw_negative",
            filter_reason="invalid_score",
            answer=answer,
        )
        continue
    if args.require_consistency and not _is_truthy(data.get("consistency", False)):
        _add_refinement_evidence(
            refinement_evidence_records,
            data,
            evidence_type="raw_negative",
            filter_reason="consistency_filter_rejected",
            score=score,
            answer=answer,
        )
        continue
    if args.require_unique_majority and not _is_truthy(data.get("unique_majority", False)):
        _add_refinement_evidence(
            refinement_evidence_records,
            data,
            evidence_type="raw_negative",
            filter_reason="unique_majority_filter_rejected",
            score=score,
            answer=answer,
        )
        continue
    if args.reject_perfect_majority and _is_perfect_majority_match(data):
        perfect_majority_rejected_count += 1
        _add_refinement_evidence(
            refinement_evidence_records,
            data,
            evidence_type="raw_negative",
            filter_reason="perfect_majority_filter_rejected",
            score=score,
            answer=answer,
        )
        continue
    if not args.disable_score_filter and not (score >= args.min_score and score <= args.max_score):
        _add_refinement_evidence(
            refinement_evidence_records,
            data,
            evidence_type="raw_negative",
            filter_reason="score_filter_rejected",
            score=score,
            answer=answer,
        )
        continue
    if _answer_is_empty(answer):
        _add_refinement_evidence(
            refinement_evidence_records,
            data,
            evidence_type="raw_negative",
            filter_reason="empty_answer",
            score=score,
            answer=answer,
        )
        continue

    record = _build_record(data, answer=answer, score=score)
    contract_result = _contract_metrics(record) if args.refinement_evidence_output else None
    validator_result = _validate_with_skill_package(record)
    validator_present_count += int(float(validator_result.get("validator_present", 0.0)) >= 1.0)
    validator_invalid = float(validator_result.get("validator_valid", 1.0) or 0.0) < 1.0
    if validator_invalid and _validators_enabled():
        validator_rejected_count += 1
        _add_refinement_evidence(
            refinement_evidence_records,
            data,
            evidence_type="raw_negative",
            filter_reason="validator_rejected",
            record=record,
            validator_result=validator_result,
            contract_result=contract_result,
        )
        continue
    if validator_invalid:
        validator_observed_rejected_count += 1
        _add_refinement_evidence(
            refinement_evidence_records,
            data,
            evidence_type="raw_negative",
            filter_reason="validator_observed_rejected",
            record=record,
            validator_result=validator_result,
            contract_result=contract_result,
        )
    else:
        _add_refinement_evidence(
            refinement_evidence_records,
            data,
            evidence_type="positive_anchor",
            filter_reason="accepted",
            record=record,
            validator_result=validator_result,
            contract_result=contract_result,
        )
    record.update(_dataset_validator_result(validator_result))
    filtered_datas.append(record)

if args.merge_filtered_output:
    filtered_datas = _deduplicate_records(_load_existing_filtered_records() + filtered_datas)

if args.target_size > 0 and len(filtered_datas) > args.target_size and not args.preserve_over_target:
    filtered_datas = filtered_datas[: args.target_size]

if args.filtered_output:
    os.makedirs(os.path.dirname(os.path.abspath(args.filtered_output)), exist_ok=True)
    with open(args.filtered_output, "w") as f:
        json.dump(filtered_datas, f, indent=2, ensure_ascii=False)

written_refinement_evidence = append_refinement_evidence(
    args.refinement_evidence_output,
    refinement_evidence_records,
)
if written_refinement_evidence:
    print(f"REFINEMENT_EVIDENCE_RECORDS_WRITTEN={written_refinement_evidence}")

dataset_records = filtered_datas
removed_problem_keys = set()
if args.cumulative_output:
    cumulative_records = _load_json_records(args.cumulative_output)
    removed_problem_keys = _load_removed_problem_keys(args.removed_problem_output)
    dataset_records = _deduplicate_records(filtered_datas + cumulative_records)
    dataset_records = _filter_removed_records(dataset_records, removed_problem_keys)
    os.makedirs(os.path.dirname(os.path.abspath(args.cumulative_output)), exist_ok=True)
    with open(args.cumulative_output, "w", encoding="utf-8") as f:
        json.dump(dataset_records, f, indent=2, ensure_ascii=False)

if not dataset_records and args.target_size <= 0 and not args.cumulative_output:
    raise RuntimeError(
        "No solver training samples were selected after filtering. "
        "Check the generation/evaluation logs and the score/filter thresholds."
    )
if not dataset_records:
    print(
        "Warning: no solver training samples were selected after filtering. "
        "Saving an empty dataset so the outer data collection loop can continue."
    )

if args.update_skill_stats:
    from skill_library.library import prune_easy_skills, update_skill_stats_from_records

    summary = update_skill_stats_from_records(
        filtered_datas,
        path=args.skill_library_path or None,
        iteration=args.iteration,
        min_score=args.min_score,
        max_score=args.max_score,
    )
    updated_skill_attempts = sum(item["attempts"] for item in summary.values())
    updated_skill_count = len(summary)
    print(f"Updated skill stats from {updated_skill_attempts} accepted samples across {updated_skill_count} skills.")
    if args.prune_easy_skills:
        retired_skills = prune_easy_skills(
            path=args.skill_library_path or None,
            min_attempts=args.easy_skill_min_attempts,
            avg_p_hat_threshold=args.easy_skill_avg_p_hat_threshold,
            too_easy_rate_threshold=args.easy_skill_too_easy_rate_threshold,
            archive_path=args.retired_skill_output or None,
        )
        retired_skill_count = len(retired_skills)
        print(f"Pruned {retired_skill_count} too-easy skills from the active skill library.")
        for skill in retired_skills:
            print(f"Retired {skill['id']}: {skill['name']} ({skill['retired_reason']})")

print(f"FILTERED_SAMPLE_COUNT={len(filtered_datas)}")
print(f"DATASET_SAMPLE_COUNT={len(dataset_records)}")
upload_metrics = _build_upload_metrics(dataset_records, removed_problem_keys)
for key, value in sorted(upload_metrics.items()):
    print(f"{key}={value}")
_maybe_log_wandb(upload_metrics)
print(f"Saving {len(dataset_records)} filtered samples to local dataset: {local_dataset_path}")
dataset = DatasetDict({"train": _build_dataset(dataset_records)})
if os.path.exists(local_dataset_path):
    shutil.rmtree(local_dataset_path)
dataset.save_to_disk(local_dataset_path)
