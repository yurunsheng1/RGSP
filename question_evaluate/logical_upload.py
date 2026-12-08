import argparse
import json
import os
import shutil
import sys
from collections import Counter
from typing import Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from datasets import Dataset, DatasetDict

from logical_reasoning.contracts import check_zebra_sample_contract
from logical_reasoning.parsing import normalize_zebra_sample, sample_to_record
from logical_reasoning.refinement_evidence import (
    append_refinement_evidence,
    build_logical_refinement_evidence_record,
)
from logical_reasoning.size_protocol import (
    frontier_signal,
    parse_size_list,
    record_size,
)

def _load_records(path: str) -> List[Dict[str, object]]:
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list at {path}")
    return records


def _record_key(record: Dict[str, object]) -> str:
    return str(record.get("prompt") or record.get("user") or "").strip()


def _load_removed_problem_keys(path: str) -> set[str]:
    removed = set()
    if not path or not os.path.exists(path):
        return removed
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


def _deduplicate(records: List[Dict[str, object]]) -> List[Dict[str, object]]:
    seen = set()
    output = []
    for record in records:
        key = _record_key(record)
        if not key or key in seen:
            continue
        seen.add(key)
        output.append(record)
    return output


def _build_dataset(records):
    if records:
        return Dataset.from_list(records)
    return Dataset.from_dict({"system": [], "user": [], "answer": [], "score": []})

def split_train_dev(
    records: List[Dict[str, object]],
    *,
    train_size: int,
    dev_size: int,
):
    """Split the deterministic post-filter order into disjoint train and dev sets."""

    if train_size < 0 or dev_size < 0:
        raise ValueError("train_size and dev_size must be non-negative")
    train_end = min(int(train_size), len(records))
    dev_end = min(train_end + int(dev_size), len(records))
    return records[:train_end], records[train_end:dev_end]


def prioritize_exact_sizes(records: List[Dict[str, object]], required_sizes, limit: int) -> List[Dict[str, object]]:
    """Put one record for every required exact size before ordinary fill."""
    required = tuple(required_sizes)
    selected = []
    selected_keys = set()
    for size in required:
        for record in records:
            if record_size(record) != size:
                continue
            key = _record_key(record)
            if key in selected_keys:
                continue
            selected.append(record)
            selected_keys.add(key)
            break
    for record in records:
        if len(selected) >= limit:
            break
        key = _record_key(record)
        if key in selected_keys:
            continue
        selected.append(record)
        selected_keys.add(key)
    return selected[:limit]


def _size_frontier_filter_rejection(args: argparse.Namespace, item: Dict[str, object], p_hat: float) -> str:
    if not args.size_frontier_filter:
        return ""
    size = record_size(item)
    if size is None:
        return "size_missing"
    if size not in args.required_grid_sizes:
        return "size_not_required"
    signal = frontier_signal(p_hat)
    if signal is None or signal < args.min_size_frontier_signal:
        return "size_frontier_rejected"
    return ""


def _contract_error_bucket(error: object) -> str:
    text = str(error or "").strip()
    if not text:
        return "unknown_contract_error"
    return text.split(":", 1)[0]


def _to_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _is_truthy(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().casefold() in {"1", "true", "yes", "y"}
    return bool(value)


def _is_perfect_majority(item: Dict[str, object]) -> bool:
    total_samples = int(_to_float(item.get("total_samples"), 0.0))
    majority_count = int(_to_float(item.get("majority_count"), 0.0))
    return total_samples > 0 and majority_count >= total_samples


def _sample_for_answer_source(args: argparse.Namespace, item: Dict[str, object], sample: Dict[str, object]):
    if args.answer_source == "reference":
        return sample
    majority_solution = item.get("majority_solution")
    if not isinstance(majority_solution, dict) or not majority_solution:
        return None
    majority_sample = dict(sample)
    majority_sample["solution"] = majority_solution
    return normalize_zebra_sample(majority_sample)


def _percentile(sorted_values: List[int], quantile: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return float(sorted_values[lower]) * (1.0 - fraction) + float(sorted_values[upper]) * fraction


def _length_summary(lengths: List[int]) -> Dict[str, object]:
    if not lengths:
        return {
            "count": 0,
            "mean": 0.0,
            "min": 0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0,
        }
    ordered = sorted(int(length) for length in lengths)
    return {
        "count": len(ordered),
        "mean": round(sum(ordered) / len(ordered), 3),
        "min": ordered[0],
        "p50": round(_percentile(ordered, 0.50), 3),
        "p90": round(_percentile(ordered, 0.90), 3),
        "p95": round(_percentile(ordered, 0.95), 3),
        "p99": round(_percentile(ordered, 0.99), 3),
        "max": ordered[-1],
    }


def _collect_output_token_lengths(records: List[Dict[str, object]]) -> List[int]:
    lengths: List[int] = []
    for record in records:
        values = record.get("output_token_lengths")
        if not isinstance(values, list):
            continue
        for value in values:
            try:
                lengths.append(int(value))
            except (TypeError, ValueError):
                continue
    return lengths


def _score_filter_rejection(args: argparse.Namespace, *, score: float, full_puzzle_rate: float) -> str:
    if args.disable_score_filter:
        return ""
    if args.reject_all_full_pass:
        return "all_full_pass_rejected" if full_puzzle_rate >= args.full_pass_threshold else ""
    if not (args.min_score <= score <= args.max_score):
        return "score_rejected"
    return ""


def _input_path(storage_path: str, experiment_name: str, shard: int, from_generated: bool) -> str:
    suffix = ".json" if from_generated else "_results.json"
    return f"{storage_path}/generated_question/{experiment_name}_{shard}{suffix}"


def _default_solver_stats(item: Dict[str, object], from_generated: bool) -> Dict[str, object]:
    if not from_generated:
        return {}
    return {
        "score": item.get("score", 0.0),
        "score_mean": item.get("score_mean", item.get("score", 0.0)),
        "score_std": item.get("score_std", 0.0),
        "cell_accuracy": item.get("cell_accuracy", 0.0),
        "full_puzzle_rate": item.get("full_puzzle_rate", 0.0),
        "parsed_rate": item.get("parsed_rate", 0.0),
        "total_samples": item.get("total_samples", 0),
        "sample_scores": item.get("sample_scores", []),
        "sample_cell_accuracies": item.get("sample_cell_accuracies", []),
        "sample_full_puzzle_scores": item.get("sample_full_puzzle_scores", []),
        "parsed_predictions": item.get("parsed_predictions", []),
        "majority_solution": item.get("majority_solution", ""),
        "majority_count": item.get("majority_count", 0),
        "majority_score": item.get("majority_score", 0.0),
        "unique_majority": item.get("unique_majority", False),
        "consistency": item.get("consistency", False),
        "results": item.get("results", []),
        "output_token_lengths": item.get("output_token_lengths", []),
    }


def main(args):
    storage_path = os.getenv("STORAGE_PATH")
    if not storage_path:
        raise RuntimeError("STORAGE_PATH must be set before uploading logical solver data.")
    if args.target_size < 0 or args.dev_size < 0:
        raise ValueError("--target_size and --dev_size must be non-negative")
    if args.target_size <= 0 and args.dev_size > 0:
        raise ValueError("--dev_size requires a positive --target_size")
    args.required_grid_sizes = parse_size_list(args.required_grid_sizes)
    if not 0.0 <= float(args.min_size_frontier_signal) <= 1.0:
        raise ValueError("--min_size_frontier_signal must be in [0, 1]")

    data = []
    missing = []
    for shard in range(args.num_shards):
        path = _input_path(storage_path, args.experiment_name, shard, args.from_generated)
        if not os.path.exists(path):
            missing.append(path)
            continue
        data.extend(_load_records(path))
    if missing:
        kind = "generated" if args.from_generated else "evaluated logical result"
        raise RuntimeError(f"Missing {kind} shard file(s): " + ", ".join(missing))

    selected = []
    evidence = []
    filter_reason_counts = Counter()
    contract_error_counts = Counter()
    generation_mode_counts = Counter()
    input_mode_counts = Counter()
    repair_applied = 0
    rejected_contract = 0
    rejected_score = 0
    rejected_consistency = 0
    rejected_unique_majority = 0
    rejected_perfect_majority = 0
    rejected_answer_source = 0
    rejected_size_frontier = 0
    for raw_item in data:
        item = {**raw_item, **_default_solver_stats(raw_item, args.from_generated)}
        input_mode_counts["generated" if args.from_generated else "evaluated"] += 1
        generation_mode_counts[str(item.get("logical_generation_mode") or "unknown")] += 1
        repair_applied += int(bool(item.get("logical_repair_applied", False)))
        sample = normalize_zebra_sample(item)
        if sample is None:
            rejected_contract += 1
            filter_reason_counts["invalid_sample"] += 1
            contract_error_counts["invalid_sample"] += 1
            evidence.append(
                build_logical_refinement_evidence_record(
                    item,
                    stage="logical_solver_upload",
                    evidence_type="negative_case",
                    filter_reason="invalid_sample",
                    iteration=args.iteration,
                    extra_signals={"contract_valid": 0.0, "contract_errors": ["invalid_sample"]},
                )
            )
            continue
        contract = check_zebra_sample_contract(sample)
        if float(contract.get("contract_valid", 0.0) or 0.0) < 1.0:
            rejected_contract += 1
            filter_reason_counts["contract_rejected"] += 1
            errors = contract.get("contract_errors") or ["contract_rejected_without_error"]
            for error in errors:
                contract_error_counts[_contract_error_bucket(error)] += 1
            evidence.append(
                build_logical_refinement_evidence_record(
                    item,
                    stage="logical_solver_upload",
                    evidence_type="negative_case",
                    filter_reason="contract_rejected",
                    iteration=args.iteration,
                    extra_signals=contract,
                )
            )
            continue
        api_filter_rejection = ""
        if args.require_consistency and not _is_truthy(item.get("consistency", False)):
            api_filter_rejection = "consistency_rejected"
            rejected_consistency += 1
        elif args.require_unique_majority and not _is_truthy(item.get("unique_majority", False)):
            api_filter_rejection = "unique_majority_rejected"
            rejected_unique_majority += 1
        elif args.reject_perfect_majority and _is_perfect_majority(item):
            api_filter_rejection = "perfect_majority_rejected"
            rejected_perfect_majority += 1
        if api_filter_rejection:
            filter_reason_counts[api_filter_rejection] += 1
            evidence.append(
                build_logical_refinement_evidence_record(
                    item,
                    stage="logical_solver_upload",
                    evidence_type="negative_case",
                    filter_reason=api_filter_rejection,
                    iteration=args.iteration,
                    extra_signals=contract,
                )
            )
            continue
        score = _to_float(item.get(args.score_key, item.get("score_mean", item.get("score", 0.0))))
        full_puzzle_rate = _to_float(item.get("full_puzzle_rate", 0.0))
        score_rejection = _score_filter_rejection(
            args,
            score=score,
            full_puzzle_rate=full_puzzle_rate,
        )
        if score_rejection:
            rejected_score += 1
            filter_reason_counts[score_rejection] += 1
            evidence.append(
                build_logical_refinement_evidence_record(
                    item,
                    stage="logical_solver_upload",
                    evidence_type="negative_case",
                    filter_reason=score_rejection,
                    iteration=args.iteration,
                    extra_signals={"score": score, "full_puzzle_rate": full_puzzle_rate, **contract},
                )
            )
            continue
        size_frontier_rejection = _size_frontier_filter_rejection(
            args,
            sample,
            full_puzzle_rate,
        )
        if size_frontier_rejection:
            rejected_size_frontier += 1
            filter_reason_counts[size_frontier_rejection] += 1
            evidence.append(
                build_logical_refinement_evidence_record(
                    item,
                    stage="logical_solver_upload",
                    evidence_type="negative_case",
                    filter_reason=size_frontier_rejection,
                    iteration=args.iteration,
                    extra_signals=contract,
                )
            )
            continue
        training_sample = _sample_for_answer_source(args, item, sample)
        if training_sample is None:
            rejected_answer_source += 1
            filter_reason_counts["answer_source_rejected"] += 1
            continue
        record = sample_to_record(training_sample)
        record.update(
            {
                "score": score,
                "p_hat": full_puzzle_rate,
                "consistency": int(_is_truthy(item.get("consistency", False))),
                "majority_count": int(_to_float(item.get("majority_count"), 0.0)),
                "majority_score": _to_float(item.get("majority_score", 0.0)),
                "unique_majority": int(_is_truthy(item.get("unique_majority", False))),
                "answer_source": args.answer_source,
                "cell_accuracy": _to_float(item.get("cell_accuracy", 0.0)),
                "full_puzzle_rate": full_puzzle_rate,
                "parsed_rate": _to_float(item.get("parsed_rate", 0.0)),
                **contract,
            }
        )
        for key, value in item.items():
            if (
                str(key).startswith("skill_")
                or str(key).startswith("source_skill_")
                or str(key).startswith("logical_repair_")
                or str(key).startswith("logical_generation_")
                or str(key) == "logical_blueprint_signature"
            ):
                record[key] = value
        if args.data_source:
            record["data_source"] = args.data_source
        selected.append(record)
        filter_reason_counts["accepted"] += 1
        evidence.append(
            build_logical_refinement_evidence_record(
                item,
                stage="logical_solver_upload",
                evidence_type="positive_anchor",
                filter_reason="accepted",
                iteration=args.iteration,
                extra_signals={"score": score, "full_puzzle_rate": full_puzzle_rate, **contract},
            )
        )

    newly_selected = list(selected)
    pre_dedup_selected_count = len(selected)
    unique_blueprint_signatures = {
        str(record.get("logical_blueprint_signature") or "").strip()
        for record in selected
        if str(record.get("logical_blueprint_signature") or "").strip()
    }
    if args.merge_filtered_output:
        selected = _deduplicate(_load_records(args.filtered_output) + selected)
    else:
        selected = _deduplicate(selected)
    removed_problem_keys = _load_removed_problem_keys(args.removed_problem_output)
    if removed_problem_keys:
        selected = [
            record
            for record in selected
            if _record_key(record) not in removed_problem_keys
        ]
    if args.target_size > 0:
        selection_limit = args.target_size + args.dev_size
        if args.balance_exact_sizes:
            selected = prioritize_exact_sizes(selected, args.required_grid_sizes, selection_limit)
        else:
            selected = selected[:selection_limit]
        train_records, dev_records = split_train_dev(
            selected,
            train_size=args.target_size,
            dev_size=args.dev_size,
        )
    else:
        train_records, dev_records = selected, []

    if args.filtered_output:
        os.makedirs(os.path.dirname(os.path.abspath(args.filtered_output)), exist_ok=True)
        with open(args.filtered_output, "w", encoding="utf-8") as f:
            json.dump(train_records, f, indent=2, ensure_ascii=False)

    evidence_count = append_refinement_evidence(args.refinement_evidence_output, evidence)

    if not train_records and not args.allow_empty:
        raise RuntimeError("No ZebraLogic solver training samples were selected after filtering.")

    if args.update_skill_stats:
        from logical_reasoning.skills import update_logical_skill_stats_from_records

        update_logical_skill_stats_from_records(
            newly_selected,
            path=args.skill_library_path or None,
            iteration=args.iteration,
            min_score=args.min_score,
            max_score=args.max_score,
        )

    dataset_name = args.dataset_name or args.experiment_name
    output_path = os.path.join(storage_path, "datasets", dataset_name)
    if os.path.exists(output_path):
        shutil.rmtree(output_path)
    dataset_splits = {"train": _build_dataset(train_records)}
    if args.dev_size > 0:
        dataset_splits["dev"] = _build_dataset(dev_records)
    DatasetDict(dataset_splits).save_to_disk(output_path)

    if not args.keep_result_files:
        for shard in range(args.num_shards):
            path = _input_path(storage_path, args.experiment_name, shard, args.from_generated)
            try:
                os.remove(path)
            except OSError:
                pass

    print(f"LOGICAL_EVALUATED_COUNT={len(data)}")
    print(f"LOGICAL_PRE_DEDUP_SELECTED_COUNT={pre_dedup_selected_count}")
    print(f"LOGICAL_SELECTED_COUNT={len(train_records)}")
    print(f"LOGICAL_DEV_SELECTED_COUNT={len(dev_records)}")
    print(f"LOGICAL_DUPLICATE_DROPPED_COUNT={max(0, pre_dedup_selected_count - len(_deduplicate(newly_selected)))}")
    print(f"LOGICAL_UNIQUE_BLUEPRINT_SIGNATURE_COUNT={len(unique_blueprint_signatures)}")
    print(f"LOGICAL_CONTRACT_REJECTED_COUNT={rejected_contract}")
    print(f"LOGICAL_SCORE_REJECTED_COUNT={rejected_score}")
    print(f"LOGICAL_CONSISTENCY_REJECTED_COUNT={rejected_consistency}")
    print(f"LOGICAL_UNIQUE_MAJORITY_REJECTED_COUNT={rejected_unique_majority}")
    print(f"LOGICAL_PERFECT_MAJORITY_REJECTED_COUNT={rejected_perfect_majority}")
    print(f"LOGICAL_ANSWER_SOURCE_REJECTED_COUNT={rejected_answer_source}")
    print(f"LOGICAL_SIZE_FRONTIER_REJECTED_COUNT={rejected_size_frontier}")
    print(f"LOGICAL_REPAIR_APPLIED_COUNT={repair_applied}")
    print(
        "LOGICAL_FILTER_REASON_COUNTS="
        + json.dumps(dict(sorted(filter_reason_counts.items())), ensure_ascii=False, sort_keys=True)
    )
    print(
        "LOGICAL_CONTRACT_ERROR_COUNTS="
        + json.dumps(dict(sorted(contract_error_counts.items())), ensure_ascii=False, sort_keys=True)
    )
    print(
        "LOGICAL_GENERATION_MODE_COUNTS="
        + json.dumps(dict(sorted(generation_mode_counts.items())), ensure_ascii=False, sort_keys=True)
    )
    print(
        "LOGICAL_INPUT_MODE_COUNTS="
        + json.dumps(dict(sorted(input_mode_counts.items())), ensure_ascii=False, sort_keys=True)
    )
    print(f"LOGICAL_REMOVED_PROBLEM_TOTAL={len(removed_problem_keys)}")
    print(
        "LOGICAL_OUTPUT_TOKEN_LENGTH_SUMMARY="
        + json.dumps(_length_summary(_collect_output_token_lengths(data)), ensure_ascii=False, sort_keys=True)
    )
    print(f"LOGICAL_REFINEMENT_EVIDENCE_COUNT={evidence_count}")
    print(f"Saved logical dataset to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="")
    parser.add_argument("--experiment_name", type=str, required=True)
    parser.add_argument("--num_shards", type=int, default=8)
    parser.add_argument("--score_key", type=str, default="score_mean")
    parser.add_argument("--min_score", type=float, default=0.25)
    parser.add_argument("--max_score", type=float, default=0.75)
    parser.add_argument(
        "--reject_all_full_pass",
        action="store_true",
        help="Filter only samples whose solver full-puzzle pass rate reaches --full_pass_threshold.",
    )
    parser.add_argument("--full_pass_threshold", type=float, default=1.0)
    parser.add_argument("--disable_score_filter", action="store_true")
    parser.add_argument("--answer_source", choices=("reference", "majority"), default="reference")
    parser.add_argument("--require_consistency", action="store_true")
    parser.add_argument("--require_unique_majority", action="store_true")
    parser.add_argument("--reject_perfect_majority", action="store_true")
    parser.add_argument("--data_source", choices=("skill", "explore"), default="")
    parser.add_argument(
        "--size_frontier_filter",
        action="store_true",
        help="Keep only records whose per-sample frontier signal passes the exact-size threshold.",
    )
    parser.add_argument(
        "--min_size_frontier_signal",
        type=float,
        default=float(os.getenv("LOGICAL_SKILL_SP_MIN_SIZE_FRONTIER_SIGNAL", "0.8")),
    )
    parser.add_argument(
        "--required_grid_sizes",
        type=str,
        default=os.getenv("LOGICAL_SKILL_SP_REQUIRED_GRID_SIZES", ""),
    )
    parser.add_argument(
        "--balance_exact_sizes",
        action="store_true",
        help="Prioritize one record for every required exact size before truncation.",
    )
    parser.add_argument("--filtered_output", type=str, default="")
    parser.add_argument("--merge_filtered_output", action="store_true")
    parser.add_argument("--target_size", type=int, default=0)
    parser.add_argument("--dev_size", type=int, default=0)
    parser.add_argument("--keep_result_files", action="store_true")
    parser.add_argument("--allow_empty", action="store_true")
    parser.add_argument(
        "--from_generated",
        action="store_true",
        help="Read raw generated logical shards instead of solver-evaluated *_results shards.",
    )
    parser.add_argument("--removed_problem_output", type=str, default="")
    parser.add_argument("--update_skill_stats", action="store_true")
    parser.add_argument("--skill_library_path", type=str, default="")
    parser.add_argument("--iteration", type=int, default=None)
    parser.add_argument(
        "--refinement_evidence_output",
        default=os.getenv("LOGICAL_SKILL_SP_REFINEMENT_EVIDENCE_OUTPUT", ""),
    )
    main(parser.parse_args())
