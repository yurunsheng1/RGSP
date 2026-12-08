"""Adaptive Solver retention selected by observed checkpoint forgetting.

The persistent bank contains disjoint diagnostic/training sibling pairs.  A
checkpoint is evaluated only on the diagnostic side.  The Top-K diagnostic
items with the largest historical-best minus current ``p_hat`` select their
training siblings for the next Solver's teacher-forced retention objective.

Round zero has no prior checkpoint from which forgetting can be observed.  It
therefore bootstraps retention with the currently best-solved diagnostic items;
all later rounds use the requested observed-forgetting Top-K rule.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, MutableMapping, Sequence, Tuple

from safe_json import sanitize_for_json
from skill_library.retention import (
    _prepare,
    benchmark_prompt_keys,
    build_cold_start_records,
    exclude_benchmark_overlaps,
)


Record = Dict[str, object]
BANK_VERSION = 1
STATE_VERSION = 1


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write(path: str, payload: object) -> None:
    resolved = Path(path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_name(f"{resolved.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(sanitize_for_json(payload), indent=2, ensure_ascii=False, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, resolved)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read(path: str) -> object:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _number(value: object, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def record_key(record: Mapping[str, object]) -> str:
    system = " ".join(str(record.get("system") or "").split()).casefold()
    user = " ".join(str(record.get("user") or "").split()).casefold()
    return hashlib.sha256(f"{system}\n\n{user}".encode("utf-8", "replace")).hexdigest()


def validate_bank_structure(
    bank: Mapping[str, object],
    *,
    expected_size: int | None = None,
) -> Tuple[List[Record], str]:
    if bank.get("schema_version") != BANK_VERSION:
        raise ValueError("Unsupported forgetting bank schema")
    pairs = bank.get("pairs")
    if not isinstance(pairs, list):
        raise ValueError("Forgetting bank pairs must be a JSON list")
    if expected_size is not None and len(pairs) != expected_size:
        raise ValueError(
            f"Forgetting bank size mismatch: expected {expected_size}, found {len(pairs)}"
        )

    normalized: List[Record] = []
    probe_ids = set()
    probe_keys = set()
    train_keys = set()
    fingerprint_rows = []
    for index, raw_pair in enumerate(pairs):
        if not isinstance(raw_pair, Mapping):
            raise ValueError(f"Invalid forgetting pair at index {index}")
        pair = dict(raw_pair)
        probe_id = str(pair.get("probe_id") or "")
        probe = pair.get("probe")
        train = pair.get("train")
        if not probe_id or probe_id in probe_ids:
            raise ValueError(f"Missing or duplicate forgetting probe id: {probe_id!r}")
        if not isinstance(probe, Mapping) or not isinstance(train, Mapping):
            raise ValueError(f"Invalid probe/train sibling at {probe_id}")
        if probe.get("capability") != train.get("capability"):
            raise ValueError(f"Probe/train capability mismatch at {probe_id}")
        probe_key = record_key(probe)
        train_key = record_key(train)
        if not probe_key or not train_key or probe_key in probe_keys or train_key in train_keys:
            raise ValueError(f"Duplicate or empty forgetting prompt at {probe_id}")
        probe_ids.add(probe_id)
        probe_keys.add(probe_key)
        train_keys.add(train_key)
        normalized.append(pair)
        fingerprint_rows.append(
            [probe_id, str(pair.get("structural_signature") or ""), probe_key, train_key]
        )
    if probe_keys & train_keys:
        raise ValueError("Forgetting probe and training sibling prompts are not disjoint")
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_rows, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return normalized, fingerprint


def build_paired_bank(bank_size: int) -> List[Record]:
    """Build deterministic diagnostic/training siblings without prompt reuse."""

    if bank_size <= 0 or bank_size % 8:
        raise ValueError("Forgetting probe bank size must be positive and divisible by 8")
    generated = build_cold_start_records(bank_size * 2)
    pairs: List[Record] = []
    for index in range(bank_size):
        probe = dict(generated[index])
        train = dict(generated[index + bank_size])
        if probe.get("capability") != train.get("capability"):
            raise RuntimeError(f"Probe/train sibling capability mismatch at index {index}")
        if record_key(probe) == record_key(train):
            raise RuntimeError(f"Probe/train sibling prompt collision at index {index}")
        pairs.append(
            {
                "probe_id": f"forgetting_probe_{index:05d}",
                "structural_signature": str(probe.get("capability") or "unknown"),
                "probe": probe,
                "train": train,
            }
        )
    return pairs


def ensure_bank(
    *,
    bank_path: str,
    bank_size: int,
    api_bank_eval_data_dir: str,
    bfcl_repo_dir: str = "",
) -> Dict[str, object]:
    """Create or fully revalidate a persistent benchmark-disjoint sibling bank."""

    if os.path.exists(bank_path):
        raw_payload = _read(bank_path)
        if not isinstance(raw_payload, dict):
            raise ValueError(f"Unsupported forgetting bank: {bank_path}")
        payload = dict(raw_payload)
    else:
        payload = {
            "schema_version": BANK_VERSION,
            "created_at": _now(),
            "bank_size": bank_size,
            "generator": "paired_synthetic_generic_tool_calls",
            "selection_unit": "diagnostic_probe_to_training_sibling",
            "pairs": build_paired_bank(bank_size),
        }

    pairs, fingerprint = validate_bank_structure(payload, expected_size=bank_size)
    forbidden_prompts, forbidden_users, benchmark_counts = benchmark_prompt_keys(
        api_bank_eval_data_dir=api_bank_eval_data_dir,
        bfcl_repo_dir=bfcl_repo_dir,
    )
    probe_records = [dict(pair["probe"]) for pair in pairs]
    train_records = [dict(pair["train"]) for pair in pairs]
    kept_probes, probe_overlap = exclude_benchmark_overlaps(
        probe_records,
        forbidden_prompt_keys=forbidden_prompts,
        forbidden_user_keys=forbidden_users,
    )
    kept_train, train_overlap = exclude_benchmark_overlaps(
        train_records,
        forbidden_prompt_keys=forbidden_prompts,
        forbidden_user_keys=forbidden_users,
    )
    if len(kept_probes) != bank_size or len(kept_train) != bank_size:
        raise RuntimeError(
            "Forgetting sibling bank overlaps held-out benchmarks: "
            f"probe={probe_overlap}, train={train_overlap}"
        )

    payload.update(
        {
            "schema_version": BANK_VERSION,
            "bank_size": bank_size,
            "bank_fingerprint": fingerprint,
            "last_validated_at": _now(),
            "benchmark_counts": benchmark_counts,
            "benchmark_prompt_count": len(forbidden_prompts),
            "benchmark_user_count": len(forbidden_users),
            "probe_benchmark_overlap": probe_overlap,
            "train_benchmark_overlap": train_overlap,
            "probe_train_prompt_overlap": 0,
            "pairs": pairs,
        }
    )
    _write(bank_path, payload)
    return payload


def prepare_evaluation(
    *,
    bank_path: str,
    bank_size: int,
    api_bank_eval_data_dir: str,
    bfcl_repo_dir: str,
    storage_path: str,
    save_name: str,
    num_shards: int,
) -> Dict[str, object]:
    if num_shards <= 0 or num_shards > 8:
        raise ValueError("Forgetting evaluation shards must be between 1 and 8")
    bank = ensure_bank(
        bank_path=bank_path,
        bank_size=bank_size,
        api_bank_eval_data_dir=api_bank_eval_data_dir,
        bfcl_repo_dir=bfcl_repo_dir,
    )
    shards: List[List[Record]] = [[] for _ in range(num_shards)]
    for index, pair in enumerate(bank["pairs"]):
        probe = dict(pair["probe"])
        probe.update(
            {
                "score": 0,
                "skill_forgetting_probe_id": pair["probe_id"],
                "skill_forgetting_signature": pair["structural_signature"],
            }
        )
        shards[index % num_shards].append(probe)

    generated_dir = Path(storage_path).expanduser().resolve() / "generated_question"
    generated_dir.mkdir(parents=True, exist_ok=True)
    for shard, records in enumerate(shards):
        _write(str(generated_dir / f"{save_name}_{shard}.json"), records)
    return {
        "bank_size": bank_size,
        "num_shards": num_shards,
        "shard_sizes": [len(records) for records in shards],
        "save_name": save_name,
    }


def _collect_scores(
    *,
    bank: Mapping[str, object],
    storage_path: str,
    save_name: str,
    num_shards: int,
) -> Tuple[Dict[str, float], List[str]]:
    key_to_id = {
        record_key(pair["probe"]): str(pair["probe_id"])
        for pair in bank["pairs"]
    }
    scores: Dict[str, float] = {}
    result_paths: List[str] = []
    for shard in range(num_shards):
        path = os.path.join(
            storage_path,
            "generated_question",
            f"{save_name}_{shard}_results.json",
        )
        result_paths.append(path)
        payload = _read(path)
        if not isinstance(payload, list):
            raise ValueError(f"Forgetting result shard must be a JSON list: {path}")
        for item in payload:
            if not isinstance(item, dict):
                continue
            probe_id = key_to_id.get(record_key(item))
            if not probe_id:
                raise RuntimeError(f"Unknown forgetting probe result in {path}")
            if probe_id in scores:
                raise RuntimeError(f"Duplicate forgetting probe result: {probe_id}")
            score = _number(item.get("p_hat", item.get("score")), -1.0)
            if not 0.0 <= score <= 1.0:
                raise RuntimeError(f"Invalid forgetting p_hat for {probe_id}: {score}")
            scores[probe_id] = score
    expected = {str(pair["probe_id"]) for pair in bank["pairs"]}
    missing = sorted(expected - set(scores))
    if missing:
        raise RuntimeError(
            f"Forgetting evaluation is incomplete: {len(scores)}/{len(expected)}; "
            f"first missing={missing[:5]}"
        )
    return scores, result_paths


def _load_state(path: str) -> Dict[str, object]:
    if not os.path.exists(path):
        return {"schema_version": STATE_VERSION, "history": []}
    payload = _read(path)
    if not isinstance(payload, dict) or payload.get("schema_version") != STATE_VERSION:
        raise ValueError(f"Unsupported forgetting retention state: {path}")
    if not isinstance(payload.get("history"), list):
        raise ValueError(f"Invalid forgetting retention history: {path}")
    return payload


def select_forgetting_retention(
    *,
    bank: Mapping[str, object],
    previous_history: Sequence[Mapping[str, object]],
    current_scores: Mapping[str, float],
    top_k: int,
) -> Tuple[List[Record], Dict[str, object]]:
    """Select training siblings by raw observed forgetting, with a v0 bootstrap."""

    pairs = list(bank["pairs"])
    if top_k <= 0 or top_k > len(pairs):
        raise ValueError(f"Top-K must be in [1, {len(pairs)}], got {top_k}")
    prior_scores: Dict[str, List[float]] = {}
    for entry in previous_history:
        values = entry.get("scores", {})
        if not isinstance(values, dict):
            continue
        for probe_id, value in values.items():
            prior_scores.setdefault(str(probe_id), []).append(_number(value))

    rows = []
    for pair in pairs:
        probe_id = str(pair["probe_id"])
        current = _number(current_scores[probe_id])
        observed = prior_scores.get(probe_id, [])
        best_before = max(observed) if observed else current
        forgetting = best_before - current if observed else 0.0
        rows.append(
            {
                "pair": pair,
                "probe_id": probe_id,
                "signature": str(pair.get("structural_signature") or "unknown"),
                "current_p_hat": current,
                "best_before_p_hat": best_before,
                "forgetting": forgetting,
            }
        )

    if previous_history:
        selection_mode = "observed_forgetting_topk"
        rows.sort(
            key=lambda row: (
                -float(row["forgetting"]),
                -float(row["best_before_p_hat"]),
                float(row["current_p_hat"]),
                str(row["probe_id"]),
            )
        )
    else:
        selection_mode = "v0_acquired_capability_bootstrap"
        rows.sort(key=lambda row: (-float(row["current_p_hat"]), str(row["probe_id"])))

    selected_rows = rows[:top_k]
    selected: List[Record] = []
    for rank, row in enumerate(selected_rows, 1):
        prepared = _prepare([row["pair"]["train"]], "forgetting_topk")
        if len(prepared) != 1:
            raise RuntimeError(f"Invalid training sibling for {row['probe_id']}")
        record = prepared[0]
        record.update(
            {
                "forgetting_probe_id": row["probe_id"],
                "forgetting_structural_signature": row["signature"],
                "forgetting_selection_mode": selection_mode,
                "forgetting_selection_rank": rank,
                "forgetting_best_before_p_hat": row["best_before_p_hat"],
                "forgetting_current_p_hat": row["current_p_hat"],
                "forgetting_score": row["forgetting"],
            }
        )
        selected.append(record)

    diagnostics = {
        "selection_mode": selection_mode,
        "bank_positive_forgetting_count": sum(float(row["forgetting"]) > 0 for row in rows),
        "selected_positive_forgetting_count": sum(
            float(row["forgetting"]) > 0 for row in selected_rows
        ),
        "selected_mean_forgetting": (
            sum(float(row["forgetting"]) for row in selected_rows) / len(selected_rows)
        ),
        "selected_max_forgetting": max(float(row["forgetting"]) for row in selected_rows),
        "selected_min_forgetting": min(float(row["forgetting"]) for row in selected_rows),
        "selected_signature_counts": dict(
            sorted(Counter(str(row["signature"]) for row in selected_rows).items())
        ),
        "selected_probe_ids": [str(row["probe_id"]) for row in selected_rows],
    }
    return selected, diagnostics


def record_and_select(
    *,
    bank_path: str,
    state_path: str,
    storage_path: str,
    save_name: str,
    num_shards: int,
    num_samples: int,
    iteration: int,
    model_path: str,
    top_k: int,
    output_path: str,
    report_path: str,
    remove_result_files: bool = True,
) -> Dict[str, object]:
    raw_bank = _read(bank_path)
    if not isinstance(raw_bank, dict):
        raise ValueError(f"Unsupported forgetting bank: {bank_path}")
    pairs, fingerprint = validate_bank_structure(raw_bank)
    bank = dict(raw_bank)
    bank["pairs"] = pairs
    if bank.get("bank_fingerprint") != fingerprint:
        raise RuntimeError("Forgetting bank changed after its held-out validation")
    for audit_key in ("probe_benchmark_overlap", "train_benchmark_overlap"):
        audit = bank.get(audit_key)
        if not isinstance(audit, Mapping) or int(audit.get("total_excluded", -1)) != 0:
            raise RuntimeError(f"Forgetting bank lacks a clean held-out audit: {audit_key}")

    scores, result_paths = _collect_scores(
        bank=bank,
        storage_path=storage_path,
        save_name=save_name,
        num_shards=num_shards,
    )
    state = _load_state(state_path)
    stored_fingerprint = state.get("bank_fingerprint")
    if state["history"] and stored_fingerprint != fingerprint:
        raise RuntimeError("Forgetting state belongs to a different probe bank")

    previous_history: List[Record] = []
    previous_iterations = set()
    for raw_entry in state["history"]:
        if not isinstance(raw_entry, Mapping):
            raise RuntimeError("Invalid forgetting history entry")
        entry = dict(raw_entry)
        entry_iteration = int(entry.get("iteration", -1))
        if entry_iteration < 0 or entry_iteration > int(iteration):
            raise RuntimeError(
                f"Forgetting history is not causal: state iteration={entry_iteration}, "
                f"current iteration={iteration}"
            )
        if entry_iteration == int(iteration):
            continue
        if entry_iteration in previous_iterations:
            raise RuntimeError(f"Duplicate forgetting history iteration: {entry_iteration}")
        previous_iterations.add(entry_iteration)
        previous_history.append(entry)
    expected_iterations = set(range(int(iteration)))
    if previous_iterations != expected_iterations:
        raise RuntimeError(
            "Forgetting history is incomplete: "
            f"expected={sorted(expected_iterations)} found={sorted(previous_iterations)}"
        )
    previous_history.sort(key=lambda entry: int(entry["iteration"]))

    selected, diagnostics = select_forgetting_retention(
        bank=bank,
        previous_history=previous_history,
        current_scores=scores,
        top_k=top_k,
    )
    canonical_model_path = os.path.realpath(os.path.abspath(os.path.expanduser(model_path)))
    history = previous_history + [
        {
            "iteration": int(iteration),
            "model_path": canonical_model_path,
            "num_samples": int(num_samples),
            "recorded_at": _now(),
            "scores": dict(sorted(scores.items())),
        }
    ]
    canonical_bank_path = os.path.realpath(os.path.abspath(os.path.expanduser(bank_path)))
    state.update(
        {
            "schema_version": STATE_VERSION,
            "bank_path": canonical_bank_path,
            "bank_fingerprint": fingerprint,
            "history": history,
            "historical_best": {
                probe_id: max(_number(entry["scores"].get(probe_id)) for entry in history)
                for probe_id in scores
            },
        }
    )
    _write(state_path, state)
    _write(output_path, selected)
    train_overlap = bank["train_benchmark_overlap"]
    report = {
        "mode": "adaptive_forgetting_aware_topk",
        "formula": (
            "TopK current p_hat bootstrap"
            if not previous_history
            else "max_{t<r} p_hat_j^(t) - p_hat_j^(r)"
        ),
        "iteration": int(iteration),
        "model_path": canonical_model_path,
        "bank_path": canonical_bank_path,
        "bank_fingerprint": fingerprint,
        "bank_size": len(bank["pairs"]),
        "top_k": int(top_k),
        "num_samples": int(num_samples),
        "history_length": len(history),
        "prior_history_length": len(previous_history),
        "current_mean_p_hat": sum(scores.values()) / len(scores),
        "probe_train_prompt_overlap": int(bank.get("probe_train_prompt_overlap", -1)),
        "selected_benchmark_overlap": int(train_overlap["total_excluded"]),
        "output_path": os.path.abspath(os.path.expanduser(output_path)),
        "state_path": os.path.abspath(os.path.expanduser(state_path)),
        **diagnostics,
    }
    _write(report_path, report)
    if remove_result_files:
        for path in result_paths:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Adaptive forgetting-aware Solver retention")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare-eval")
    prepare.add_argument("--bank-path", required=True)
    prepare.add_argument("--bank-size", type=int, default=2048)
    prepare.add_argument("--api-bank-eval-data-dir", required=True)
    prepare.add_argument("--bfcl-repo-dir", default=os.getenv("BFCL_REPO_DIR", ""))
    prepare.add_argument("--storage-path", required=True)
    prepare.add_argument("--save-name", required=True)
    prepare.add_argument("--num-shards", type=int, default=8)

    select = subparsers.add_parser("record-select")
    select.add_argument("--bank-path", required=True)
    select.add_argument("--state-path", required=True)
    select.add_argument("--storage-path", required=True)
    select.add_argument("--save-name", required=True)
    select.add_argument("--num-shards", type=int, default=8)
    select.add_argument("--num-samples", type=int, required=True)
    select.add_argument("--iteration", type=int, required=True)
    select.add_argument("--model-path", required=True)
    select.add_argument("--top-k", type=int, default=256)
    select.add_argument("--output-path", required=True)
    select.add_argument("--report-path", required=True)
    select.add_argument("--keep-result-files", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "prepare-eval":
        report = prepare_evaluation(
            bank_path=args.bank_path,
            bank_size=args.bank_size,
            api_bank_eval_data_dir=args.api_bank_eval_data_dir,
            bfcl_repo_dir=args.bfcl_repo_dir,
            storage_path=args.storage_path,
            save_name=args.save_name,
            num_shards=args.num_shards,
        )
        print(f"FORGETTING_BANK_SIZE={report['bank_size']}")
        print(f"FORGETTING_EVAL_SAVE_NAME={report['save_name']}")
    elif args.command == "record-select":
        report = record_and_select(
            bank_path=args.bank_path,
            state_path=args.state_path,
            storage_path=args.storage_path,
            save_name=args.save_name,
            num_shards=args.num_shards,
            num_samples=args.num_samples,
            iteration=args.iteration,
            model_path=args.model_path,
            top_k=args.top_k,
            output_path=args.output_path,
            report_path=args.report_path,
            remove_result_files=not args.keep_result_files,
        )
        print(f"FORGETTING_RETENTION_MODE={report['selection_mode']}")
        print(f"FORGETTING_RETENTION_SIZE={report['top_k']}")
        print(
            "FORGETTING_RETENTION_POSITIVE="
            f"{report['selected_positive_forgetting_count']}"
        )
        print(f"FORGETTING_RETENTION_REPORT={os.path.abspath(args.report_path)}")


if __name__ == "__main__":
    main()
