"""Predictive signed-Lookahead retention for tool-call Solver training.

The module maintains a benchmark-disjoint reservoir of examples that the
current Solver has solved reliably.  It discovers balanced groups without
handwritten capability labels, evaluates acquired examples under the current
and future Solver, and selects those same examples for retention by the
negative part of a plastic-only shadow update:

    vulnerability_j = max(0, p_pre_j - p_shadow_j).

The first implementation intentionally uses deterministic prompt/target
feature sketches for automatic clustering.  Full per-sample parameter-gradient
sketches would require an additional backward pass per reservoir item and are
therefore left as an explicit future backend rather than being misreported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from safe_json import sanitize_for_json
from skill_library.forgetting_retention import record_key
from skill_library.retention import (
    _prepare,
    benchmark_prompt_keys,
    exclude_benchmark_overlaps,
)


Record = Dict[str, object]
RESERVOIR_VERSION = 1
BANK_VERSION = 1
CLUSTER_BACKEND = "hashed_prompt_target_feature_v1"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read(path: str) -> object:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_list(path: str) -> List[Record]:
    payload = _read(path)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON list: {path}")
    return [dict(item) for item in payload if isinstance(item, Mapping)]


def _write(path: str, payload: object) -> None:
    resolved = Path(path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_name(f"{resolved.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(sanitize_for_json(payload), ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, resolved)
    finally:
        if temporary.exists():
            temporary.unlink()


def _number(value: object, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _truthy(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _empty_answer(answer: object) -> bool:
    return answer in (None, "", "None", {})


def _answer(item: Mapping[str, object], answer_source: str) -> object:
    if answer_source == "majority":
        return item.get("majority_answer", item.get("answer"))
    if answer_source == "reference":
        return item.get("reference_answer", item.get("answer"))
    if answer_source == "answer":
        return item.get("answer")
    raise ValueError(f"Unsupported answer source: {answer_source}")


def _reservoir_payload(path: str) -> Dict[str, object]:
    if not os.path.exists(path):
        return {
            "schema_version": RESERVOIR_VERSION,
            "created_at": _now(),
            "cluster_backend": CLUSTER_BACKEND,
            "records": [],
        }
    payload = _read(path)
    if not isinstance(payload, dict) or payload.get("schema_version") != RESERVOIR_VERSION:
        raise ValueError(f"Unsupported predictive-retention reservoir: {path}")
    if not isinstance(payload.get("records"), list):
        raise ValueError(f"Invalid predictive-retention reservoir records: {path}")
    return dict(payload)


def harvest_results(
    *,
    storage_path: str,
    save_name: str,
    num_shards: int,
    answer_source: str,
    tau_known: float,
    source_round: int,
    reservoir_path: str,
    max_size: int,
    api_bank_eval_data_dir: str,
    bfcl_repo_dir: str = "",
    require_consistency: bool = True,
    require_unique_majority: bool = False,
) -> Dict[str, object]:
    """Merge independently scored, reliably solved records into the reservoir."""

    if num_shards <= 0 or num_shards > 8:
        raise ValueError("num_shards must be in [1, 8]")
    if not 0.0 <= tau_known <= 1.0:
        raise ValueError("tau_known must be in [0, 1]")
    if max_size < 0:
        raise ValueError("max_size must be non-negative")

    candidates: List[Record] = []
    for shard in range(num_shards):
        path = os.path.join(storage_path, "generated_question", f"{save_name}_{shard}_results.json")
        for item in _read_list(path):
            p_hat = _number(item.get("p_hat", item.get("score")), -1.0)
            if p_hat < tau_known or p_hat > 1.0:
                continue
            if require_consistency and not _truthy(item.get("consistency")):
                continue
            if require_unique_majority and not _truthy(item.get("unique_majority")):
                continue
            answer = _answer(item, answer_source)
            if _empty_answer(answer):
                continue
            record: Record = {
                "system": str(item.get("system") or ""),
                "user": str(item.get("user") or ""),
                "answer": answer,
                "p_when_acquired": p_hat,
                "source_round": int(source_round),
                "source_name": save_name,
                "answer_source": answer_source,
                "total_samples_when_acquired": int(item.get("total_samples", 0) or 0),
            }
            for key in (
                "skill_id",
                "skill_name",
                "skill_description",
                "data_source",
                "sample_contract",
                "tool_call_format",
            ):
                if item.get(key) not in (None, ""):
                    record[key] = item[key]
            if record_key(record):
                candidates.append(record)

    forbidden_prompts, forbidden_users, benchmark_counts = benchmark_prompt_keys(
        api_bank_eval_data_dir=api_bank_eval_data_dir,
        bfcl_repo_dir=bfcl_repo_dir,
    )
    candidates, overlap = exclude_benchmark_overlaps(
        candidates,
        forbidden_prompt_keys=forbidden_prompts,
        forbidden_user_keys=forbidden_users,
    )

    payload = _reservoir_payload(reservoir_path)
    merged: Dict[str, Record] = {}
    for raw in list(payload["records"]) + candidates:
        if not isinstance(raw, Mapping):
            continue
        item = dict(raw)
        key = record_key(item)
        if not key:
            continue
        old = merged.get(key)
        if old is None or _number(item.get("p_when_acquired")) > _number(old.get("p_when_acquired")):
            merged[key] = item
    records = list(merged.values())
    records, reservoir_overlap = exclude_benchmark_overlaps(
        records,
        forbidden_prompt_keys=forbidden_prompts,
        forbidden_user_keys=forbidden_users,
    )
    records.sort(
        key=lambda item: hashlib.sha256(record_key(item).encode("utf-8")).hexdigest()
    )
    if max_size > 0:
        records = records[:max_size]

    payload.update(
        {
            "schema_version": RESERVOIR_VERSION,
            "updated_at": _now(),
            "cluster_backend": CLUSTER_BACKEND,
            "tau_known": tau_known,
            "capacity_policy": "deterministic_uniform_hash_over_deduplicated_acquired_samples",
            "reservoir_revalidation_overlap": reservoir_overlap,
            "records": records,
            "last_harvest": {
                "save_name": save_name,
                "source_round": int(source_round),
                "accepted_before_dedup": len(candidates),
                "benchmark_overlap": overlap,
                "benchmark_counts": benchmark_counts,
            },
        }
    )
    _write(reservoir_path, payload)
    return {
        "accepted": len(candidates),
        "reservoir_size": len(records),
        "benchmark_overlap": overlap,
        "reservoir_path": str(Path(reservoir_path).expanduser().resolve()),
    }


_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


def _feature_tokens(record: Mapping[str, object]) -> List[str]:
    answer = record.get("answer")
    if not isinstance(answer, str):
        answer = json.dumps(answer, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    text = "\n".join(
        [str(record.get("system") or ""), str(record.get("user") or ""), str(answer or "")]
    ).casefold()
    words = _TOKEN_RE.findall(text)
    tokens = [f"w:{word}" for word in words]
    tokens.extend(f"b:{words[index]}::{words[index + 1]}" for index in range(len(words) - 1))
    compact = " ".join(text.split())
    tokens.extend(f"c:{compact[index:index + 3]}" for index in range(max(0, len(compact) - 2)))
    return tokens


def feature_sketch(record: Mapping[str, object], dimension: int) -> np.ndarray:
    if dimension <= 0:
        raise ValueError("feature dimension must be positive")
    vector = np.zeros(dimension, dtype=np.float32)
    for token in _feature_tokens(record):
        digest = hashlib.sha256(token.encode("utf-8", "replace")).digest()
        index = int.from_bytes(digest[:8], "big") % dimension
        sign = 1.0 if digest[8] & 1 else -1.0
        vector[index] += sign
    norm = float(np.linalg.norm(vector))
    if norm > 0.0:
        vector /= norm
    return vector


def balanced_cluster(
    records: Sequence[Mapping[str, object]],
    *,
    num_clusters: int,
    dimension: int,
    seed: int,
    iterations: int = 12,
) -> Tuple[List[int], np.ndarray]:
    """Deterministic capacity-balanced spherical clustering."""

    count = len(records)
    if num_clusters <= 0 or count < num_clusters:
        raise ValueError(f"Need at least {num_clusters} records for balanced clustering, got {count}")
    vectors = np.stack([feature_sketch(record, dimension) for record in records])
    keys = [record_key(record) for record in records]
    first = int(seed) % count
    selected = [first]
    while len(selected) < num_clusters:
        similarity = vectors @ vectors[selected].T
        nearest = similarity.max(axis=1)
        nearest[selected] = np.inf
        candidate = min(
            (index for index in range(count) if index not in selected),
            key=lambda index: (float(nearest[index]), keys[index]),
        )
        selected.append(candidate)
    centroids = vectors[selected].copy()
    labels = np.zeros(count, dtype=np.int64)
    base, extra = divmod(count, num_clusters)
    capacities = [base + (1 if cluster < extra else 0) for cluster in range(num_clusters)]

    for _ in range(max(1, iterations)):
        similarities = vectors @ centroids.T
        sorted_scores = np.sort(similarities, axis=1)
        margins = sorted_scores[:, -1] - sorted_scores[:, -2] if num_clusters > 1 else sorted_scores[:, -1]
        order = sorted(range(count), key=lambda index: (-float(margins[index]), keys[index]))
        remaining = list(capacities)
        new_labels = np.full(count, -1, dtype=np.int64)
        for index in order:
            available = [cluster for cluster in range(num_clusters) if remaining[cluster] > 0]
            cluster = max(available, key=lambda value: (float(similarities[index, value]), -value))
            new_labels[index] = cluster
            remaining[cluster] -= 1
        new_centroids = np.zeros_like(centroids)
        for cluster in range(num_clusters):
            members = vectors[new_labels == cluster]
            centroid = members.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 0.0:
                centroid /= norm
            new_centroids[cluster] = centroid
        converged = np.array_equal(labels, new_labels)
        labels, centroids = new_labels, new_centroids
        if converged:
            break

    # Canonicalize cluster ids so reports are deterministic across process order.
    fingerprints = [hashlib.sha256(np.round(row, 6).tobytes()).hexdigest() for row in centroids]
    canonical = {old: new for new, old in enumerate(sorted(range(num_clusters), key=lambda i: fingerprints[i]))}
    labels = np.asarray([canonical[int(value)] for value in labels], dtype=np.int64)
    centroids = np.stack([centroids[old] for old in sorted(range(num_clusters), key=lambda i: fingerprints[i])])
    return [int(value) for value in labels], centroids


def _avoid_keys(paths: Sequence[str]) -> set[str]:
    keys: set[str] = set()
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        payload = _read(path)
        if not isinstance(payload, list):
            continue
        for item in payload:
            if not isinstance(item, Mapping):
                continue
            canonical_key = str(item.get("retention_record_key") or "")
            if canonical_key:
                keys.add(canonical_key)
            elif item.get("system") not in (None, "") or item.get("user") not in (None, ""):
                keys.add(record_key(item))
    keys.discard("")
    return keys


def build_bank(
    *,
    reservoir_path: str,
    bank_path: str,
    pair_count: int,
    num_clusters: int,
    feature_dimension: int,
    seed: int,
    avoid_paths: Sequence[str],
    api_bank_eval_data_dir: str,
    bfcl_repo_dir: str = "",
) -> Dict[str, object]:
    if pair_count <= 0 or num_clusters <= 0 or pair_count % num_clusters:
        raise ValueError("pair_count must be positive and divisible by num_clusters")
    payload = _reservoir_payload(reservoir_path)
    records = [dict(item) for item in payload["records"] if isinstance(item, Mapping)]
    avoid = _avoid_keys(avoid_paths)
    records = [record for record in records if record_key(record) not in avoid]
    forbidden_prompts, forbidden_users, benchmark_counts = benchmark_prompt_keys(
        api_bank_eval_data_dir=api_bank_eval_data_dir,
        bfcl_repo_dir=bfcl_repo_dir,
    )
    records, overlap = exclude_benchmark_overlaps(
        records,
        forbidden_prompt_keys=forbidden_prompts,
        forbidden_user_keys=forbidden_users,
    )
    required = pair_count
    if len(records) < required:
        raise RuntimeError(
            f"Predictive retention needs {required} benchmark-disjoint acquired records "
            f"for a {pair_count}-sample scoring bank, found {len(records)}"
        )
    labels, centroids = balanced_cluster(
        records,
        num_clusters=num_clusters,
        dimension=feature_dimension,
        seed=seed,
    )
    grouped: Dict[int, List[Record]] = defaultdict(list)
    for record, label in zip(records, labels):
        grouped[label].append(record)
    pairs_per_cluster = pair_count // num_clusters
    pairs: List[Record] = []
    used_keys: set[str] = set()
    for cluster in range(num_clusters):
        values = grouped[cluster]
        values.sort(
            key=lambda item: hashlib.sha256(
                f"{seed}:{cluster}:{record_key(item)}".encode("utf-8")
            ).hexdigest()
        )
        need = pairs_per_cluster
        if len(values) < need:
            raise RuntimeError(
                f"Automatic cluster {cluster} has {len(values)} records, needs {need}"
            )
        values = values[:need]
        for local_index, sample in enumerate(values):
            sample_key = record_key(sample)
            if not sample_key or sample_key in used_keys:
                raise RuntimeError("Predictive scoring bank contains duplicate samples")
            used_keys.add(sample_key)
            pairs.append(
                {
                    "probe_id": f"predictive_c{cluster:02d}_{local_index:04d}",
                    "cluster_id": cluster,
                    "probe": sample,
                    "train": sample,
                }
            )
    fingerprint_rows = [
        [pair["probe_id"], pair["cluster_id"], record_key(pair["probe"]), record_key(pair["train"])]
        for pair in pairs
    ]
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_rows, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    bank = {
        "schema_version": BANK_VERSION,
        "created_at": _now(),
        "round_seed": int(seed),
        "cluster_backend": CLUSTER_BACKEND,
        "feature_dimension": int(feature_dimension),
        "pair_count": len(pairs),
        "num_clusters": int(num_clusters),
        "pairs_per_cluster": int(pairs_per_cluster),
        "selection_training_relation": "same_acquired_sample",
        "bank_fingerprint": fingerprint,
        "reservoir_path": str(Path(reservoir_path).expanduser().resolve()),
        "reservoir_candidates_after_exclusion": len(records),
        "avoid_record_count": len(avoid),
        "benchmark_overlap": overlap,
        "benchmark_counts": benchmark_counts,
        "cluster_sizes_before_pairing": {str(key): len(value) for key, value in sorted(grouped.items())},
        "centroid_fingerprints": [hashlib.sha256(np.round(row, 6).tobytes()).hexdigest() for row in centroids],
        "pairs": pairs,
    }
    _write(bank_path, bank)
    return bank


def _bank(path: str) -> Dict[str, object]:
    payload = _read(path)
    if not isinstance(payload, dict) or payload.get("schema_version") != BANK_VERSION:
        raise ValueError(f"Unsupported predictive retention bank: {path}")
    pairs = payload.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError(f"Predictive retention bank has no pairs: {path}")
    probe_keys, train_keys, ids = set(), set(), set()
    for pair in pairs:
        if not isinstance(pair, Mapping):
            raise ValueError("Invalid predictive retention pair")
        probe_id = str(pair.get("probe_id") or "")
        probe, train = pair.get("probe"), pair.get("train")
        if not probe_id or probe_id in ids or not isinstance(probe, Mapping) or not isinstance(train, Mapping):
            raise ValueError("Malformed or duplicate predictive retention pair")
        if record_key(probe) != record_key(train):
            raise ValueError("Predictive retention must train the acquired sample it scored")
        ids.add(probe_id)
        probe_keys.add(record_key(probe))
        train_keys.add(record_key(train))
    if "" in probe_keys or "" in train_keys or len(probe_keys) != len(pairs) or len(train_keys) != len(pairs):
        raise ValueError("Predictive retention bank contains empty or duplicate prompts")
    if probe_keys != train_keys:
        raise ValueError("Predictive retention score/train sample sets differ")
    return dict(payload)


def prepare_eval(*, bank_path: str, storage_path: str, save_name: str, num_shards: int) -> Dict[str, object]:
    if num_shards <= 0 or num_shards > 8:
        raise ValueError("num_shards must be in [1, 8]")
    bank = _bank(bank_path)
    shards: List[List[Record]] = [[] for _ in range(num_shards)]
    for index, pair in enumerate(bank["pairs"]):
        probe = dict(pair["probe"])
        probe.update(
            {
                "score": 0,
                "predictive_probe_id": pair["probe_id"],
                "predictive_cluster_id": pair["cluster_id"],
            }
        )
        shards[index % num_shards].append(probe)
    generated = Path(storage_path).expanduser().resolve() / "generated_question"
    for shard, records in enumerate(shards):
        _write(str(generated / f"{save_name}_{shard}.json"), records)
    return {"probe_count": len(bank["pairs"]), "shard_sizes": [len(value) for value in shards]}


def _scores(*, bank: Mapping[str, object], storage_path: str, save_name: str, num_shards: int, num_samples: int) -> Tuple[Dict[str, float], List[str]]:
    key_to_id = {record_key(pair["probe"]): str(pair["probe_id"]) for pair in bank["pairs"]}
    scores: Dict[str, float] = {}
    result_paths: List[str] = []
    for shard in range(num_shards):
        path = os.path.join(storage_path, "generated_question", f"{save_name}_{shard}_results.json")
        result_paths.append(path)
        for item in _read_list(path):
            probe_id = key_to_id.get(record_key(item))
            if not probe_id or probe_id in scores:
                raise RuntimeError(f"Unknown or duplicate predictive probe result in {path}")
            p_hat = _number(item.get("p_hat", item.get("score")), -1.0)
            total = int(item.get("total_samples", 0) or 0)
            if not 0.0 <= p_hat <= 1.0 or total != num_samples:
                raise RuntimeError(
                    f"Invalid predictive score for {probe_id}: p_hat={p_hat}, samples={total}/{num_samples}"
                )
            scores[probe_id] = p_hat
    expected = {str(pair["probe_id"]) for pair in bank["pairs"]}
    missing = sorted(expected - set(scores))
    if missing:
        raise RuntimeError(f"Predictive scoring incomplete: {len(scores)}/{len(expected)}")
    return scores, result_paths


def record_pre(
    *,
    bank_path: str,
    storage_path: str,
    save_name: str,
    num_shards: int,
    num_samples: int,
    model_path: str,
    remove_result_files: bool,
) -> Dict[str, object]:
    bank = _bank(bank_path)
    scores, result_paths = _scores(
        bank=bank,
        storage_path=storage_path,
        save_name=save_name,
        num_shards=num_shards,
        num_samples=num_samples,
    )
    for pair in bank["pairs"]:
        pair["pre_p_hat"] = scores[str(pair["probe_id"])]
    bank.update(
        {
            "pre_model_path": str(Path(model_path).expanduser().resolve()),
            "pre_num_samples": int(num_samples),
            "pre_recorded_at": _now(),
            "pre_mean_p_hat": sum(scores.values()) / len(scores),
        }
    )
    _write(bank_path, bank)
    if remove_result_files:
        for path in result_paths:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
    return {"probe_count": len(scores), "mean_p_hat": bank["pre_mean_p_hat"]}


def record_shadow_select(
    *,
    bank_path: str,
    storage_path: str,
    save_name: str,
    num_shards: int,
    num_samples: int,
    shadow_model_path: str,
    shadow_steps: int,
    per_cluster_quota: int,
    total_budget: int,
    output_path: str,
    report_path: str,
    remove_result_files: bool,
) -> Dict[str, object]:
    bank = _bank(bank_path)
    pre_model = str(bank.get("pre_model_path") or "")
    if not pre_model or int(bank.get("pre_num_samples", 0) or 0) != num_samples:
        raise RuntimeError("Predictive bank has no matching independent pre-score")
    resolved_shadow = str(Path(shadow_model_path).expanduser().resolve())
    if os.path.realpath(pre_model) == os.path.realpath(resolved_shadow):
        raise RuntimeError("Shadow model must be distinct from the pre-training Solver")
    if shadow_steps <= 0:
        raise ValueError("shadow_steps must be positive")
    shadow_scores, result_paths = _scores(
        bank=bank,
        storage_path=storage_path,
        save_name=save_name,
        num_shards=num_shards,
        num_samples=num_samples,
    )
    rows: List[Record] = []
    for pair in bank["pairs"]:
        probe_id = str(pair["probe_id"])
        pre = _number(pair.get("pre_p_hat"), -1.0)
        shadow = shadow_scores[probe_id]
        if pre < 0.0:
            raise RuntimeError(f"Missing predictive pre-score for {probe_id}")
        delta = shadow - pre
        rows.append(
            {
                "pair": pair,
                "probe_id": probe_id,
                "cluster_id": int(pair["cluster_id"]),
                "pre_p_hat": pre,
                "shadow_p_hat": shadow,
                "signed_delta": delta,
                "negative_lookahead": max(0.0, -delta),
            }
        )
    selected_rows: List[Record] = []
    for cluster in range(int(bank["num_clusters"])):
        values = [row for row in rows if int(row["cluster_id"]) == cluster]
        values.sort(
            key=lambda row: (
                -float(row["negative_lookahead"]),
                -float(row["pre_p_hat"]),
                str(row["probe_id"]),
            )
        )
        selected_rows.extend(values[:per_cluster_quota])
    selected_ids = {str(row["probe_id"]) for row in selected_rows}
    if len(selected_rows) < total_budget:
        remaining = [row for row in rows if str(row["probe_id"]) not in selected_ids]
        remaining.sort(
            key=lambda row: (
                -float(row["negative_lookahead"]),
                -float(row["pre_p_hat"]),
                str(row["probe_id"]),
            )
        )
        selected_rows.extend(remaining[: total_budget - len(selected_rows)])
    if len(selected_rows) != total_budget:
        raise RuntimeError(
            f"Predictive retention selected {len(selected_rows)}/{total_budget} records"
        )
    selected: List[Record] = []
    for rank, row in enumerate(selected_rows, 1):
        prepared = _prepare([row["pair"]["train"]], "predictive_signed_lookahead")
        if len(prepared) != 1:
            raise RuntimeError(f"Invalid predictive training sibling for {row['probe_id']}")
        item = prepared[0]
        item.update(
            {
                "predictive_probe_id": row["probe_id"],
                "predictive_cluster_id": row["cluster_id"],
                "predictive_selection_rank": rank,
                "predictive_pre_p_hat": row["pre_p_hat"],
                "predictive_shadow_p_hat": row["shadow_p_hat"],
                "predictive_signed_delta": row["signed_delta"],
                "predictive_negative_lookahead": row["negative_lookahead"],
            }
        )
        selected.append(item)
    _write(output_path, selected)
    report = {
        "mode": "predictive_signed_lookahead",
        "formula": "max(0, p_pre - p_shadow)",
        "created_at": _now(),
        "cluster_backend": bank["cluster_backend"],
        "bank_fingerprint": bank["bank_fingerprint"],
        "pre_model_path": pre_model,
        "shadow_model_path": resolved_shadow,
        "shadow_steps": int(shadow_steps),
        "num_samples": int(num_samples),
        "num_clusters": int(bank["num_clusters"]),
        "per_cluster_quota": int(per_cluster_quota),
        "retention_budget": int(total_budget),
        "retention_size": len(selected),
        "bank_positive_vulnerability_count": sum(float(row["negative_lookahead"]) > 0.0 for row in rows),
        "selected_positive_vulnerability_count": sum(float(row["negative_lookahead"]) > 0.0 for row in selected_rows),
        "selected_cluster_counts": dict(sorted(Counter(str(row["cluster_id"]) for row in selected_rows).items())),
        "selected_mean_negative_lookahead": sum(float(row["negative_lookahead"]) for row in selected_rows) / len(selected_rows),
        "selected_max_negative_lookahead": max(float(row["negative_lookahead"]) for row in selected_rows),
        "selected_min_negative_lookahead": min(float(row["negative_lookahead"]) for row in selected_rows),
        "selected": [
            {
                key: row[key]
                for key in (
                    "probe_id",
                    "cluster_id",
                    "pre_p_hat",
                    "shadow_p_hat",
                    "signed_delta",
                    "negative_lookahead",
                )
            }
            for row in selected_rows
        ],
        "output_path": str(Path(output_path).expanduser().resolve()),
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
    parser = argparse.ArgumentParser(description="Predictive signed-Lookahead retention")
    commands = parser.add_subparsers(dest="command", required=True)

    harvest = commands.add_parser("harvest-results")
    harvest.add_argument("--storage-path", required=True)
    harvest.add_argument("--save-name", required=True)
    harvest.add_argument("--num-shards", type=int, required=True)
    harvest.add_argument("--answer-source", choices=("majority", "reference", "answer"), required=True)
    harvest.add_argument("--tau-known", type=float, required=True)
    harvest.add_argument("--source-round", type=int, required=True)
    harvest.add_argument("--reservoir-path", required=True)
    harvest.add_argument("--max-size", type=int, required=True)
    harvest.add_argument("--api-bank-eval-data-dir", required=True)
    harvest.add_argument("--bfcl-repo-dir", default="")
    harvest.add_argument("--allow-inconsistent", action="store_true")
    harvest.add_argument("--require-unique-majority", action="store_true")

    build = commands.add_parser("build-bank")
    build.add_argument("--reservoir-path", required=True)
    build.add_argument("--bank-path", required=True)
    build.add_argument("--pair-count", type=int, required=True)
    build.add_argument("--num-clusters", type=int, required=True)
    build.add_argument("--feature-dimension", type=int, required=True)
    build.add_argument("--seed", type=int, required=True)
    build.add_argument("--avoid-path", action="append", default=[])
    build.add_argument("--api-bank-eval-data-dir", required=True)
    build.add_argument("--bfcl-repo-dir", default="")

    prepare = commands.add_parser("prepare-eval")
    prepare.add_argument("--bank-path", required=True)
    prepare.add_argument("--storage-path", required=True)
    prepare.add_argument("--save-name", required=True)
    prepare.add_argument("--num-shards", type=int, required=True)

    pre = commands.add_parser("record-pre")
    pre.add_argument("--bank-path", required=True)
    pre.add_argument("--storage-path", required=True)
    pre.add_argument("--save-name", required=True)
    pre.add_argument("--num-shards", type=int, required=True)
    pre.add_argument("--num-samples", type=int, required=True)
    pre.add_argument("--model-path", required=True)
    pre.add_argument("--remove-result-files", action="store_true")

    shadow = commands.add_parser("record-shadow-select")
    shadow.add_argument("--bank-path", required=True)
    shadow.add_argument("--storage-path", required=True)
    shadow.add_argument("--save-name", required=True)
    shadow.add_argument("--num-shards", type=int, required=True)
    shadow.add_argument("--num-samples", type=int, required=True)
    shadow.add_argument("--shadow-model-path", required=True)
    shadow.add_argument("--shadow-steps", type=int, required=True)
    shadow.add_argument("--per-cluster-quota", type=int, required=True)
    shadow.add_argument("--total-budget", type=int, required=True)
    shadow.add_argument("--output-path", required=True)
    shadow.add_argument("--report-path", required=True)
    shadow.add_argument("--remove-result-files", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "harvest-results":
        report = harvest_results(
            storage_path=args.storage_path,
            save_name=args.save_name,
            num_shards=args.num_shards,
            answer_source=args.answer_source,
            tau_known=args.tau_known,
            source_round=args.source_round,
            reservoir_path=args.reservoir_path,
            max_size=args.max_size,
            api_bank_eval_data_dir=args.api_bank_eval_data_dir,
            bfcl_repo_dir=args.bfcl_repo_dir,
            require_consistency=not args.allow_inconsistent,
            require_unique_majority=args.require_unique_majority,
        )
    elif args.command == "build-bank":
        report = build_bank(
            reservoir_path=args.reservoir_path,
            bank_path=args.bank_path,
            pair_count=args.pair_count,
            num_clusters=args.num_clusters,
            feature_dimension=args.feature_dimension,
            seed=args.seed,
            avoid_paths=args.avoid_path,
            api_bank_eval_data_dir=args.api_bank_eval_data_dir,
            bfcl_repo_dir=args.bfcl_repo_dir,
        )
    elif args.command == "prepare-eval":
        report = prepare_eval(
            bank_path=args.bank_path,
            storage_path=args.storage_path,
            save_name=args.save_name,
            num_shards=args.num_shards,
        )
    elif args.command == "record-pre":
        report = record_pre(
            bank_path=args.bank_path,
            storage_path=args.storage_path,
            save_name=args.save_name,
            num_shards=args.num_shards,
            num_samples=args.num_samples,
            model_path=args.model_path,
            remove_result_files=args.remove_result_files,
        )
    else:
        report = record_shadow_select(
            bank_path=args.bank_path,
            storage_path=args.storage_path,
            save_name=args.save_name,
            num_shards=args.num_shards,
            num_samples=args.num_samples,
            shadow_model_path=args.shadow_model_path,
            per_cluster_quota=args.per_cluster_quota,
            shadow_steps=args.shadow_steps,
            total_budget=args.total_budget,
            output_path=args.output_path,
            report_path=args.report_path,
            remove_result_files=args.remove_result_files,
        )
    print(json.dumps(sanitize_for_json(report), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
