"""Approximate lookahead utilities and CLI integration for the Skill-SP router."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from datetime import datetime, timezone
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from skill_library.forgetting_retention import record_key as retention_record_key
from safe_json import sanitize_for_json
from skill_library.library import (
    load_skill_library,
    sampling_weights,
    skill_quality_score,
)
from skill_library.semantic_gate import evaluate_record
from skill_library.router import (
    default_router_state_path,
    geometric_reference_distribution,
    load_router_state,
    save_router_state,
    normalize_probabilities,
    reconcile_probabilities,
    update_router_state,
)


INDEPENDENT_PRE_SCORE_SOURCE = "independent_frozen_solver_rescore"


def _load_json_list(path: str) -> List[Dict[str, object]]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON list: {path}")
    return [dict(item) for item in payload if isinstance(item, dict)]


def _write_json_atomic(path: str, payload: object) -> None:
    resolved = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(resolved), exist_ok=True)
    temporary = f"{resolved}.{os.getpid()}.tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as f:
            json.dump(sanitize_for_json(payload), f, indent=2, ensure_ascii=False, sort_keys=True)
            f.write("\n")
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(temporary, resolved)
    finally:
        try:
            if os.path.exists(temporary):
                os.unlink(temporary)
        except OSError:
            pass


def _as_finite_float(value: object) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def record_key(record: Mapping[str, object]) -> str:
    explicit = str(record.get("skill_lookahead_probe_key") or "").strip()
    if explicit:
        return explicit
    system = str(record.get("system") or "").strip()
    user = str(record.get("user") or record.get("question") or record.get("problem") or "").strip()
    raw = f"{system}\n\n{user}".strip().encode("utf-8", "replace")
    return hashlib.sha256(raw).hexdigest()


def _active_skills(library_path: str) -> Tuple[List[Dict[str, object]], set[str]]:
    skills = load_skill_library(library_path, create=True)
    return skills, {str(skill["id"]) for skill in skills}


def _probe_record(
    source: Mapping[str, object],
    *,
    iteration: int,
    key: str,
    selection_p_hat: float,
) -> Dict[str, object]:
    reference_answer = source.get("reference_answer")
    if reference_answer in (None, "", "None", {}):
        reference_answer = source.get("answer")
    probe: Dict[str, object] = {
        "system": source.get("system", ""),
        "user": source.get("user") or source.get("question") or source.get("problem") or "",
        "answer": reference_answer,
        "score": 0,
    }
    for field, value in source.items():
        if field.startswith("skill_") or field.startswith("source_skill_") or field.startswith("semantic_"):
            probe[field] = value
    probe["skill_lookahead_probe_key"] = key
    probe["skill_lookahead_selection_p_hat"] = selection_p_hat
    probe["skill_lookahead_iteration"] = int(iteration)
    return probe


def prepare_probes(
    records_path: str,
    *,
    library_path: str,
    storage_path: str,
    save_name: str,
    manifest_path: str,
    iteration: int,
    probes_per_skill: int,
    num_shards: int,
    seed: int,
    max_skills: int = 0,
    semantic_gate: str = "off",
    remaining_output: Optional[str] = None,
    remove_from: Sequence[str] = (),
) -> List[Dict[str, object]]:
    if probes_per_skill <= 0:
        raise ValueError("probes_per_skill must be positive")
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    if max_skills < 0:
        raise ValueError("max_skills must be non-negative")
    semantic_gate = str(semantic_gate or "off").strip().lower()
    if semantic_gate not in {"off", "conservative"}:
        raise ValueError("semantic_gate must be off or conservative")

    records = _load_json_list(records_path)
    _, active_ids = _active_skills(library_path)
    grouped: Dict[str, List[Tuple[Dict[str, object], float, str]]] = defaultdict(list)
    seen_keys: set[str] = set()
    for record in records:
        skill_id = str(record.get("skill_id") or "").strip()
        selection_p_hat = _as_finite_float(record.get("p_hat", record.get("score")))
        key = record_key(record)
        reference_answer = record.get("reference_answer", record.get("answer"))
        if (
            not skill_id
            or skill_id not in active_ids
            or selection_p_hat is None
            or not key
            or key in seen_keys
            or reference_answer in (None, "", "None", {})
        ):
            continue
        if semantic_gate == "conservative":
            gate = evaluate_record(record)
            # Unknown records remain available to the ordinary solver pool,
            # but cannot influence a Lookahead update without a domain rule or
            # an independent semantic judge.
            if gate["semantic_status"] != "valid":
                continue
            record = dict(record)
            record.update(gate)
        seen_keys.add(key)
        grouped[skill_id].append((record, selection_p_hat, key))

    if max_skills and len(grouped) > max_skills:
        def _skill_frontier(item):
            skill_id, candidates = item
            frontier = sum(1.0 - 2.0 * abs(score - 0.5) for _, score, _ in candidates) / len(candidates)
            return frontier, skill_id

        selected_ids = {
            skill_id
            for _, skill_id in sorted(
                (_skill_frontier(item) for item in grouped.items()),
                key=lambda item: (-item[0], item[1]),
            )[:max_skills]
        }
        grouped = {skill_id: candidates for skill_id, candidates in grouped.items() if skill_id in selected_ids}

    selected_by_skill: Dict[str, List[Tuple[str, Dict[str, object], float, str]]] = {}
    for skill_id in sorted(grouped):
        stable_seed = int(hashlib.sha256(skill_id.encode("utf-8")).hexdigest()[:16], 16)
        skill_rng = random.Random(int(seed) ^ stable_seed)
        candidates = list(grouped[skill_id])
        skill_rng.shuffle(candidates)
        selected_by_skill[skill_id] = [
            (skill_id, record, selection_p_hat, key)
            for record, selection_p_hat, key in candidates[:probes_per_skill]
        ]

    # Interleave skills so every shard receives a balanced deterministic mix.
    selected: List[Tuple[str, Dict[str, object], float, str]] = []
    for rank in range(probes_per_skill):
        for skill_id in sorted(selected_by_skill):
            if rank < len(selected_by_skill[skill_id]):
                selected.append(selected_by_skill[skill_id][rank])
    shards: List[List[Dict[str, object]]] = [[] for _ in range(num_shards)]
    manifest: List[Dict[str, object]] = []
    selected_keys: set[str] = set()
    for index, (skill_id, record, selection_p_hat, key) in enumerate(selected):
        selected_keys.add(key)
        shards[index % num_shards].append(
            _probe_record(record, iteration=iteration, key=key, selection_p_hat=selection_p_hat)
        )
        manifest.append(
            {
                "probe_key": key,
                "retention_record_key": retention_record_key(record),
                "skill_id": skill_id,
                "selection_p_hat": selection_p_hat,
                "baseline_status": "pending_independent_rescore",
                "semantic_gate": semantic_gate,
                "semantic_status": str(record.get("semantic_status") or "legacy"),
                "iteration": int(iteration),
            }
        )

    generated_dir = os.path.join(os.path.abspath(os.path.expanduser(storage_path)), "generated_question")
    os.makedirs(generated_dir, exist_ok=True)
    for shard, shard_records in enumerate(shards):
        _write_json_atomic(os.path.join(generated_dir, f"{save_name}_{shard}.json"), shard_records)
    _write_json_atomic(manifest_path, manifest)

    if remaining_output:
        remaining = [record for record in records if record_key(record) not in selected_keys]
        _write_json_atomic(remaining_output, remaining)
        print(f"LOOKAHEAD_REMAINING_TRAIN_COUNT={len(remaining)}")

    for path in remove_from:
        if not path or not os.path.exists(path):
            continue
        source_records = _load_json_list(path)
        filtered = [record for record in source_records if record_key(record) not in selected_keys]
        _write_json_atomic(path, filtered)
        print(f"Removed {len(source_records) - len(filtered)} held-out probes from {path}")

    per_skill_counts = {skill_id: 0 for skill_id in grouped}
    for item in manifest:
        per_skill_counts[str(item["skill_id"])] += 1
    print(f"LOOKAHEAD_PROBE_COUNT={len(manifest)}")
    print(f"LOOKAHEAD_PROBE_SKILL_COUNT={sum(count > 0 for count in per_skill_counts.values())}")
    print(f"LOOKAHEAD_SEMANTIC_GATE={semantic_gate}")
    print(f"LOOKAHEAD_MAX_SKILLS={max_skills}")
    return manifest


def _probe_result_paths(storage_path: str, save_name: str, num_shards: int) -> List[str]:
    generated_dir = os.path.join(os.path.abspath(os.path.expanduser(storage_path)), "generated_question")
    return [
        os.path.join(generated_dir, f"{save_name}_{shard}_results.json")
        for shard in range(num_shards)
    ]


def validate_independent_pre_scores(manifest_path: str) -> List[Dict[str, object]]:
    manifest = _load_json_list(manifest_path)
    if not manifest:
        raise RuntimeError(f"No lookahead probes found in {manifest_path}")

    invalid: List[str] = []
    for item in manifest:
        key = str(item.get("probe_key") or "<missing-key>")
        pre_p_hat = _as_finite_float(item.get("pre_p_hat"))
        try:
            pre_num_samples = int(item.get("pre_num_samples", 0))
        except (TypeError, ValueError):
            pre_num_samples = 0
        if (
            item.get("baseline_status") != "ready"
            or item.get("pre_score_source") != INDEPENDENT_PRE_SCORE_SOURCE
            or pre_p_hat is None
            or pre_num_samples <= 0
            or not str(item.get("pre_model_path") or "").strip()
        ):
            invalid.append(key)
    if invalid:
        preview = ", ".join(invalid[:5])
        raise RuntimeError(
            "Lookahead manifest does not contain an independent frozen-solver "
            f"pre-rescore for {len(invalid)} probes (examples: {preview})"
        )
    return manifest


def record_independent_pre_scores(
    manifest_path: str,
    *,
    storage_path: str,
    save_name: str,
    num_shards: int,
    num_samples: int,
    model_path: str,
    remove_result_files: bool,
) -> List[Dict[str, object]]:
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    if not str(model_path).strip():
        raise ValueError("model_path must be non-empty")

    manifest = _load_json_list(manifest_path)
    manifest_by_key = {
        str(item.get("probe_key")): item
        for item in manifest
        if str(item.get("probe_key") or "").strip()
    }
    if len(manifest_by_key) != len(manifest) or not manifest_by_key:
        raise RuntimeError("Lookahead manifest contains missing or duplicate probe keys")

    result_paths = _probe_result_paths(storage_path, save_name, num_shards)
    matched: Dict[str, float] = {}
    for path in result_paths:
        for result in _load_json_list(path):
            key = record_key(result)
            if key not in manifest_by_key:
                continue
            if key in matched:
                raise RuntimeError(f"Duplicate independent pre-rescore result for probe {key}")
            pre_p_hat = _as_finite_float(result.get("p_hat", result.get("score")))
            try:
                total_samples = int(result.get("total_samples", 0))
            except (TypeError, ValueError):
                total_samples = 0
            if pre_p_hat is None or total_samples != num_samples:
                raise RuntimeError(
                    f"Invalid independent pre-rescore for probe {key}: "
                    f"p_hat={pre_p_hat}, total_samples={total_samples}, expected={num_samples}"
                )
            matched[key] = pre_p_hat

    missing = sorted(set(manifest_by_key) - set(matched))
    if missing:
        raise RuntimeError(
            f"Independent pre-rescore is missing {len(missing)} manifest probes "
            f"(examples: {', '.join(missing[:5])})"
        )

    resolved_model_path = os.path.abspath(os.path.expanduser(model_path))
    for item in manifest:
        key = str(item["probe_key"])
        item.update(
            {
                "pre_p_hat": matched[key],
                "pre_score_source": INDEPENDENT_PRE_SCORE_SOURCE,
                "pre_num_samples": int(num_samples),
                "pre_model_path": resolved_model_path,
                "baseline_status": "ready",
            }
        )
    _write_json_atomic(manifest_path, manifest)
    validate_independent_pre_scores(manifest_path)

    if remove_result_files:
        for path in result_paths:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass

    print(f"LOOKAHEAD_INDEPENDENT_PRE_COUNT={len(manifest)}")
    print(f"LOOKAHEAD_INDEPENDENT_PRE_MODEL={resolved_model_path}")
    return manifest


def _heuristic_prior(skills: Sequence[Dict[str, object]], library_path: str) -> List[float]:
    return sampling_weights(
        skills,
        current_iteration=0,
        use_quality=True,
        use_exploration=True,
        use_decay=False,
        router_mode="heuristic",
        library_path=library_path,
    )


def _rank(values: Mapping[str, float], ids: Sequence[str]) -> Dict[str, float]:
    ordered = sorted(ids, key=lambda skill_id: (values[skill_id], skill_id))
    ranks: Dict[str, float] = {}
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[index]]:
            end += 1
        average_rank = (index + end - 1) / 2.0
        for position in range(index, end):
            ranks[ordered[position]] = average_rank
        index = end
    return ranks


def _pearson(lhs: Mapping[str, float], rhs: Mapping[str, float], ids: Iterable[str]) -> Optional[float]:
    selected = list(ids)
    if len(selected) < 2:
        return None
    x_mean = sum(lhs[item] for item in selected) / len(selected)
    y_mean = sum(rhs[item] for item in selected) / len(selected)
    numerator = sum((lhs[item] - x_mean) * (rhs[item] - y_mean) for item in selected)
    x_scale = math.sqrt(sum((lhs[item] - x_mean) ** 2 for item in selected))
    y_scale = math.sqrt(sum((rhs[item] - y_mean) ** 2 for item in selected))
    if x_scale <= 0.0 or y_scale <= 0.0:
        return None
    return numerator / (x_scale * y_scale)


def aggregate_lookahead(
    manifest_path: str,
    *,
    library_path: str,
    storage_path: str,
    save_name: str,
    num_shards: int,
    iteration: int,
    state_path: Optional[str],
    report_path: str,
    eta: float,
    utility_clip: float,
    min_probability: float,
    ema_beta: float,
    heuristic_mix: float,
    prior_strength: float,
    remove_result_files: bool,
    aggressive_softmax: bool = False,
    min_objective_gain: float = 0.0,
    min_frontier_support: float = 0.0,
    min_frontier_skills: int = 1,
    post_model_path: str = "",
    post_score_role: str = "realized_post",
    positive_part: bool = False,
    pending_router_update: bool = False,
) -> Dict[str, object]:
    if prior_strength < 0.0:
        raise ValueError("prior_strength must be non-negative")
    if not math.isfinite(min_objective_gain):
        raise ValueError("min_objective_gain must be finite")
    if not math.isfinite(min_frontier_support) or not 0.0 <= min_frontier_support <= 1.0:
        raise ValueError("min_frontier_support must be finite and in [0, 1]")
    if min_frontier_skills < 0:
        raise ValueError("min_frontier_skills must be non-negative")
    if post_score_role not in {"realized_post", "predictive_future"}:
        raise ValueError("post_score_role must be realized_post or predictive_future")
    if pending_router_update and post_score_role != "predictive_future":
        raise ValueError("pending router updates are only valid for predictive_future scores")
    manifest = validate_independent_pre_scores(manifest_path)
    manifest_by_key = {str(item.get("probe_key")): item for item in manifest if item.get("probe_key")}
    if not manifest_by_key:
        raise RuntimeError(f"No lookahead probes found in {manifest_path}")

    result_paths = _probe_result_paths(storage_path, save_name, num_shards)
    results: List[Dict[str, object]] = []
    for path in result_paths:
        results.extend(_load_json_list(path))

    matched: Dict[str, Dict[str, object]] = {}
    for result in results:
        key = record_key(result)
        manifest_item = manifest_by_key.get(key)
        if manifest_item is None:
            continue
        if key in matched:
            raise RuntimeError(f"Duplicate post-training result for lookahead probe {key}")
        post_p_hat = _as_finite_float(result.get("p_hat", result.get("score")))
        try:
            post_num_samples = int(result.get("total_samples", 0))
            expected_num_samples = int(manifest_item["pre_num_samples"])
        except (KeyError, TypeError, ValueError):
            post_num_samples = 0
            expected_num_samples = -1
        if post_p_hat is None or post_num_samples != expected_num_samples:
            raise RuntimeError(
                f"Invalid post-training rescore for probe {key}: p_hat={post_p_hat}, "
                f"total_samples={post_num_samples}, expected={expected_num_samples}"
            )
        matched[key] = {
            "skill_id": str(manifest_item["skill_id"]),
            "pre_p_hat": float(manifest_item["pre_p_hat"]),
            "post_p_hat": post_p_hat,
            "semantic_status": str(manifest_item.get("semantic_status") or "legacy"),
        }
    missing_post = sorted(set(manifest_by_key) - set(matched))
    if missing_post:
        raise RuntimeError(
            f"Post-training lookahead rescore is missing {len(missing_post)} probes "
            f"(examples: {', '.join(missing_post[:5])})"
        )

    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for item in matched.values():
        # Legacy manifests have no semantic_status and remain compatible.
        # Conservative manifests explicitly exclude unknown/invalid records
        # from router utility even if they remain in the ordinary train pool.
        if item.get("semantic_status") in {"unknown", "invalid"}:
            continue
        grouped[str(item["skill_id"])].append(item)

    skills, active_ids = _active_skills(library_path)
    skill_ids = [str(skill["id"]) for skill in skills]
    skill_by_id = {str(skill["id"]): skill for skill in skills}
    utilities: Dict[str, float] = {}
    raw_gains: Dict[str, float] = {}
    details: Dict[str, Dict[str, object]] = {}
    myopic_scores = {skill_id: skill_quality_score(skill_by_id[skill_id]) for skill_id in skill_ids}
    for skill_id in skill_ids:
        items = grouped.get(skill_id, [])
        if items:
            pre_score = sum(float(item["pre_p_hat"]) for item in items) / len(items)
            post_score = sum(float(item["post_p_hat"]) for item in items) / len(items)
            raw_gain = post_score - pre_score
            shrinkage = len(items) / (len(items) + prior_strength) if prior_strength > 0.0 else 1.0
            frontier_support = max(0.0, 1.0 - 2.0 * abs(post_score - 0.5))
            router_eligible = frontier_support >= min_frontier_support
            routed_gain = max(0.0, raw_gain) if positive_part else raw_gain
            utility = routed_gain * shrinkage if router_eligible else 0.0
        else:
            pre_score = None
            post_score = None
            raw_gain = 0.0
            shrinkage = 0.0
            frontier_support = 0.0
            router_eligible = False
            routed_gain = 0.0
            utility = 0.0
        raw_gains[skill_id] = raw_gain
        utilities[skill_id] = utility
        details[skill_id] = {
            "skill_name": str(skill_by_id[skill_id].get("name") or skill_id),
            "probe_count": len(items),
            "pre_score": pre_score,
            "post_score": post_score,
            "lookahead_gain": raw_gain,
            "lookahead_shrinkage": shrinkage,
            "frontier_support": frontier_support,
            "router_eligible": router_eligible,
            "router_gain_after_transform": routed_gain,
            "myopic_score": myopic_scores[skill_id],
            "semantic_eligible": bool(items),
        }

    matched_items = list(matched.values())
    objective = {
        "metric": "mean_p_hat",
        "pre": sum(float(item["pre_p_hat"]) for item in matched_items) / len(matched_items),
        "post": sum(float(item["post_p_hat"]) for item in matched_items) / len(matched_items),
        "gain": sum(float(item["post_p_hat"]) - float(item["pre_p_hat"]) for item in matched_items)
        / len(matched_items),
        "matched_probes": len(matched_items),
        "manifest_probes": len(manifest),
    }
    correlation_ids = [skill_id for skill_id in skill_ids if details[skill_id]["probe_count"]]
    pearson = _pearson(myopic_scores, raw_gains, correlation_ids)
    spearman = None
    if len(correlation_ids) >= 2:
        spearman = _pearson(
            _rank(myopic_scores, correlation_ids),
            _rank(raw_gains, correlation_ids),
            correlation_ids,
        )
    objective["myopic_lookahead_pearson"] = pearson
    objective["myopic_lookahead_spearman"] = spearman
    eligible_skill_count = sum(bool(item["router_eligible"]) for item in details.values())
    rejection_reasons = []
    if float(objective["gain"]) < min_objective_gain:
        rejection_reasons.append(
            f"objective_gain={objective['gain']:.8f} < {min_objective_gain:.8f}"
        )
    if eligible_skill_count < min_frontier_skills:
        rejection_reasons.append(
            f"frontier_eligible_skills={eligible_skill_count} < {min_frontier_skills}"
        )
    accepted = not rejection_reasons
    objective["frontier_eligible_skills"] = eligible_skill_count
    objective["accepted"] = accepted


    if aggressive_softmax:
        router_source = "lookahead_cagrad"
    else:
        router_source = "hybrid_lookahead" if heuristic_mix > 0.0 else "lookahead"
    heuristic_weights = _heuristic_prior(skills, library_path)
    resolved_state_path = state_path or default_router_state_path(library_path)
    if accepted:
        state = update_router_state(
            skill_ids,
            utilities,
            heuristic_weights,
            iteration=iteration,
            source=router_source,
            eta=eta,
            utility_clip=utility_clip,
            min_probability=min_probability,
            ema_beta=ema_beta,
            heuristic_mix=heuristic_mix,
            state_path=state_path,
            library_path=library_path,
            details=details,
            objective=objective,
            update_rule="aggressive_softmax" if aggressive_softmax else "mirror",
        )
        history_item = state["history"][-1]
        probabilities_memory = history_item["probabilities_memory"]
        heuristic_prior = history_item["heuristic_prior"]
        probabilities_before = history_item["probabilities_before"]
        probabilities_after = state["probabilities"]
    else:
        old_state = load_router_state(resolved_state_path, use_cache=False)
        heuristic_prior = normalize_probabilities(
            skill_ids,
            dict(zip(skill_ids, heuristic_weights)),
        )
        old_probabilities = old_state.get("probabilities", {})
        if not isinstance(old_probabilities, Mapping):
            old_probabilities = {}
        probabilities_memory = reconcile_probabilities(
            skill_ids,
            old_probabilities,
            heuristic_prior,
        )
        probabilities_before = geometric_reference_distribution(
            skill_ids,
            probabilities_memory,
            heuristic_prior,
            heuristic_mix,
        )
        probabilities_after = probabilities_memory
    report = {
        "iteration": int(iteration),
        "mode": router_source,
        "heuristic_mix": float(heuristic_mix),
        "update_rule": "aggressive_softmax" if aggressive_softmax else "mirror",
        "reference_formula": (
            (
                "softmax(beta * max(0, lookahead_gain))"
                if positive_part
                else "softmax(beta * lookahead_gain)"
            )
            if aggressive_softmax
            else "memory^(1-lambda) * heuristic^lambda"
        ),
        "pre_score_source": INDEPENDENT_PRE_SCORE_SOURCE,
        "post_score_role": post_score_role,
        "router_utility_transform": "positive_part" if positive_part else "signed",
        "router_state_status": "pending_formal_training" if pending_router_update and accepted else ("committed" if accepted else "rejected"),
        "post_model_path": os.path.abspath(os.path.expanduser(post_model_path)) if post_model_path else "",
        "router_state_path": resolved_state_path,
        "pending_router_state_sha256": _sha256_file(resolved_state_path) if pending_router_update and accepted else "",
        "pending_router_iteration": int(state.get("iteration", -1)) if pending_router_update and accepted else None,
        "accepted": accepted,
        "model_accepted": accepted,
        "router_update_accepted": accepted,
        "rejection_reasons": rejection_reasons,
        "acceptance_thresholds": {
            "min_objective_gain": float(min_objective_gain),
            "min_frontier_support": float(min_frontier_support),
            "min_frontier_skills": int(min_frontier_skills),
        },
        "objective": objective,
        "skills": details,
        "probabilities_memory": probabilities_memory,
        "heuristic_prior": heuristic_prior,
        "probabilities_before": probabilities_before,
        "probabilities_after": probabilities_after,
    }
    _write_json_atomic(report_path, report)

    if remove_result_files:
        for path in result_paths:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass

    print(f"LOOKAHEAD_MATCHED_PROBE_COUNT={len(matched_items)}")
    print(f"LOOKAHEAD_OBJECTIVE_GAIN={objective['gain']:.8f}")
    print(f"LOOKAHEAD_ROUTER_STATE={report['router_state_path']}")
    print(f"LOOKAHEAD_MODEL_ACCEPTED={int(accepted)}")
    print(f"LOOKAHEAD_REPORT={report_path}")
    return report


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def commit_pending_lookahead(
    *,
    pending_state_path: str,
    state_path: str,
    report_path: str,
    formal_model_path: str,
    formal_dataset_path: str,
) -> Dict[str, object]:
    pending_resolved = os.path.abspath(os.path.expanduser(pending_state_path))
    state_resolved = os.path.abspath(os.path.expanduser(state_path))
    if os.path.realpath(pending_resolved) == os.path.realpath(state_resolved):
        raise ValueError("Pending and committed router paths must be distinct")
    pending = load_router_state(pending_resolved, use_cache=False)
    with open(report_path, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    if not isinstance(report, dict):
        raise ValueError("Lookahead report must be a JSON object")
    if report.get("post_score_role") != "predictive_future":
        raise RuntimeError("Only predictive-future router updates may be committed")
    if report.get("router_state_status") != "pending_formal_training":
        raise RuntimeError("Lookahead report has no pending formal-training commit")
    if not bool(report.get("router_update_accepted")):
        raise RuntimeError("Rejected router update cannot be committed")
    if os.path.realpath(str(report.get("router_state_path") or "")) != os.path.realpath(pending_resolved):
        raise RuntimeError("Lookahead report does not reference the requested pending state")
    expected_pending_sha256 = str(report.get("pending_router_state_sha256") or "")
    actual_pending_sha256 = _sha256_file(pending_resolved)
    if not expected_pending_sha256 or actual_pending_sha256 != expected_pending_sha256:
        raise RuntimeError("Pending router content does not match the predictive report")
    try:
        expected_iteration = int(report.get("pending_router_iteration"))
        pending_iteration = int(pending.get("iteration"))
    except (TypeError, ValueError):
        raise RuntimeError("Pending router iteration metadata is invalid") from None
    if pending_iteration != expected_iteration:
        raise RuntimeError("Pending router iteration does not match the predictive report")

    model = Path(formal_model_path).expanduser().resolve()
    if not (model / "config.json").is_file() or not any(model.glob("*.safetensors")):
        raise RuntimeError(f"Formal merged model is incomplete: {model}")
    dataset = Path(formal_dataset_path).expanduser().resolve()
    if not dataset.is_file():
        raise RuntimeError(f"Formal Solver pool is missing: {dataset}")

    committed_at = datetime.now(timezone.utc).isoformat()
    dataset_sha256 = _sha256_file(str(dataset))
    committed = dict(pending)
    committed.update(
        {
            "status": "committed",
            "committed_at": committed_at,
            "formal_model_path": str(model),
            "formal_dataset_path": str(dataset),
            "formal_dataset_sha256": dataset_sha256,
            "predictive_report_path": str(Path(report_path).expanduser().resolve()),
        }
    )
    report.update(
        {
            "router_state_status": "committed",
            "pending_router_state_path": pending_resolved,
            "router_state_path": state_resolved,
            "committed_at": committed_at,
            "formal_model_path": str(model),
            "formal_dataset_path": str(dataset),
            "formal_dataset_sha256": dataset_sha256,
        }
    )
    _write_json_atomic(report_path, report)
    save_router_state(committed, state_resolved)
    return committed



def update_myopic(
    *,
    library_path: str,
    iteration: int,
    state_path: Optional[str],
    report_path: str,
    eta: float,
    utility_clip: float,
    min_probability: float,
    ema_beta: float,
    heuristic_mix: float,
) -> Dict[str, object]:
    skills, _ = _active_skills(library_path)
    skill_ids = [str(skill["id"]) for skill in skills]
    utilities = {str(skill["id"]): skill_quality_score(skill) for skill in skills}
    details = {
        str(skill["id"]): {
            "skill_name": str(skill.get("name") or skill["id"]),
            "myopic_score": utilities[str(skill["id"])],
            "attempts": int(dict(skill.get("stats") or {}).get("attempts", 0)),
        }
        for skill in skills
    }
    objective = {
        "metric": "frontier_quality",
        "mean": sum(utilities.values()) / len(utilities) if utilities else 0.0,
        "skill_count": len(skill_ids),
    }
    state = update_router_state(
        skill_ids,
        utilities,
        _heuristic_prior(skills, library_path),
        iteration=iteration,
        source="myopic",
        eta=eta,
        utility_clip=utility_clip,
        min_probability=min_probability,
        ema_beta=ema_beta,
        heuristic_mix=heuristic_mix,
        state_path=state_path,
        library_path=library_path,
        details=details,
        objective=objective,
    )
    report = {
        "iteration": int(iteration),
        "mode": "myopic",
        "router_state_path": state_path or default_router_state_path(library_path),
        "objective": objective,
        "skills": details,
        "probabilities_before": state["history"][-1]["probabilities_before"],
        "probabilities_after": state["probabilities"],
    }
    _write_json_atomic(report_path, report)
    print(f"MYOPIC_ROUTER_STATE={report['router_state_path']}")
    print(f"MYOPIC_REPORT={report_path}")
    return report


def _common_update_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--library-path", required=True)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--state-path", default=os.getenv("SKILL_SP_ROUTER_STATE_PATH", ""))
    parser.add_argument("--report-path", required=True)
    parser.add_argument("--eta", type=float, default=float(os.getenv("SKILL_SP_ROUTER_ETA", "4.0")))
    parser.add_argument(
        "--utility-clip",
        type=float,
        default=float(os.getenv("SKILL_SP_ROUTER_UTILITY_CLIP", "0.5")),
    )
    parser.add_argument(
        "--min-probability",
        type=float,
        default=float(os.getenv("SKILL_SP_ROUTER_MIN_PROBABILITY", "0.005")),
    )
    parser.add_argument(
        "--ema-beta",
        type=float,
        default=float(os.getenv("SKILL_SP_ROUTER_EMA_BETA", "0.0")),
    )
    parser.add_argument(
        "--heuristic-mix",
        type=float,
        default=float(os.getenv("SKILL_SP_ROUTER_HEURISTIC_MIX", "0.0")),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and aggregate Skill-SP lookahead probes.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    count = subparsers.add_parser("count-skills")
    count.add_argument("--library-path", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--records", required=True)
    prepare.add_argument("--library-path", required=True)
    prepare.add_argument("--storage-path", required=True)
    prepare.add_argument("--save-name", required=True)
    prepare.add_argument("--manifest-path", required=True)
    prepare.add_argument("--iteration", type=int, required=True)
    prepare.add_argument("--probes-per-skill", type=int, default=8)
    prepare.add_argument(
        "--max-skills",
        type=int,
        default=int(os.getenv("SKILL_SP_LOOKAHEAD_MAX_SKILLS", "0")),
    )
    prepare.add_argument(
        "--semantic-gate",
        choices=("off", "conservative"),
        default=os.getenv("SKILL_SP_LOOKAHEAD_SEMANTIC_GATE", "off"),
    )
    prepare.add_argument("--num-shards", type=int, default=2)
    prepare.add_argument("--seed", type=int, default=1)
    prepare.add_argument("--remaining-output", default="")
    prepare.add_argument("--remove-from", action="append", default=[])

    verify_pre = subparsers.add_parser("verify-pre")
    verify_pre.add_argument("--manifest-path", required=True)

    record_pre = subparsers.add_parser("record-pre")
    record_pre.add_argument("--manifest-path", required=True)
    record_pre.add_argument("--storage-path", required=True)
    record_pre.add_argument("--save-name", required=True)
    record_pre.add_argument("--num-shards", type=int, required=True)
    record_pre.add_argument("--num-samples", type=int, required=True)
    record_pre.add_argument("--model-path", required=True)
    record_pre.add_argument("--remove-result-files", action="store_true")

    aggregate = subparsers.add_parser("update-lookahead")
    _common_update_arguments(aggregate)
    aggregate.add_argument("--manifest-path", required=True)
    aggregate.add_argument("--storage-path", required=True)
    aggregate.add_argument("--save-name", required=True)
    aggregate.add_argument("--num-shards", type=int, default=2)
    aggregate.add_argument(
        "--prior-strength",
        type=float,
        default=float(os.getenv("SKILL_SP_LOOKAHEAD_PRIOR_STRENGTH", "2.0")),
    )
    aggregate.add_argument("--remove-result-files", action="store_true")
    aggregate.add_argument("--aggressive-softmax", action="store_true")
    aggregate.add_argument(
        "--min-objective-gain",
        type=float,
        default=float(os.getenv("SKILL_SP_LOOKAHEAD_MIN_OBJECTIVE_GAIN", "0.0")),
    )
    aggregate.add_argument(
        "--min-frontier-support",
        type=float,
        default=float(os.getenv("SKILL_SP_LOOKAHEAD_MIN_FRONTIER_SUPPORT", "0.0")),
    )
    aggregate.add_argument(
        "--min-frontier-skills",
        type=int,
        default=int(os.getenv("SKILL_SP_LOOKAHEAD_MIN_FRONTIER_SKILLS", "1")),
    )
    aggregate.add_argument("--post-model-path", default="")
    aggregate.add_argument(
        "--post-score-role",
        choices=("realized_post", "predictive_future"),
        default="realized_post",
    )
    aggregate.add_argument("--positive-part", action="store_true")
    aggregate.add_argument("--pending-router-update", action="store_true")

    commit = subparsers.add_parser("commit-pending")
    commit.add_argument("--pending-state-path", required=True)
    commit.add_argument("--state-path", required=True)
    commit.add_argument("--report-path", required=True)
    commit.add_argument("--formal-model-path", required=True)
    commit.add_argument("--formal-dataset-path", required=True)

    myopic = subparsers.add_parser("update-myopic")
    _common_update_arguments(myopic)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "count-skills":
        print(len(load_skill_library(args.library_path, create=True)))
        return
    if args.command == "prepare":
        prepare_probes(
            args.records,
            library_path=args.library_path,
            storage_path=args.storage_path,
            save_name=args.save_name,
            manifest_path=args.manifest_path,
            iteration=args.iteration,
            probes_per_skill=args.probes_per_skill,
            max_skills=args.max_skills,
            semantic_gate=args.semantic_gate,
            num_shards=args.num_shards,
            seed=args.seed,
            remaining_output=args.remaining_output or None,
            remove_from=args.remove_from,
        )
        return

    if args.command == "verify-pre":
        manifest = validate_independent_pre_scores(args.manifest_path)
        print(f"LOOKAHEAD_INDEPENDENT_PRE_VALID={len(manifest)}")
        return
    if args.command == "record-pre":
        record_independent_pre_scores(
            args.manifest_path,
            storage_path=args.storage_path,
            save_name=args.save_name,
            num_shards=args.num_shards,
            num_samples=args.num_samples,
            model_path=args.model_path,
            remove_result_files=args.remove_result_files,
        )
        return

    if args.command == "commit-pending":
        state = commit_pending_lookahead(
            pending_state_path=args.pending_state_path,
            state_path=args.state_path,
            report_path=args.report_path,
            formal_model_path=args.formal_model_path,
            formal_dataset_path=args.formal_dataset_path,
        )
        print(f"LOOKAHEAD_ROUTER_COMMITTED={args.state_path}")
        print(f"LOOKAHEAD_FORMAL_MODEL={state['formal_model_path']}")
        return


    state_path = args.state_path or None
    if args.command == "update-lookahead":
        aggregate_lookahead(
            args.manifest_path,
            library_path=args.library_path,
            storage_path=args.storage_path,
            save_name=args.save_name,
            num_shards=args.num_shards,
            iteration=args.iteration,
            state_path=state_path,
            report_path=args.report_path,
            eta=args.eta,
            utility_clip=args.utility_clip,
            min_probability=args.min_probability,
            ema_beta=args.ema_beta,
            heuristic_mix=args.heuristic_mix,
            prior_strength=args.prior_strength,
            remove_result_files=args.remove_result_files,
            aggressive_softmax=args.aggressive_softmax,
            min_objective_gain=args.min_objective_gain,
            min_frontier_support=args.min_frontier_support,
            positive_part=args.positive_part,
            pending_router_update=args.pending_router_update,
            min_frontier_skills=args.min_frontier_skills,
            post_model_path=args.post_model_path,
            post_score_role=args.post_score_role,
        )
        return
    update_myopic(
        library_path=args.library_path,
        iteration=args.iteration,
        state_path=state_path,
        report_path=args.report_path,
        eta=args.eta,
        utility_clip=args.utility_clip,
        min_probability=args.min_probability,
        ema_beta=args.ema_beta,
        heuristic_mix=args.heuristic_mix,
    )


if __name__ == "__main__":
    main()
