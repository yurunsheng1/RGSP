"""Local black-box Stackelberg marginal-utility curriculum router.

This module deliberately lives beside the legacy five-candidate implementation.
It estimates directional marginal utilities around the current curriculum and
applies one KL-regularized mirror-ascent update. The legacy stackelberg mode is
left untouched so an in-flight run cannot silently change protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Mapping, Sequence, Tuple

from skill_library.library import load_skill_library, normalize_skill_stats, sampling_weights
from skill_library.router import load_router_state, mirror_descent_update, normalize_probabilities
from skill_library.stackelberg import (
    CAPABILITIES,
    _dataset,
    _interleave,
    _probe,
    _probe_shards,
    _random_sample,
    _read,
    _read_list,
    _unique,
    _write,
    capability_for_skill,
    cleanup_pilot,
    commit_selection as _commit_selection,
    record_evaluation,
    record_key,
    total_variation,
)


PLAN_VERSION = 1
MODE = "stackelberg_marginal_utility"
PRE_EVALUATION_ID = "pre"
BASELINE_EVALUATION_ID = "baseline"


def _finite(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _safe_name(value: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._-") or "skill"
    digest = hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:8]
    return f"{stem}_{digest}"


def build_baseline_distribution(
    skill_ids: Sequence[str], values: Mapping[str, object]
) -> Dict[str, float]:
    """Return the normalized current curriculum H."""

    ids = [str(skill_id) for skill_id in skill_ids]
    if not ids:
        raise ValueError("Cannot build a baseline distribution without skills")
    return normalize_probabilities(ids, values)


def build_skill_boost_distribution(
    prior: Mapping[str, object], skill_id: str, rho: float
) -> Dict[str, float]:
    """Return (1-rho) H + rho e_i on the same ordered support as H."""

    if not math.isfinite(rho) or not 0.0 < rho < 1.0:
        raise ValueError("rho must be finite and in (0, 1)")
    ids = [str(key) for key in prior]
    if skill_id not in ids:
        raise ValueError(f"Unknown skill for marginal intervention: {skill_id}")
    baseline = build_baseline_distribution(ids, prior)
    return {
        key: (1.0 - rho) * baseline[key] + (rho if key == skill_id else 0.0)
        for key in ids
    }


def _largest_remainder_counts(
    distribution: Mapping[str, object], target: int
) -> Dict[str, int]:
    if target <= 0:
        raise ValueError("Quota target must be positive")
    ids = [str(key) for key in distribution]
    probabilities = normalize_probabilities(ids, distribution)
    exact = {key: probabilities[key] * target for key in ids}
    counts = {key: int(math.floor(exact[key])) for key in ids}
    remaining = target - sum(counts.values())
    order = sorted(ids, key=lambda key: (-(exact[key] - counts[key]), key))
    for key in order[:remaining]:
        counts[key] += 1
    if sum(counts.values()) != target:
        raise RuntimeError("Largest-remainder apportionment failed")
    return counts


def _canonical_groups(
    records: Sequence[Dict[str, object]], skill_ids: Sequence[str], seed: int
) -> Dict[str, List[Dict[str, object]]]:
    groups: Dict[str, List[Dict[str, object]]] = {str(key): [] for key in skill_ids}
    for record in records:
        skill_id = str(record.get("skill_id") or "")
        if skill_id in groups:
            groups[skill_id].append(dict(record))
    for skill_id, items in groups.items():
        items.sort(
            key=lambda record: hashlib.sha256(
                f"{seed}\n{skill_id}\n{record_key(record)}".encode("utf-8", "replace")
            ).hexdigest()
        )
    return groups


def _missing_support(
    groups: Mapping[str, Sequence[Mapping[str, object]]],
    quotas: Mapping[str, int],
) -> Dict[str, Dict[str, int]]:
    return {
        skill_id: {"required": int(required), "available": len(groups.get(skill_id, ()))}
        for skill_id, required in quotas.items()
        if required > len(groups.get(skill_id, ()))
    }


def _capacity_constrained_counts(
    distribution: Mapping[str, object],
    target: int,
    groups: Mapping[str, Sequence[Mapping[str, object]]],
) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, Dict[str, int]]]:
    """Apportion a fixed budget without exceeding unique per-skill capacity."""

    ids = [str(key) for key in distribution]
    probabilities = normalize_probabilities(ids, distribution)
    desired = _largest_remainder_counts(probabilities, target)
    capacities = {key: len(groups.get(key, ())) for key in ids}
    if sum(capacities.values()) < target:
        raise RuntimeError(
            f"Shared pool has only {sum(capacities.values())}/{target} unique records"
        )
    counts = {key: min(desired[key], capacities[key]) for key in ids}
    exact = {key: probabilities[key] * target for key in ids}
    remaining = target - sum(counts.values())
    ordered_ids = sorted(ids)
    for _ in range(remaining):
        available = [key for key in ordered_ids if counts[key] < capacities[key]]
        if not available:
            raise RuntimeError("Capacity-constrained apportionment exhausted support")
        selected = max(
            available,
            key=lambda key: (exact[key] - counts[key], probabilities[key]),
        )
        counts[selected] += 1
    shortfalls = {
        key: {"required": desired[key], "available": capacities[key]}
        for key in ids
        if capacities[key] < desired[key]
    }
    return desired, counts, shortfalls


def _support_constrained_prior(
    prior: Mapping[str, object],
    target: int,
    groups: Mapping[str, Sequence[Mapping[str, object]]],
) -> Tuple[Dict[str, float], Dict[str, Dict[str, int]]]:
    """Exclude skills whose requested pilot quota exceeds unique pool support."""

    ids = [str(key) for key in prior]
    active = list(ids)
    excluded: Dict[str, Dict[str, int]] = {}
    while active:
        active_prior = normalize_probabilities(
            active, {skill_id: prior.get(skill_id, 0.0) for skill_id in active}
        )
        desired = _largest_remainder_counts(active_prior, target)
        missing = {
            skill_id: {
                "required": int(required),
                "available": len(groups.get(skill_id, ())),
            }
            for skill_id, required in desired.items()
            if required > len(groups.get(skill_id, ()))
        }
        if not missing:
            return (
                {skill_id: float(active_prior.get(skill_id, 0.0)) for skill_id in ids},
                excluded,
            )
        excluded.update(missing)
        active = [skill_id for skill_id in active if skill_id not in missing]
    raise RuntimeError("Shared pool has no skill support for the pilot target")


def _ordered_quota_sample(
    groups: Mapping[str, Sequence[Dict[str, object]]],
    quotas: Mapping[str, int],
    *,
    seed: int,
) -> List[Dict[str, object]]:
    missing = _missing_support(groups, quotas)
    if missing:
        raise RuntimeError(f"Insufficient unique skill support: {missing}")
    ids = list(quotas)
    random.Random(seed).shuffle(ids)
    selected = {
        skill_id: [dict(record) for record in groups[skill_id][: quotas[skill_id]]]
        for skill_id in ids
    }
    output: List[Dict[str, object]] = []
    offsets = {skill_id: 0 for skill_id in ids}
    while len(output) < sum(quotas.values()):
        progressed = False
        for skill_id in ids:
            offset = offsets[skill_id]
            if offset < len(selected[skill_id]):
                output.append(selected[skill_id][offset])
                offsets[skill_id] += 1
                progressed = True
        if not progressed:
            raise RuntimeError("Quota sampler stopped before reaching its target")
    if len({record_key(record) for record in output}) != len(output):
        raise RuntimeError("Quota sampler produced duplicate records")
    return output


def _matched_skill_sample(
    baseline: Sequence[Dict[str, object]],
    groups: Mapping[str, Sequence[Dict[str, object]]],
    target_quotas: Mapping[str, int],
) -> List[Dict[str, object]]:
    """Change only the baseline slots required by the target quotas."""

    result = [dict(record) for record in baseline]
    current = Counter(str(record.get("skill_id") or "") for record in result)
    indices: Dict[str, List[int]] = defaultdict(list)
    for index, record in enumerate(result):
        indices[str(record.get("skill_id") or "")].append(index)

    removal_indices: List[int] = []
    for skill_id in sorted(target_quotas):
        excess = current[skill_id] - int(target_quotas[skill_id])
        if excess > 0:
            removal_indices.extend(indices[skill_id][-excess:])
    removal_indices.sort()
    removal_set = set(removal_indices)
    kept_keys = {
        record_key(record) for index, record in enumerate(result) if index not in removal_set
    }

    additions: List[Dict[str, object]] = []
    removed_by_skill = Counter(
        str(result[index].get("skill_id") or "") for index in removal_indices
    )
    for skill_id in sorted(target_quotas):
        kept_count = current[skill_id] - removed_by_skill[skill_id]
        deficit = int(target_quotas[skill_id]) - kept_count
        if deficit <= 0:
            continue
        available = [
            dict(record)
            for record in groups.get(skill_id, ())
            if record_key(record) not in kept_keys
        ]
        if len(available) < deficit:
            raise RuntimeError(
                f"Skill {skill_id} has only {len(available)}/{deficit} replacement records"
            )
        chosen = available[:deficit]
        additions.extend(chosen)
        kept_keys.update(record_key(record) for record in chosen)

    if len(additions) != len(removal_indices):
        raise RuntimeError(
            f"Matched resample has {len(additions)} additions for "
            f"{len(removal_indices)} removals"
        )
    for index, replacement in zip(removal_indices, additions):
        result[index] = replacement

    realized = Counter(str(record.get("skill_id") or "") for record in result)
    expected = Counter({key: int(value) for key, value in target_quotas.items()})
    if realized != expected:
        raise RuntimeError(f"Matched resample mismatch: realized={realized}, target={expected}")
    if len({record_key(record) for record in result}) != len(result):
        raise RuntimeError("Matched resample produced duplicate records")
    return result


def _distribution(
    records: Sequence[Mapping[str, object]], skill_ids: Sequence[str]
) -> Dict[str, float]:
    counts = Counter(str(record.get("skill_id") or "") for record in records)
    return normalize_probabilities(skill_ids, counts)


def _duplicate_rate(records: Sequence[Mapping[str, object]]) -> float:
    if not records:
        return 0.0
    return 1.0 - len({record_key(record) for record in records}) / len(records)


def _hard_capability_probes(
    records: Sequence[Dict[str, object]],
    skills: Sequence[Dict[str, object]],
    target: int,
    seed: int,
) -> List[Dict[str, object]]:
    labels = {str(skill["id"]): capability_for_skill(skill) for skill in skills}
    groups: Dict[str, List[Tuple[float, str, Dict[str, object]]]] = defaultdict(list)
    for record in records:
        capability = labels.get(str(record.get("skill_id") or ""), "function_selection")
        difficulty = abs(_finite(record.get("p_hat"), 0.5) - 0.5)
        tie = hashlib.sha256(
            f"{seed}\n{record_key(record)}".encode("utf-8", "replace")
        ).hexdigest()
        groups[capability].append((difficulty, tie, dict(record)))
    active = [capability for capability in CAPABILITIES if groups.get(capability)]
    for capability in active:
        groups[capability].sort(key=lambda item: (item[0], item[1]))
    selected: List[Dict[str, object]] = []
    offsets = {capability: 0 for capability in active}
    while len(selected) < target:
        progressed = False
        for capability in active:
            offset = offsets[capability]
            if offset < len(groups[capability]):
                selected.append(_probe(groups[capability][offset][2], capability))
                offsets[capability] += 1
                progressed = True
                if len(selected) == target:
                    break
        if not progressed:
            break
    return selected


def _pilot_item(
    *,
    storage_path: str,
    pilot_prefix: str,
    evaluation_id: str,
    kind: str,
    skill_id: str,
    target_distribution: Mapping[str, float],
    skill_records: Sequence[Dict[str, object]],
    explore_records: Sequence[Dict[str, object]],
    prior: Mapping[str, float],
    materialize_datasets: bool,
) -> Dict[str, object]:
    suffix = "baseline" if kind == "baseline" else _safe_name(skill_id)
    name = f"{pilot_prefix}_pilot_{suffix}"
    records = _interleave(skill_records, explore_records)
    json_path = os.path.join(storage_path, "generated_question", f"{name}_verified.json")
    _write(json_path, records)
    ids = list(prior)
    realized = _distribution(skill_records, ids)
    return {
        "evaluation_id": evaluation_id,
        "kind": kind,
        "skill_id": skill_id or None,
        "dataset_name": name,
        "dataset_json": json_path,
        "dataset_path": (
            _dataset(storage_path, name, records)
            if materialize_datasets
            else os.path.join(storage_path, "datasets", name)
        ),
        "pilot_size": len(records),
        "pilot_skill_count": len(skill_records),
        "pilot_explore_count": len(explore_records),
        "target_distribution": dict(target_distribution),
        "realized_distribution": realized,
        "distribution_tv": total_variation(realized, target_distribution),
        "sample_count_per_skill": dict(
            sorted(Counter(str(record.get("skill_id") or "") for record in skill_records).items())
        ),
        "duplicate_rate": _duplicate_rate(records),
    }


def prepare_marginal_plan(
    *,
    skill_pool_path: str,
    explore_pool_path: str,
    library_path: str,
    state_path: str,
    storage_path: str,
    plan_path: str,
    probe_bank_path: str,
    probe_save_name: str,
    pilot_prefix: str,
    iteration: int,
    pilot_size: int,
    skill_ratio: float,
    full_skill_target: int,
    probe_count: int,
    min_probes: int,
    num_shards: int,
    rho: float,
    max_pilots: int,
    max_distribution_tv: float,
    seed: int,
    pilot_train_steps: int = 1,
    pilot_rollout_batch_size: int = 384,
    pilot_train_group_target: int = 128,
    pilot_rollout_n: int = 5,
    pilot_actor_global_batch_size: int = 128,
    full_train_steps: int = 15,
    full_rollout_batch_size: int = 128,
    full_rollout_n: int = 5,
    full_actor_global_batch_size: int = 128,
    materialize_datasets: bool = True,
) -> Dict[str, object]:
    if pilot_size <= 1 or full_skill_target <= 0 or not 0.0 < skill_ratio < 1.0:
        raise ValueError("pilot/full targets and skill ratio are invalid")
    if max_pilots <= 0:
        raise ValueError("max_pilots must be positive")
    if not math.isfinite(max_distribution_tv) or not 0.0 <= max_distribution_tv <= 1.0:
        raise ValueError("max_distribution_tv must be finite and in [0, 1]")
    build_skill_boost_distribution({"validation": 1.0}, "validation", rho)
    runtime_values = (
        pilot_train_steps,
        pilot_rollout_batch_size,
        pilot_train_group_target,
        pilot_rollout_n,
        pilot_actor_global_batch_size,
        full_train_steps,
        full_rollout_batch_size,
        full_rollout_n,
        full_actor_global_batch_size,
    )
    if any(value <= 0 for value in runtime_values):
        raise ValueError("pilot and full-training runtime values must be positive")
    if pilot_rollout_batch_size > pilot_size:
        raise ValueError("pilot rollout batch cannot exceed the materialized pilot pool")
    if pilot_train_group_target > pilot_rollout_batch_size:
        raise ValueError("pilot train-group target cannot exceed the pilot rollout batch")
    if pilot_train_group_target % pilot_actor_global_batch_size:
        raise ValueError("pilot train-group target must be divisible by actor global batch size")
    if full_rollout_batch_size % full_actor_global_batch_size:
        raise ValueError("full rollout batch must be divisible by actor global batch size")

    skills = load_skill_library(library_path, create=False)
    ids = [str(skill["id"]) for skill in skills]
    raw_prior = sampling_weights(
        skills,
        current_iteration=iteration,
        use_quality=os.getenv("SKILL_SP_USE_QUALITY", "1").lower() in {"1", "true", "yes"},
        use_exploration=os.getenv("SKILL_SP_USE_EXPLORATION", "1").lower()
        in {"1", "true", "yes"},
        use_decay=os.getenv("SKILL_SP_USE_DECAY", "0").lower() in {"1", "true", "yes"},
        router_mode="stackelberg_marginal",
        router_state_path=state_path,
        library_path=library_path,
    )
    prior = build_baseline_distribution(ids, dict(zip(ids, raw_prior)))
    skill_records = _unique(_read_list(skill_pool_path))
    explore_records = _unique(_read_list(explore_pool_path))

    if os.path.exists(probe_bank_path):
        probes = _unique(_read_list(probe_bank_path))
    else:
        probes = _hard_capability_probes(skill_records, skills, probe_count, seed)
        _write(probe_bank_path, probes)
    if len(probes) < min_probes:
        raise RuntimeError(f"Only {len(probes)}/{min_probes} capability probes are available")
    _probe_shards(probes, storage_path, probe_save_name, num_shards)
    probe_keys = {record_key(record) for record in probes}
    eligible = [record for record in skill_records if record_key(record) not in probe_keys]
    if len(eligible) < full_skill_target:
        raise RuntimeError(
            f"Probe holdout leaves only {len(eligible)}/{full_skill_target} skill records"
        )

    skill_target = max(1, min(pilot_size - 1, int(round(pilot_size * skill_ratio))))
    explore_target = pilot_size - skill_target
    groups = _canonical_groups(eligible, ids, seed)
    # Do not silently reallocate an unsupported skill's quota to other skills.
    # Exclude it from the pilot prior and keep the original prior separately for
    # auditability; unsupported skills receive zero utility later.
    pilot_prior, baseline_support_missing = _support_constrained_prior(
        prior, skill_target, groups
    )
    baseline_target_quotas, baseline_quotas, baseline_missing = (
        _capacity_constrained_counts(pilot_prior, skill_target, groups)
    )
    if baseline_missing:
        raise RuntimeError(f"Pilot prior still has insufficient support: {baseline_missing}")
    baseline_skill = _ordered_quota_sample(groups, baseline_quotas, seed=seed * 1009)
    baseline_realized = _distribution(baseline_skill, ids)
    baseline_tv = total_variation(baseline_realized, pilot_prior)
    if baseline_tv > max_distribution_tv + 1e-12:
        raise RuntimeError(
            f"Baseline realized TV {baseline_tv:.6f} exceeds {max_distribution_tv:.6f}"
        )
    shared_explore = _random_sample(explore_records, explore_target, seed * 1013)
    baseline_pilot = _pilot_item(
        storage_path=storage_path,
        pilot_prefix=pilot_prefix,
        evaluation_id=BASELINE_EVALUATION_ID,
        kind="baseline",
        skill_id="",
        target_distribution=pilot_prior,
        skill_records=baseline_skill,
        explore_records=shared_explore,
        prior=pilot_prior,
        materialize_datasets=materialize_datasets,
    )
    baseline_pilot.update(
        {
            "target_counts": baseline_target_quotas,
            "quota_shortfalls": baseline_support_missing,
            "pilot_prior_distribution": pilot_prior,
        }
    )
    pilots = [baseline_pilot]

    by_id = {str(skill["id"]): skill for skill in skills}
    skill_plans: Dict[str, Dict[str, object]] = {}
    supported: List[str] = []
    for skill_id in ids:
        target_distribution = build_skill_boost_distribution(pilot_prior, skill_id, rho)
        target_quotas, realized_quotas, missing = _capacity_constrained_counts(
            target_distribution, skill_target, groups
        )
        realized = normalize_probabilities(ids, realized_quotas)
        distribution_tv = total_variation(realized, target_distribution)
        baseline_skill_support_ok = skill_id not in baseline_support_missing
        target_skill_support_ok = len(groups.get(skill_id, ())) >= target_quotas[skill_id]
        support_ok = (
            baseline_skill_support_ok
            and target_skill_support_ok
            and distribution_tv <= max_distribution_tv + 1e-12
        )
        attempts = int(
            normalize_skill_stats(by_id[skill_id].get("stats", {})).get("attempts", 0)
        )
        skill_plans[skill_id] = {
            "skill_id": skill_id,
            "target_distribution": target_distribution,
            "target_counts": target_quotas,
            "realized_counts": realized_quotas,
            "realized_distribution": realized,
            "distribution_tv": distribution_tv,
            "sample_count_per_skill": realized_quotas,
            "duplicate_rate": 0.0,
            "support_ok": support_ok,
            "missing_support": missing,
            "target_skill_support_ok": target_skill_support_ok,
            "baseline_skill_support_ok": baseline_skill_support_ok,
            "prior_probability": prior[skill_id],
            "pilot_prior_probability": pilot_prior[skill_id],
            "selection_attempts": attempts,
            "pilot_selected": False,
            "pilot_evaluation_id": None,
            "status": "eligible" if support_ok else "insufficient_support",
        }
        if support_ok:
            supported.append(skill_id)

    supported.sort(
        key=lambda skill_id: (
            -pilot_prior[skill_id],
            int(skill_plans[skill_id]["selection_attempts"]),
            skill_id,
        )
    )
    selected_ids = supported[:max_pilots]
    for skill_id in selected_ids:
        item = skill_plans[skill_id]
        skill_part = _matched_skill_sample(
            baseline_skill, groups, item["realized_counts"]
        )
        baseline_skill_keys = {record_key(record) for record in baseline_skill}
        boosted_skill_keys = {record_key(record) for record in skill_part}
        shared_skill_count = len(baseline_skill_keys & boosted_skill_keys)
        replaced_skill_count = len(baseline_skill_keys - boosted_skill_keys)
        matched_skill_fraction = shared_skill_count / len(baseline_skill_keys)
        evaluation_id = f"skill:{skill_id}"
        pilot = _pilot_item(
            storage_path=storage_path,
            pilot_prefix=pilot_prefix,
            evaluation_id=evaluation_id,
            kind="skill_boost",
            skill_id=skill_id,
            target_distribution=item["target_distribution"],
            skill_records=skill_part,
            explore_records=shared_explore,
            prior=pilot_prior,
            materialize_datasets=materialize_datasets,
        )
        pilot.update(
            {
                "matched_shared_skill_count": shared_skill_count,
                "matched_replaced_skill_count": replaced_skill_count,
                "matched_skill_fraction": matched_skill_fraction,
                "matched_shared_explore_count": len(shared_explore),
            }
        )
        if pilot["distribution_tv"] > max_distribution_tv + 1e-12:
            raise RuntimeError(
                f"Pilot {skill_id} realized TV {pilot['distribution_tv']:.6f} "
                f"exceeds {max_distribution_tv:.6f}"
            )
        item.update(
            {
                "pilot_selected": True,
                "pilot_evaluation_id": evaluation_id,
                "dataset_name": pilot["dataset_name"],
                "dataset_json": pilot["dataset_json"],
                "matched_shared_skill_count": shared_skill_count,
                "matched_replaced_skill_count": replaced_skill_count,
                "matched_skill_fraction": matched_skill_fraction,
                "matched_shared_explore_count": len(shared_explore),
                "status": "pending_pilot",
            }
        )
        pilots.append(pilot)

    plan = {
        "version": PLAN_VERSION,
        "mode": MODE,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "iteration": int(iteration),
        "source_skill_pool": os.path.abspath(skill_pool_path),
        "source_explore_pool": os.path.abspath(explore_pool_path),
        "source_skill_pool_count": len(skill_records),
        "eligible_skill_pool_count": len(eligible),
        "source_explore_pool_count": len(explore_records),
        "library_path": os.path.abspath(library_path),
        "state_path": os.path.abspath(state_path),
        "probe_bank_path": os.path.abspath(probe_bank_path),
        "probe_save_name": probe_save_name,
        "probe_num_shards": int(num_shards),
        "probe_count": len(probes),
        "probe_keys": sorted(probe_keys),
        "probe_capability_counts": dict(
            Counter(str(item.get("skill_stackelberg_capability")) for item in probes)
        ),
        "prior_distribution": prior,
        "pilot_prior_distribution": pilot_prior,
        "baseline_support_exclusions": baseline_support_missing,
        "rho": float(rho),
        "max_pilots": int(max_pilots),
        "selected_pilot_skills": selected_ids,
        "max_distribution_tv": float(max_distribution_tv),
        "pilot_size": int(pilot_size),
        "pilot_skill_ratio": float(skill_ratio),
        "pilot_skill_count": int(skill_target),
        "pilot_explore_count": int(explore_target),
        "full_skill_target": int(full_skill_target),
        "skill_ids": ids,
        "skills": skill_plans,
        "pilots": pilots,
        "evaluations": {},
        "pilot_runtime": {
            "train_steps": int(pilot_train_steps),
            "pool_size": int(pilot_size),
            "rollout_batch_size": int(pilot_rollout_batch_size),
            "train_group_target": int(pilot_train_group_target),
            "rollout_n": int(pilot_rollout_n),
            "actor_global_batch_size": int(pilot_actor_global_batch_size),
            "optimizer_updates_per_step": int(
                pilot_train_group_target // pilot_actor_global_batch_size
            ),
        },
        "full_runtime": {
            "train_steps": int(full_train_steps),
            "rollout_batch_size": int(full_rollout_batch_size),
            "rollout_n": int(full_rollout_n),
            "actor_global_batch_size": int(full_actor_global_batch_size),
        },
        "selection_status": None,
        "selected_candidate": None,
        "seed": int(seed),
    }
    _write(plan_path, plan)
    return plan


def list_pilots(plan_path: str) -> List[Tuple[str, str]]:
    plan = _read(plan_path)
    if plan.get("mode") != MODE:
        raise RuntimeError(f"Not a marginal-utility plan: {plan_path}")
    return [
        (str(item["evaluation_id"]), str(item["dataset_name"]))
        for item in plan["pilots"]
        if isinstance(item, dict)
    ]


def compute_global_utility(
    pre_capabilities: Mapping[str, object],
    capabilities: Mapping[str, object],
    *,
    regression_lambda: float,
) -> Dict[str, object]:
    if not math.isfinite(regression_lambda) or regression_lambda < 0.0:
        raise ValueError("regression_lambda must be finite and non-negative")
    pre = {str(key): _finite(value) for key, value in pre_capabilities.items()}
    current = {str(key): _finite(value) for key, value in capabilities.items()}
    if not pre or set(pre) != set(current):
        raise RuntimeError("Capability sets must be non-empty and identical")
    weight = 1.0 / len(pre)
    capability_score = sum(weight * current[key] for key in pre)
    regressions = {key: max(0.0, pre[key] - current[key]) for key in pre}
    regression_penalty = sum(weight * value for value in regressions.values())
    return {
        "capability_score": capability_score,
        "regression_penalty": regression_penalty,
        "regression_lambda": float(regression_lambda),
        "global_score": capability_score - regression_lambda * regression_penalty,
        "capabilities": current,
        "regressions": regressions,
    }


def compute_marginal_utility(
    pilot_global_score: float, baseline_global_score: float, rho: float
) -> float:
    if not math.isfinite(rho) or not 0.0 < rho < 1.0:
        raise ValueError("rho must be finite and in (0, 1)")
    values = (float(pilot_global_score), float(baseline_global_score))
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Global scores must be finite")
    return (values[0] - values[1]) / rho


def shrink_marginal_utility(
    raw_utility: float,
    bootstrap_standard_error: float,
    *,
    base_shrinkage: float,
    uncertainty_scale: float,
) -> Tuple[float, float]:
    """Continuously shrink a noisy pilot estimate instead of hard-gating it.

    ``uncertainty_scale`` is the utility scale at which one standard error
    halves the reliability multiplier. The configured utility clip is a
    natural scale because values beyond it are indistinguishable to the
    downstream exponential update.
    """

    values = (
        float(raw_utility),
        float(bootstrap_standard_error),
        float(uncertainty_scale),
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Utility shrinkage inputs must be finite")
    if bootstrap_standard_error < 0.0:
        raise ValueError("bootstrap_standard_error must be non-negative")
    if not 0.0 <= base_shrinkage < 1.0:
        raise ValueError("base_shrinkage must be in [0, 1)")
    if uncertainty_scale <= 0.0:
        raise ValueError("uncertainty_scale must be positive")
    scale_squared = uncertainty_scale * uncertainty_scale
    reliability = scale_squared / (
        scale_squared + bootstrap_standard_error * bootstrap_standard_error
    )
    return raw_utility * (1.0 - base_shrinkage) * reliability, reliability


def closed_form_router_update(
    prior: Mapping[str, object],
    utilities: Mapping[str, object],
    *,
    eta: float,
    utility_clip: float,
    min_probability: float,
) -> Dict[str, float]:
    if not math.isfinite(eta) or eta < 0.0:
        raise ValueError("eta must be finite and non-negative")
    if not math.isfinite(utility_clip) or utility_clip <= 0.0:
        raise ValueError("utility_clip must be finite and positive")
    if not math.isfinite(min_probability) or min_probability < 0.0:
        raise ValueError("min_probability must be finite and non-negative")
    ids = [str(key) for key in prior]
    baseline = build_baseline_distribution(ids, prior)
    cleaned = {key: _finite(utilities.get(key), 0.0) for key in ids}
    if all(abs(value) <= 1e-15 for value in cleaned.values()):
        return baseline
    return mirror_descent_update(
        baseline,
        cleaned,
        eta=eta,
        utility_clip=utility_clip,
        min_probability=min_probability,
    )


def build_support_plan(
    *,
    skill_pool_path: str,
    library_path: str,
    state_path: str,
    output_path: str,
    iteration: int,
    full_skill_target: int,
    pilot_size: int,
    skill_ratio: float,
    rho: float,
    eta: float,
    utility_clip: float,
    min_probability: float,
    probe_count: int,
    support_reserve_per_skill: int = 0,
) -> Dict[str, object]:
    """Plan deficit-weighted generation so every active skill has unique support."""

    if full_skill_target <= 0 or pilot_size <= 1:
        raise ValueError("Support planning targets must be positive")
    if not 0.0 < skill_ratio < 1.0:
        raise ValueError("skill_ratio must be in (0, 1)")
    if probe_count < 0 or support_reserve_per_skill < 0:
        raise ValueError("Support reserves must be non-negative")
    build_skill_boost_distribution({"validation": 1.0}, "validation", rho)

    skills = load_skill_library(library_path, create=False)
    ids = [str(skill["id"]) for skill in skills]
    raw_prior = sampling_weights(
        skills,
        current_iteration=iteration,
        use_quality=os.getenv("SKILL_SP_USE_QUALITY", "1").lower()
        in {"1", "true", "yes"},
        use_exploration=os.getenv("SKILL_SP_USE_EXPLORATION", "1").lower()
        in {"1", "true", "yes"},
        use_decay=os.getenv("SKILL_SP_USE_DECAY", "0").lower()
        in {"1", "true", "yes"},
        router_mode="stackelberg_marginal",
        router_state_path=state_path,
        library_path=library_path,
    )
    prior = build_baseline_distribution(ids, dict(zip(ids, raw_prior)))
    records = _unique(_read_list(skill_pool_path)) if os.path.exists(skill_pool_path) else []
    available = Counter(str(record.get("skill_id") or "") for record in records)
    pilot_skill_target = max(
        1, min(pilot_size - 1, int(round(pilot_size * skill_ratio)))
    )
    baseline_counts = _largest_remainder_counts(prior, pilot_skill_target)
    active_capabilities = {capability_for_skill(skill) for skill in skills}
    automatic_reserve = (
        int(math.ceil(probe_count / len(active_capabilities)))
        if active_capabilities
        else 0
    )
    reserve = support_reserve_per_skill or automatic_reserve

    requirements: Dict[str, Dict[str, object]] = {}
    deficits: Dict[str, int] = {}
    for skill_id in ids:
        boosted = build_skill_boost_distribution(prior, skill_id, rho)
        boosted_counts = _largest_remainder_counts(boosted, pilot_skill_target)
        extreme_utilities = {key: -utility_clip for key in ids}
        extreme_utilities[skill_id] = utility_clip
        maximum_formal_distribution = closed_form_router_update(
            prior,
            extreme_utilities,
            eta=eta,
            utility_clip=utility_clip,
            min_probability=min_probability,
        )
        maximum_formal_counts = _largest_remainder_counts(
            maximum_formal_distribution, full_skill_target
        )
        required_eligible = max(
            baseline_counts[skill_id],
            boosted_counts[skill_id],
            maximum_formal_counts[skill_id],
        )
        required_pool = required_eligible + reserve
        observed = int(available.get(skill_id, 0))
        deficit = max(0, required_pool - observed)
        deficits[skill_id] = deficit
        requirements[skill_id] = {
            "available": observed,
            "baseline_pilot_required": baseline_counts[skill_id],
            "boosted_pilot_required": boosted_counts[skill_id],
            "maximum_formal_probability": maximum_formal_distribution[skill_id],
            "maximum_formal_required": maximum_formal_counts[skill_id],
            "holdout_reserve": reserve,
            "required": required_pool,
            "deficit": deficit,
        }

    total_deficit = sum(deficits.values())
    generation_distribution = normalize_probabilities(
        ids, deficits if total_deficit else prior
    )
    plan = {
        "version": 1,
        "mode": "stackelberg_marginal_support",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "iteration": int(iteration),
        "prior_distribution": prior,
        "generation_distribution": generation_distribution,
        "probabilities": generation_distribution,
        "requirements": requirements,
        "deficits": deficits,
        "total_deficit": total_deficit,
        "support_complete": total_deficit == 0,
        "unique_pool_count": len(records),
        "pilot_skill_target": pilot_skill_target,
        "full_skill_target": int(full_skill_target),
        "probe_count": int(probe_count),
        "support_reserve_per_skill": reserve,
    }
    _write(output_path, plan)
    return plan


def _bootstrap_interval(
    *,
    plan: Mapping[str, object],
    candidate_id: str,
    regression_lambda: float,
    rho: float,
    bootstrap_samples: int,
    confidence_level: float,
    seed: int,
) -> Dict[str, float]:
    if bootstrap_samples <= 0 or not 0.5 < confidence_level < 1.0:
        raise ValueError(
            "bootstrap_samples must be positive and confidence_level must be in (0.5, 1)"
        )
    evaluations = plan["evaluations"]
    pre_values = evaluations[PRE_EVALUATION_ID]["per_probe"]
    baseline_values = evaluations[BASELINE_EVALUATION_ID]["per_probe"]
    candidate_values = evaluations[candidate_id]["per_probe"]
    probes = _read_list(str(plan["probe_bank_path"]))
    keys_by_capability: Dict[str, List[str]] = defaultdict(list)
    for probe in probes:
        key = record_key(probe)
        capability = str(probe["skill_stackelberg_capability"])
        if key not in pre_values or key not in baseline_values or key not in candidate_values:
            raise RuntimeError(f"Missing paired marginal probe value: {key}")
        keys_by_capability[capability].append(key)

    rng = random.Random(seed)
    utilities: List[float] = []
    for _ in range(bootstrap_samples):
        pre_capabilities: Dict[str, float] = {}
        baseline_capabilities: Dict[str, float] = {}
        candidate_capabilities: Dict[str, float] = {}
        for capability, keys in sorted(keys_by_capability.items()):
            sampled = [keys[rng.randrange(len(keys))] for _ in keys]
            pre_capabilities[capability] = sum(
                _finite(pre_values[key]) for key in sampled
            ) / len(sampled)
            baseline_capabilities[capability] = sum(
                _finite(baseline_values[key]) for key in sampled
            ) / len(sampled)
            candidate_capabilities[capability] = sum(
                _finite(candidate_values[key]) for key in sampled
            ) / len(sampled)
        baseline_score = compute_global_utility(
            pre_capabilities,
            baseline_capabilities,
            regression_lambda=regression_lambda,
        )["global_score"]
        candidate_score = compute_global_utility(
            pre_capabilities,
            candidate_capabilities,
            regression_lambda=regression_lambda,
        )["global_score"]
        utilities.append(compute_marginal_utility(candidate_score, baseline_score, rho))

    mean = sum(utilities) / len(utilities)
    variance = (
        sum((value - mean) ** 2 for value in utilities) / (len(utilities) - 1)
        if len(utilities) > 1
        else 0.0
    )
    standard_error = math.sqrt(max(0.0, variance))
    utilities.sort()
    alpha = (1.0 - confidence_level) / 2.0
    lower = utilities[max(0, min(len(utilities) - 1, int(alpha * len(utilities))))]
    median = utilities[len(utilities) // 2]
    upper_index = int((1.0 - alpha) * len(utilities)) - 1
    upper = utilities[max(0, min(len(utilities) - 1, upper_index))]
    return {
        "lower": lower,
        "median": median,
        "upper": upper,
        "standard_error": standard_error,
    }


def finalize_marginal_plan(
    *,
    plan_path: str,
    skill_output_path: str,
    state_path: str,
    report_path: str,
    distribution_path: str,
    eta: float,
    utility_clip: float,
    utility_shrinkage: float,
    min_probability: float,
    regression_lambda: float,
    confidence_gate: bool,
    bootstrap_samples: int,
    confidence_level: float,
    seed: int,
    avoid_pool_path: str = "",
) -> Dict[str, object]:
    if not 0.0 <= utility_shrinkage < 1.0:
        raise ValueError("utility_shrinkage must be in [0, 1)")
    plan = _read(plan_path)
    if plan.get("mode") != MODE:
        raise RuntimeError(f"Not a marginal-utility plan: {plan_path}")
    evaluations = plan["evaluations"]
    for required in (PRE_EVALUATION_ID, BASELINE_EVALUATION_ID):
        if required not in evaluations:
            raise RuntimeError(f"Missing marginal evaluation: {required}")
    for pilot in plan["pilots"]:
        evaluation_id = str(pilot["evaluation_id"])
        if evaluation_id not in evaluations:
            raise RuntimeError(f"Missing marginal pilot evaluation: {evaluation_id}")

    pre_capabilities = evaluations[PRE_EVALUATION_ID]["capabilities"]
    pre_summary = compute_global_utility(
        pre_capabilities, pre_capabilities, regression_lambda=regression_lambda
    )
    baseline_summary = compute_global_utility(
        pre_capabilities,
        evaluations[BASELINE_EVALUATION_ID]["capabilities"],
        regression_lambda=regression_lambda,
    )
    rho = float(plan["rho"])
    original_prior = {
        str(key): float(value) for key, value in plan["prior_distribution"].items()
    }
    prior = {
        str(key): float(value)
        for key, value in plan.get("pilot_prior_distribution", plan["prior_distribution"]).items()
    }
    utilities: Dict[str, float] = {}
    skill_results: Dict[str, Dict[str, object]] = {}

    for index, skill_id in enumerate(plan["skill_ids"]):
        item = dict(plan["skills"][skill_id])
        result: Dict[str, object] = {
            "target_distribution": item["target_distribution"],
            "target_counts": item["target_counts"],
            "realized_counts": item["realized_counts"],
            "realized_distribution": item["realized_distribution"],
            "sample_count_per_skill": item["sample_count_per_skill"],
            "duplicate_rate": item["duplicate_rate"],
            "distribution_tv": item["distribution_tv"],
            "support_ok": item["support_ok"],
            "target_skill_support_ok": item["target_skill_support_ok"],
            "missing_support": item["missing_support"],
            "pilot_selected": item["pilot_selected"],
            "matched_shared_skill_count": item.get("matched_shared_skill_count"),
            "matched_replaced_skill_count": item.get("matched_replaced_skill_count"),
            "matched_skill_fraction": item.get("matched_skill_fraction"),
            "matched_shared_explore_count": item.get("matched_shared_explore_count"),
            "status": item["status"],
            "raw_marginal_utility": 0.0,
            "marginal_utility": 0.0,
        }
        evaluation_id = item.get("pilot_evaluation_id")
        if item["pilot_selected"] and evaluation_id:
            evaluation = evaluations[str(evaluation_id)]
            summary = compute_global_utility(
                pre_capabilities,
                evaluation["capabilities"],
                regression_lambda=regression_lambda,
            )
            raw_utility = compute_marginal_utility(
                float(summary["global_score"]),
                float(baseline_summary["global_score"]),
                rho,
            )
            interval = _bootstrap_interval(
                plan=plan,
                candidate_id=str(evaluation_id),
                regression_lambda=regression_lambda,
                rho=rho,
                bootstrap_samples=bootstrap_samples,
                confidence_level=confidence_level,
                seed=seed + index * 1009,
            )
            shrunk, uncertainty_reliability = shrink_marginal_utility(
                raw_utility,
                interval["standard_error"],
                base_shrinkage=utility_shrinkage,
                uncertainty_scale=utility_clip,
            )
            gated = bool(
                confidence_gate
                and interval["lower"] <= 0.0 <= interval["upper"]
            )
            effective = 0.0 if gated else shrunk
            clipped = max(-utility_clip, min(utility_clip, effective))
            result.update(
                {
                    "status": "confidence_gated" if gated else "estimated",
                    "pilot_global_score": summary["global_score"],
                    "pilot_capability_score": summary["capability_score"],
                    "pilot_regression_penalty": summary["regression_penalty"],
                    "capability_scores": summary["capabilities"],
                    "delta_vs_baseline": {
                        key: _finite(summary["capabilities"][key])
                        - _finite(baseline_summary["capabilities"][key])
                        for key in pre_capabilities
                    },
                    "raw_marginal_utility": raw_utility,
                    "bootstrap_interval": {
                        "lower": interval["lower"],
                        "median": interval["median"],
                        "upper": interval["upper"],
                        "confidence_level": confidence_level,
                    },
                    "bootstrap_standard_error": interval["standard_error"],
                    "uncertainty_reliability": uncertainty_reliability,
                    "utility_after_shrinkage": shrunk,
                    "confidence_gated": gated,
                    "marginal_utility": clipped,
                }
            )
            utilities[skill_id] = clipped
        else:
            result["status"] = (
                "insufficient_support" if not item["support_ok"] else "not_piloted"
            )
            utilities[skill_id] = 0.0
        skill_results[skill_id] = result

    final_distribution = closed_form_router_update(
        prior,
        utilities,
        eta=eta,
        utility_clip=utility_clip,
        min_probability=min_probability,
    )
    source = _unique(_read_list(str(plan["source_skill_pool"])))
    probe_keys = set(plan["probe_keys"])
    avoid_keys = (
        {record_key(record) for record in _unique(_read_list(avoid_pool_path))}
        if avoid_pool_path
        else set()
    )
    eligible = [
        record
        for record in source
        if record_key(record) not in probe_keys and record_key(record) not in avoid_keys
    ]
    ids = [str(key) for key in plan["skill_ids"]]
    groups = _canonical_groups(eligible, ids, seed + 104729)
    unconstrained_final_distribution = dict(final_distribution)
    formal_prior, formal_support_exclusions = _support_constrained_prior(
        final_distribution, int(plan["full_skill_target"]), groups
    )
    final_distribution = normalize_probabilities(ids, formal_prior)
    full_target_quotas, full_quotas, formal_shortfalls = _capacity_constrained_counts(
        final_distribution, int(plan["full_skill_target"]), groups
    )
    formal_records = _ordered_quota_sample(groups, full_quotas, seed=seed + 130363)
    formal_realized = _distribution(formal_records, ids)
    formal_tv = total_variation(formal_realized, final_distribution)
    max_tv = float(plan["max_distribution_tv"])
    if formal_tv > max_tv + 1e-12:
        raise RuntimeError(f"Formal realized TV {formal_tv:.6f} exceeds {max_tv:.6f}")
    _write(skill_output_path, formal_records)

    objective = {
        "metric": "marginal_global_capability_utility",
        "formula": "(J(skill_boost)-J(baseline))/rho",
        "router_update": "P_i proportional to H_i * exp(eta * utility_i)",
        "selected_candidate": "closed_form_marginal",
        "rho": rho,
        "eta": float(eta),
        "utility_clip": float(utility_clip),
        "utility_shrinkage": float(utility_shrinkage),
        "min_probability": float(min_probability),
        "regression_lambda": float(regression_lambda),
        "confidence_gate": bool(confidence_gate),
        "bootstrap_samples": int(bootstrap_samples),
        "confidence_level": float(confidence_level),
        "pre_global_score": pre_summary["global_score"],
        "baseline_global_score": baseline_summary["global_score"],
        "baseline_capability_score": baseline_summary["capability_score"],
        "baseline_regression_penalty": baseline_summary["regression_penalty"],
        "utility_vector": utilities,
        "skills": skill_results,
        "unconstrained_final_distribution": unconstrained_final_distribution,
        "formal_support_exclusions": formal_support_exclusions,
        "final_distribution": final_distribution,
        "formal_realized_distribution": formal_realized,
        "formal_target_sample_count_per_skill": full_target_quotas,
        "formal_sample_count_per_skill": full_quotas,
        "formal_quota_shortfalls": formal_shortfalls,
        "formal_duplicate_rate": _duplicate_rate(formal_records),
        "formal_distribution_tv": formal_tv,
    }
    try:
        old_state = load_router_state(state_path, use_cache=False)
    except (OSError, ValueError, json.JSONDecodeError):
        old_state = {}
    history = old_state.get("history", []) if isinstance(old_state, dict) else []
    history = list(history)[-99:] if isinstance(history, list) else []
    history.append(
        {
            "iteration": int(plan["iteration"]),
            "source": MODE,
            "probabilities_before": prior,
            "probabilities_after": final_distribution,
            "utilities": utilities,
            "objective": objective,
        }
    )
    state = {
        "version": 1,
        "status": "pending_formal_training",
        "mode": MODE,
        "iteration": int(plan["iteration"]),
        "eta": float(eta),
        "utility_clip": float(utility_clip),
        "min_probability": float(min_probability),
        "probabilities": final_distribution,
        "skills": {
            skill_id: {
                **skill_results[skill_id],
                "probability_before": prior[skill_id],
                "probability": final_distribution[skill_id],
                "utility_source": MODE,
                "last_updated_iteration": int(plan["iteration"]),
            }
            for skill_id in ids
        },
        "objective": objective,
        "history": history,
    }
    report = {
        "version": PLAN_VERSION,
        "mode": MODE,
        "iteration": int(plan["iteration"]),
        "prior_distribution": prior,
        "original_prior_distribution": original_prior,
        "pilot_prior_distribution": prior,
        "baseline_support_exclusions": plan.get("baseline_support_exclusions", {}),
        "rho": rho,
        "baseline_global_score": baseline_summary["global_score"],
        "baseline_pilot": {
            key: plan["pilots"][0][key]
            for key in (
                "target_distribution",
                "target_counts",
                "realized_distribution",
                "sample_count_per_skill",
                "quota_shortfalls",
                "duplicate_rate",
                "distribution_tv",
                "pilot_size",
                "pilot_skill_count",
                "pilot_explore_count",
            )
        },
        "pre_capabilities": pre_capabilities,
        "baseline_capabilities": baseline_summary["capabilities"],
        "skills": skill_results,
        "utility_vector": utilities,
        "unconstrained_final_distribution": unconstrained_final_distribution,
        "formal_support_exclusions": formal_support_exclusions,
        "final_distribution": final_distribution,
        "eta": float(eta),
        "objective": objective,
        "pilot_config": {
            "max_pilots": plan["max_pilots"],
            "selected_skills": plan["selected_pilot_skills"],
            "pilot_size": plan["pilot_size"],
            "skill_ratio": plan["pilot_skill_ratio"],
            "runtime": plan["pilot_runtime"],
            "probe_count": plan["probe_count"],
        },
        "shared_pool": {
            "source_skill_count": plan["source_skill_pool_count"],
            "eligible_skill_count": plan["eligible_skill_pool_count"],
            "source_explore_count": plan["source_explore_pool_count"],
            "max_distribution_tv": plan["max_distribution_tv"],
        },
        "full_training_config": plan["full_runtime"],
        "router_state_status": "pending_formal_training",
        "state_path": os.path.abspath(state_path),
        "skill_output_path": os.path.abspath(skill_output_path),
        "distribution_path": os.path.abspath(distribution_path),
    }
    _write(report_path, report)
    _write(
        distribution_path,
        {
            "version": 1,
            "status": "pending_formal_training",
            "mode": MODE,
            "iteration": int(plan["iteration"]),
            "prior_distribution": prior,
            "probabilities": final_distribution,
            "utilities": utilities,
        },
    )
    plan.update(
        {
            "selected_candidate": "closed_form_marginal",
            "selection_status": "pending_formal_training",
            "selection_report_path": os.path.abspath(report_path),
            "distribution_path": os.path.abspath(distribution_path),
            "pending_router_state": state,
        }
    )
    _write(plan_path, plan)
    return report


def commit_marginal_selection(
    *,
    plan_path: str,
    state_path: str,
    solver_pool_path: str,
    model_path: str,
) -> Dict[str, object]:
    """Commit state and its directly loadable distribution artifact together."""

    state = _commit_selection(
        plan_path=plan_path,
        state_path=state_path,
        solver_pool_path=solver_pool_path,
        model_path=model_path,
    )
    plan = _read(plan_path)
    distribution_path = str(plan.get("distribution_path") or "")
    if not distribution_path:
        raise RuntimeError("Marginal plan is missing its distribution artifact path")
    distribution = _read(distribution_path)
    distribution.update(
        {
            "status": "committed",
            "committed_at": state["committed_at"],
            "formal_model_path": state["formal_model_path"],
            "formal_dataset_path": state["formal_dataset_path"],
            "formal_dataset_sha256": state["formal_dataset_sha256"],
        }
    )
    _write(distribution_path, distribution)
    return state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stackelberg marginal-global-utility curriculum utilities"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--skill-pool", required=True)
    prepare.add_argument("--explore-pool", required=True)
    prepare.add_argument("--library-path", required=True)
    prepare.add_argument("--state-path", required=True)
    prepare.add_argument("--storage-path", required=True)
    prepare.add_argument("--plan-path", required=True)
    prepare.add_argument("--probe-bank-path", required=True)
    prepare.add_argument("--probe-save-name", required=True)
    prepare.add_argument("--pilot-prefix", required=True)
    prepare.add_argument("--iteration", type=int, required=True)
    prepare.add_argument("--pilot-size", type=int, default=384)
    prepare.add_argument("--skill-ratio", type=float, default=0.5)
    prepare.add_argument("--full-skill-target", type=int, required=True)
    prepare.add_argument("--probe-count", type=int, default=256)
    prepare.add_argument("--min-probes", type=int, default=64)
    prepare.add_argument("--num-shards", type=int, default=2)
    prepare.add_argument("--rho", type=float, default=0.15)
    prepare.add_argument("--max-pilots", type=int, default=8)
    prepare.add_argument("--max-distribution-tv", type=float, default=0.05)
    prepare.add_argument("--seed", type=int, default=1)
    prepare.add_argument("--pilot-train-steps", type=int, default=1)
    prepare.add_argument("--pilot-rollout-batch-size", type=int, default=384)
    prepare.add_argument("--pilot-train-group-target", type=int, default=128)
    prepare.add_argument("--pilot-rollout-n", type=int, default=5)
    prepare.add_argument("--pilot-actor-global-batch-size", type=int, default=128)
    prepare.add_argument("--full-train-steps", type=int, default=15)
    prepare.add_argument("--full-rollout-batch-size", type=int, default=128)
    prepare.add_argument("--full-rollout-n", type=int, default=5)
    prepare.add_argument("--full-actor-global-batch-size", type=int, default=128)

    support = commands.add_parser("support-plan")
    support.add_argument("--skill-pool", required=True)
    support.add_argument("--library-path", required=True)
    support.add_argument("--state-path", required=True)
    support.add_argument("--output-path", required=True)
    support.add_argument("--iteration", type=int, required=True)
    support.add_argument("--full-skill-target", type=int, required=True)
    support.add_argument("--pilot-size", type=int, default=384)
    support.add_argument("--skill-ratio", type=float, default=0.5)
    support.add_argument("--rho", type=float, default=0.15)
    support.add_argument("--eta", type=float, default=2.0)
    support.add_argument("--utility-clip", type=float, default=0.1)
    support.add_argument("--min-probability", type=float, default=0.005)
    support.add_argument("--probe-count", type=int, default=256)
    support.add_argument("--support-reserve-per-skill", type=int, default=0)

    listing = commands.add_parser("list-pilots")
    listing.add_argument("--plan-path", required=True)

    record = commands.add_parser("record")
    record.add_argument("--plan-path", required=True)
    record.add_argument("--evaluation-id", required=True)
    record.add_argument("--storage-path", required=True)
    record.add_argument("--save-name", required=True)
    record.add_argument("--num-shards", type=int, required=True)
    record.add_argument("--num-samples", type=int, required=True)
    record.add_argument("--model-path", required=True)
    record.add_argument("--remove-result-files", action="store_true")

    finalize = commands.add_parser("finalize")
    finalize.add_argument("--plan-path", required=True)
    finalize.add_argument("--skill-output", required=True)
    finalize.add_argument("--state-path", required=True)
    finalize.add_argument("--report-path", required=True)
    finalize.add_argument("--distribution-path", required=True)
    finalize.add_argument("--avoid-pool", default="")
    finalize.add_argument("--eta", type=float, default=2.0)
    finalize.add_argument("--utility-clip", type=float, default=0.1)
    finalize.add_argument("--utility-shrinkage", type=float, default=0.25)
    finalize.add_argument("--min-probability", type=float, default=0.005)
    finalize.add_argument("--regression-lambda", type=float, default=1.0)
    finalize.add_argument("--disable-confidence-gate", action="store_true")
    finalize.add_argument("--bootstrap-samples", type=int, default=2000)
    finalize.add_argument("--confidence-level", type=float, default=0.95)
    finalize.add_argument("--seed", type=int, default=104729)

    commit = commands.add_parser("commit")
    commit.add_argument("--plan-path", required=True)
    commit.add_argument("--state-path", required=True)
    commit.add_argument("--solver-pool", required=True)
    commit.add_argument("--model-path", required=True)

    cleanup = commands.add_parser("cleanup-pilot")
    cleanup.add_argument("--storage-path", required=True)
    cleanup.add_argument("--experiment-name", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "prepare":
        plan = prepare_marginal_plan(
            skill_pool_path=args.skill_pool,
            explore_pool_path=args.explore_pool,
            library_path=args.library_path,
            state_path=args.state_path,
            storage_path=args.storage_path,
            plan_path=args.plan_path,
            probe_bank_path=args.probe_bank_path,
            probe_save_name=args.probe_save_name,
            pilot_prefix=args.pilot_prefix,
            iteration=args.iteration,
            pilot_size=args.pilot_size,
            skill_ratio=args.skill_ratio,
            full_skill_target=args.full_skill_target,
            probe_count=args.probe_count,
            min_probes=args.min_probes,
            num_shards=args.num_shards,
            rho=args.rho,
            max_pilots=args.max_pilots,
            max_distribution_tv=args.max_distribution_tv,
            seed=args.seed,
            pilot_train_steps=args.pilot_train_steps,
            pilot_rollout_batch_size=args.pilot_rollout_batch_size,
            pilot_train_group_target=args.pilot_train_group_target,
            pilot_rollout_n=args.pilot_rollout_n,
            pilot_actor_global_batch_size=args.pilot_actor_global_batch_size,
            full_train_steps=args.full_train_steps,
            full_rollout_batch_size=args.full_rollout_batch_size,
            full_rollout_n=args.full_rollout_n,
            full_actor_global_batch_size=args.full_actor_global_batch_size,
        )
        print(f"STACKELBERG_MARGINAL_PILOT_COUNT={len(plan['pilots'])}")
        print(
            "STACKELBERG_MARGINAL_SELECTED_SKILLS="
            + ",".join(plan["selected_pilot_skills"])
        )
        print(f"STACKELBERG_MARGINAL_PROBE_COUNT={plan['probe_count']}")
    elif args.command == "support-plan":
        support_plan = build_support_plan(
            skill_pool_path=args.skill_pool,
            library_path=args.library_path,
            state_path=args.state_path,
            output_path=args.output_path,
            iteration=args.iteration,
            full_skill_target=args.full_skill_target,
            pilot_size=args.pilot_size,
            skill_ratio=args.skill_ratio,
            rho=args.rho,
            eta=args.eta,
            utility_clip=args.utility_clip,
            min_probability=args.min_probability,
            probe_count=args.probe_count,
            support_reserve_per_skill=args.support_reserve_per_skill,
        )
        print(
            "STACKELBERG_MARGINAL_SUPPORT_DEFICIT="
            f"{support_plan['total_deficit']}"
        )
        print(
            "STACKELBERG_MARGINAL_SUPPORT_COMPLETE="
            f"{int(support_plan['support_complete'])}"
        )
    elif args.command == "list-pilots":
        for evaluation_id, dataset_name in list_pilots(args.plan_path):
            print(f"{evaluation_id}\t{dataset_name}")
    elif args.command == "record":
        result = record_evaluation(
            plan_path=args.plan_path,
            candidate_id=args.evaluation_id,
            storage_path=args.storage_path,
            save_name=args.save_name,
            num_shards=args.num_shards,
            num_samples=args.num_samples,
            model_path=args.model_path,
            remove_result_files=args.remove_result_files,
        )
        print(f"STACKELBERG_MARGINAL_EVAL_ID={args.evaluation_id}")
        print(f"STACKELBERG_MARGINAL_EVAL_OVERALL={result['overall']:.6f}")
    elif args.command == "finalize":
        report = finalize_marginal_plan(
            plan_path=args.plan_path,
            skill_output_path=args.skill_output,
            state_path=args.state_path,
            report_path=args.report_path,
            distribution_path=args.distribution_path,
            eta=args.eta,
            utility_clip=args.utility_clip,
            utility_shrinkage=args.utility_shrinkage,
            min_probability=args.min_probability,
            regression_lambda=args.regression_lambda,
            confidence_gate=not args.disable_confidence_gate,
            bootstrap_samples=args.bootstrap_samples,
            confidence_level=args.confidence_level,
            seed=args.seed,
            avoid_pool_path=args.avoid_pool,
        )
        print(
            "STACKELBERG_MARGINAL_BASELINE_GLOBAL_SCORE="
            f"{report['baseline_global_score']:.6f}"
        )
        print(
            "STACKELBERG_MARGINAL_FINAL_DISTRIBUTION="
            + json.dumps(report["final_distribution"], sort_keys=True)
        )
    elif args.command == "commit":
        state = commit_marginal_selection(
            plan_path=args.plan_path,
            state_path=args.state_path,
            solver_pool_path=args.solver_pool,
            model_path=args.model_path,
        )
        print(f"STACKELBERG_MARGINAL_COMMITTED={int(state['status'] == 'committed')}")
    elif args.command == "cleanup-pilot":
        removed = cleanup_pilot(args.storage_path, args.experiment_name)
        print(f"STACKELBERG_MARGINAL_PILOT_REMOVED={int(removed)}")


if __name__ == "__main__":
    main()
