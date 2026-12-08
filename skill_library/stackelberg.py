"""Black-box Stackelberg curriculum search for Skill-SP."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from safe_json import sanitize_for_json
from skill_library.library import (
    load_skill_library,
    normalize_skill_stats,
    sampling_weights,
    skill_quality_score,
)
from skill_library.router import load_router_state, normalize_probabilities, save_router_state


PLAN_VERSION = 1
DEFAULT_CANDIDATES = (
    "skillsp",
    "frontier",
    "retention",
    "semantic_balanced",
    "exploration",
)
CAPABILITIES = (
    "grounding",
    "schema_adherence",
    "serialization",
    "optional_parameters",
    "argument_completeness",
    "function_selection",
    "type_correctness",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read(path: str) -> object:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _read_list(path: str) -> List[Dict[str, object]]:
    payload = _read(path)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON list: {path}")
    return [dict(item) for item in payload if isinstance(item, dict)]


def _write(path: str, payload: object) -> None:
    resolved = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(resolved), exist_ok=True)
    temporary = f"{resolved}.{os.getpid()}.tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(sanitize_for_json(payload), file, indent=2, ensure_ascii=False, sort_keys=True)
            file.write("\n")
            file.flush()
            try:
                os.fsync(file.fileno())
            except OSError:
                pass
        os.replace(temporary, resolved)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _number(value: object, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _enabled(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "y"}


def record_key(record: Mapping[str, object]) -> str:
    explicit = str(record.get("skill_stackelberg_probe_key") or "").strip()
    if explicit:
        return explicit
    system = str(record.get("system") or "").strip()
    user = str(record.get("user") or record.get("question") or record.get("problem") or "").strip()
    return hashlib.sha256(f"{system}\n\n{user}".strip().encode("utf-8", "replace")).hexdigest()


def _normalize(ids: Sequence[str], values: Mapping[str, object]) -> Dict[str, float]:
    return normalize_probabilities(ids, values)


def kl_divergence(distribution: Mapping[str, float], prior: Mapping[str, float]) -> float:
    epsilon = 1e-300
    return sum(
        probability * math.log(max(probability, epsilon) / max(float(prior.get(key, 0.0)), epsilon))
        for key, probability in distribution.items()
        if probability > 0.0
    )


def total_variation(lhs: Mapping[str, float], rhs: Mapping[str, float]) -> float:
    return 0.5 * sum(abs(float(lhs.get(key, 0.0)) - float(rhs.get(key, 0.0))) for key in lhs)


def _blend(prior: Mapping[str, float], target: Mapping[str, float], mix: float) -> Dict[str, float]:
    ids = list(prior)
    return _normalize(
        ids,
        {key: mix * prior[key] + (1.0 - mix) * float(target.get(key, 0.0)) for key in ids},
    )


def _bounded(
    prior: Mapping[str, float],
    target: Mapping[str, float],
    *,
    prior_mix: float,
    max_kl: float,
) -> Tuple[Dict[str, float], float]:
    if not 0.0 <= prior_mix <= 1.0:
        raise ValueError("prior_mix must be in [0, 1]")
    if max_kl < 0.0 or not math.isfinite(max_kl):
        raise ValueError("max_kl must be finite and non-negative")
    candidate = _blend(prior, target, prior_mix)
    if kl_divergence(candidate, prior) <= max_kl:
        return candidate, prior_mix
    lower, upper = prior_mix, 1.0
    for _ in range(64):
        middle = (lower + upper) / 2.0
        if kl_divergence(_blend(prior, target, middle), prior) > max_kl:
            lower = middle
        else:
            upper = middle
    return _blend(prior, target, upper), upper


def capability_for_text(text: str) -> str:
    text = " ".join(str(text or "").lower().split())
    groups = (
        ("optional_parameters", ("optional", "omit when", "only when provided", "do not include extra")),
        ("serialization", ("serialize", "tool_call", "direct object", "json format")),
        ("type_correctness", ("timestamp", "yyyy-mm", "integer", "boolean", "list of")),
        ("grounding", ("<obs>", "observation", "copy exactly", "grounded", "latest active")),
        ("argument_completeness", ("required parameter", "required field", "all required", "missing required")),
        ("schema_adherence", ("schema", "defined tool", "parameter rule", "tool definition")),
        ("function_selection", ("distractor", "disambiguation", "intent routing", "lifecycle")),
    )
    for capability, keywords in groups:
        if any(keyword in text for keyword in keywords):
            return capability
    return "function_selection"


def capability_for_skill(skill: Mapping[str, object]) -> str:
    explicit = str(skill.get("capability") or skill.get("capability_group") or "").strip()
    if explicit in CAPABILITIES:
        return explicit
    return capability_for_text(
        "\n".join(
            str(skill.get(key) or "")
            for key in ("name", "description", "reference", "solver_rules", "validator_spec")
        )
    )


def build_candidate_curricula(
    skills: Sequence[Dict[str, object]],
    *,
    iteration: int,
    library_path: str,
    candidate_ids: Sequence[str] = DEFAULT_CANDIDATES,
    prior_mix: float = 0.5,
    max_kl: float = 0.12,
) -> Tuple[Dict[str, float], List[Dict[str, object]]]:
    ids = [str(skill["id"]) for skill in skills]
    if not ids:
        raise ValueError("Cannot construct curricula for an empty skill library")
    unknown = sorted(set(candidate_ids) - set(DEFAULT_CANDIDATES))
    if unknown:
        raise ValueError(f"Unknown candidates: {', '.join(unknown)}")
    if "skillsp" not in candidate_ids:
        raise ValueError("Candidate set must include skillsp")

    raw_prior = sampling_weights(
        skills,
        current_iteration=iteration,
        use_quality=_enabled("SKILL_SP_USE_QUALITY", "1"),
        use_exploration=_enabled("SKILL_SP_USE_EXPLORATION", "1"),
        use_decay=_enabled("SKILL_SP_USE_DECAY", "0"),
        router_mode="heuristic",
        library_path=library_path,
    )
    prior = _normalize(ids, dict(zip(ids, raw_prior)))
    by_id = {str(skill["id"]): skill for skill in skills}
    stats = {key: normalize_skill_stats(by_id[key].get("stats", {})) for key in ids}
    targets: Dict[str, Dict[str, float]] = {"skillsp": dict(prior)}
    frontier = {}
    for key in ids:
        attempts = int(stats[key].get("attempts", 0))
        p_hat = _number(stats[key].get("avg_p_hat"), 0.5) if attempts > 0 else 0.5
        frontier[key] = math.exp(-abs(p_hat - 0.5) / 0.18) * (
            1.0 + 1.0 / math.sqrt(attempts + 1.0)
        )
    targets["frontier"] = _normalize(ids, frontier)
    targets["retention"] = _normalize(
        ids,
        {
            key: 0.25
            + max(_number(stats[key].get("avg_p_hat"), 0.5), skill_quality_score(by_id[key]))
            for key in ids
        },
    )
    targets["exploration"] = _normalize(
        ids,
        {
            key: 1.0 / math.sqrt(float(stats[key].get("attempts", 0)) + 1.0)
            + (0.25 if int(by_id[key].get("added_iteration", 0)) >= iteration else 0.0)
            for key in ids
        },
    )
    groups: Dict[str, List[str]] = defaultdict(list)
    for skill in skills:
        groups[capability_for_skill(skill)].append(str(skill["id"]))
    semantic = {}
    for group_ids in groups.values():
        local = sum(prior[key] for key in group_ids)
        for key in group_ids:
            semantic[key] = prior[key] / local / len(groups)
    targets["semantic_balanced"] = _normalize(ids, semantic)

    labels = {
        "skillsp": "Skill-SP heuristic",
        "frontier": "frontier-heavy",
        "retention": "retention-heavy",
        "semantic_balanced": "capability-balanced",
        "exploration": "exploration-heavy",
    }
    candidates = []
    for candidate_id in candidate_ids:
        if candidate_id == "skillsp":
            probabilities, effective_mix = dict(prior), 1.0
        else:
            probabilities, effective_mix = _bounded(
                prior, targets[candidate_id], prior_mix=prior_mix, max_kl=max_kl
            )
        candidates.append(
            {
                "id": candidate_id,
                "label": labels[candidate_id],
                "probabilities": probabilities,
                "kl_to_heuristic": kl_divergence(probabilities, prior),
                "tv_to_heuristic": total_variation(probabilities, prior),
                "effective_heuristic_mix": effective_mix,
            }
        )
    return prior, candidates


def _unique(records: Iterable[Mapping[str, object]]) -> List[Dict[str, object]]:
    output, seen = [], set()
    for source in records:
        record = dict(source)
        key = record_key(record)
        if key and key not in seen:
            seen.add(key)
            output.append(record)
    return output


def _weighted_skill_sample(
    records: Sequence[Dict[str, object]],
    probabilities: Mapping[str, float],
    target: int,
    *,
    seed: int,
) -> List[Dict[str, object]]:
    counts = Counter(str(record.get("skill_id") or "") for record in records)
    eligible = [record for record in records if str(record.get("skill_id") or "") in probabilities]
    if len(eligible) < target:
        raise RuntimeError(f"Only {len(eligible)}/{target} unique skill records are available")
    rng, ranked = random.Random(seed), []
    for record in eligible:
        skill_id = str(record["skill_id"])
        weight = float(probabilities[skill_id]) / counts[skill_id]
        if weight > 0.0:
            ranked.append((math.log(max(rng.random(), 1e-300)) / weight, record_key(record), record))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    if len(ranked) < target:
        raise RuntimeError(f"Positive curriculum support has only {len(ranked)}/{target} records")
    return [dict(item[2]) for item in ranked[:target]]


def _random_sample(records: Sequence[Dict[str, object]], target: int, seed: int) -> List[Dict[str, object]]:
    if len(records) < target:
        raise RuntimeError(f"Only {len(records)}/{target} unique explore records are available")
    records = list(records)
    random.Random(seed).shuffle(records)
    return [dict(record) for record in records[:target]]


def _interleave(lhs: Sequence[Dict[str, object]], rhs: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    output = []
    for index in range(max(len(lhs), len(rhs))):
        if index < len(lhs):
            output.append(dict(lhs[index]))
        if index < len(rhs):
            output.append(dict(rhs[index]))
    return output


def _distribution(records: Sequence[Mapping[str, object]], ids: Sequence[str]) -> Dict[str, float]:
    counts = Counter(str(record.get("skill_id") or "") for record in records)
    return _normalize(ids, {key: counts[key] for key in ids})


def _dataset(storage_path: str, name: str, records: Sequence[Dict[str, object]]) -> str:
    from datasets import Dataset, DatasetDict

    path = os.path.join(storage_path, "datasets", name)
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    DatasetDict({"train": Dataset.from_list(list(records))}).save_to_disk(path)
    return path


def _probe(source: Mapping[str, object], capability: str) -> Dict[str, object]:
    answer = source.get("reference_answer")
    if answer in (None, "", "None", {}):
        answer = source.get("answer")
    output = {
        "system": source.get("system", ""),
        "user": source.get("user") or source.get("question") or source.get("problem") or "",
        "answer": answer,
        "score": 0,
    }
    output.update(
        {
            key: value
            for key, value in source.items()
            if key.startswith("skill_") or key.startswith("source_skill_")
        }
    )
    output["skill_stackelberg_probe_key"] = record_key(source)
    output["skill_stackelberg_capability"] = capability
    return output


def _new_probes(
    records: Sequence[Dict[str, object]],
    skills: Sequence[Dict[str, object]],
    target: int,
    seed: int,
) -> List[Dict[str, object]]:
    labels = {str(skill["id"]): capability_for_skill(skill) for skill in skills}
    groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for record in records:
        capability = labels.get(str(record.get("skill_id") or ""), "function_selection")
        groups[capability].append(record)
    active = [capability for capability in CAPABILITIES if groups.get(capability)]
    rng = random.Random(seed)
    for capability in active:
        rng.shuffle(groups[capability])
    selected, cursor = [], {capability: 0 for capability in active}
    while len(selected) < target:
        progressed = False
        for capability in active:
            index = cursor[capability]
            if index < len(groups[capability]):
                selected.append(_probe(groups[capability][index], capability))
                cursor[capability] += 1
                progressed = True
                if len(selected) == target:
                    break
        if not progressed:
            break
    return selected


def _probe_shards(
    probes: Sequence[Dict[str, object]], storage_path: str, save_name: str, num_shards: int
) -> None:
    shards = [[] for _ in range(num_shards)]
    for index, probe in enumerate(probes):
        shards[index % num_shards].append(probe)
    for index, shard in enumerate(shards):
        _write(os.path.join(storage_path, "generated_question", f"{save_name}_{index}.json"), shard)


def prepare_plan(
    *,
    skill_pool_path: str,
    explore_pool_path: str,
    library_path: str,
    storage_path: str,
    plan_path: str,
    probe_bank_path: str,
    probe_save_name: str,
    pilot_prefix: str,
    iteration: int,
    candidate_ids: Sequence[str],
    pilot_size: int,
    skill_ratio: float,
    full_skill_target: int,
    probe_count: int,
    min_probes: int,
    num_shards: int,
    prior_mix: float,
    max_kl: float,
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
    skill_records = _unique(_read_list(skill_pool_path))
    explore_records = _unique(_read_list(explore_pool_path))
    prior, candidates = build_candidate_curricula(
        skills,
        iteration=iteration,
        library_path=library_path,
        candidate_ids=candidate_ids,
        prior_mix=prior_mix,
        max_kl=max_kl,
    )
    if os.path.exists(probe_bank_path):
        probes = _unique(_read_list(probe_bank_path))
    else:
        probes = _new_probes(skill_records, skills, probe_count, seed)
        _write(probe_bank_path, probes)
    if len(probes) < min_probes:
        raise RuntimeError(f"Only {len(probes)}/{min_probes} capability probes are available")
    _probe_shards(probes, storage_path, probe_save_name, num_shards)
    probe_keys = {record_key(record) for record in probes}
    eligible = [record for record in skill_records if record_key(record) not in probe_keys]
    if len(eligible) < full_skill_target:
        raise RuntimeError(f"Probe holdout leaves only {len(eligible)}/{full_skill_target} skill records")

    skill_target = max(1, min(pilot_size - 1, int(round(pilot_size * skill_ratio))))
    explore_target = pilot_size - skill_target
    ids = [str(skill["id"]) for skill in skills]
    prepared = []
    shared_explore = _random_sample(explore_records, explore_target, seed * 1013)
    for candidate in candidates:
        skill_part = _weighted_skill_sample(
            eligible, candidate["probabilities"], skill_target, seed=seed * 1009
        )
        explore_part = [dict(record) for record in shared_explore]
        records = _interleave(skill_part, explore_part)
        name = f"{pilot_prefix}_pilot_{candidate['id']}"
        json_path = os.path.join(storage_path, "generated_question", f"{name}_verified.json")
        _write(json_path, records)
        item = dict(candidate)
        realized = _distribution(skill_part, ids)
        item.update(
            {
                "dataset_name": name,
                "dataset_json": json_path,
                "dataset_path": (
                    _dataset(storage_path, name, records)
                    if materialize_datasets
                    else os.path.join(storage_path, "datasets", name)
                ),
                "pilot_size": len(records),
                "pilot_skill_count": len(skill_part),
                "pilot_explore_count": len(explore_part),
                "realized_skill_distribution": realized,
                "realized_kl_to_heuristic": kl_divergence(realized, prior),
            }
        )
        prepared.append(item)
    plan = {
        "version": PLAN_VERSION,
        "created_at": _now(),
        "iteration": iteration,
        "source_skill_pool": os.path.abspath(skill_pool_path),
        "source_explore_pool": os.path.abspath(explore_pool_path),
        "probe_bank_path": os.path.abspath(probe_bank_path),
        "probe_save_name": probe_save_name,
        "probe_num_shards": num_shards,
        "probe_count": len(probes),
        "probe_keys": sorted(probe_keys),
        "probe_capability_counts": dict(
            Counter(str(item.get("skill_stackelberg_capability")) for item in probes)
        ),
        "full_skill_target": full_skill_target,
        "pilot_size": pilot_size,
        "pilot_skill_ratio": skill_ratio,
        "candidate_prior_mix": prior_mix,
        "candidate_max_kl": max_kl,
        "pilot_runtime": {
            "train_steps": pilot_train_steps,
            "pool_size": pilot_size,
            "rollout_batch_size": pilot_rollout_batch_size,
            "train_group_target": pilot_train_group_target,
            "rollout_n": pilot_rollout_n,
            "actor_global_batch_size": pilot_actor_global_batch_size,
            "optimizer_updates_per_step": pilot_train_group_target // pilot_actor_global_batch_size,
        },
        "full_runtime": {
            "train_steps": full_train_steps,
            "rollout_batch_size": full_rollout_batch_size,
            "rollout_n": full_rollout_n,
            "actor_global_batch_size": full_actor_global_batch_size,
        },
        "heuristic_prior": prior,
        "skill_ids": ids,
        "candidates": prepared,
        "evaluations": {},
        "selected_candidate": None,
        "seed": seed,
    }
    _write(plan_path, plan)
    return plan


def list_candidates(plan_path: str) -> List[Tuple[str, str]]:
    plan = _read(plan_path)
    return [
        (str(item["id"]), str(item["dataset_name"]))
        for item in plan["candidates"]
        if isinstance(item, dict)
    ]


def record_evaluation(
    *,
    plan_path: str,
    candidate_id: str,
    storage_path: str,
    save_name: str,
    num_shards: int,
    num_samples: int,
    model_path: str,
    remove_result_files: bool,
) -> Dict[str, object]:
    plan = _read(plan_path)
    probes = _read_list(str(plan["probe_bank_path"]))
    by_key = {record_key(probe): probe for probe in probes}
    results, paths = [], []
    for shard in range(num_shards):
        path = os.path.join(storage_path, "generated_question", f"{save_name}_{shard}_results.json")
        paths.append(path)
        results.extend(_read_list(path))
    matched = {}
    for result in results:
        key = record_key(result)
        if key not in by_key:
            continue
        if key in matched:
            raise RuntimeError(f"Duplicate probe result: {key}")
        p_hat = _number(result.get("p_hat", result.get("score")), -1.0)
        count = int(result.get("total_samples", 0) or 0)
        if not 0.0 <= p_hat <= 1.0 or count != num_samples:
            raise RuntimeError(f"Invalid probe result {key}: p_hat={p_hat}, n={count}")
        matched[key] = p_hat
    missing = sorted(set(by_key) - set(matched))
    if missing:
        raise RuntimeError(f"{candidate_id} is missing {len(missing)} probes: {missing[:5]}")
    grouped: Dict[str, List[float]] = defaultdict(list)
    for key, value in matched.items():
        grouped[str(by_key[key]["skill_stackelberg_capability"])].append(value)
    evaluation = {
        "candidate_id": candidate_id,
        "model_path": os.path.abspath(model_path),
        "recorded_at": _now(),
        "num_samples": num_samples,
        "probe_count": len(matched),
        "overall": sum(matched.values()) / len(matched),
        "capabilities": {key: sum(values) / len(values) for key, values in sorted(grouped.items())},
        "capability_counts": {key: len(values) for key, values in sorted(grouped.items())},
        "per_probe": matched,
    }
    plan["evaluations"][candidate_id] = evaluation
    _write(plan_path, plan)
    if remove_result_files:
        for path in paths:
            if os.path.exists(path):
                os.unlink(path)
    return evaluation


def _capability_best(state_path: str) -> Dict[str, float]:
    try:
        state = load_router_state(state_path, use_cache=False)
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    objective = state.get("objective", {}) if isinstance(state, dict) else {}
    values = objective.get("capability_best", {}) if isinstance(objective, dict) else {}
    return {str(key): _number(value) for key, value in values.items()} if isinstance(values, dict) else {}


def select_curriculum(
    *,
    plan_path: str,
    skill_output_path: str,
    state_path: str,
    report_path: str,
    retention_lambda: float,
    kl_beta: float,
    min_improvement: float,
    seed: int,
    avoid_pool_path: str = "",
    bootstrap_samples: int = 2000,
    confidence_level: float = 0.95,
) -> Dict[str, object]:
    if min(retention_lambda, kl_beta, min_improvement) < 0.0:
        raise ValueError("utility penalties must be non-negative")
    if bootstrap_samples <= 0 or not 0.5 < confidence_level < 1.0:
        raise ValueError("bootstrap_samples must be positive and confidence_level must be in (0.5, 1)")
    plan = _read(plan_path)
    candidates = plan["candidates"]
    evaluations = plan["evaluations"]
    if "current" not in evaluations:
        raise RuntimeError("Current-solver capability evaluation is missing")
    missing = [item["id"] for item in candidates if item["id"] not in evaluations]
    if missing:
        raise RuntimeError(f"Missing pilot evaluations: {missing}")
    current = {key: _number(value) for key, value in evaluations["current"]["capabilities"].items()}
    old_best = _capability_best(state_path)
    best = {key: max(old_best.get(key, 0.0), value) for key, value in current.items()}
    weights = {key: 1.0 / len(current) for key in current}
    scored = []
    for candidate in candidates:
        candidate_id = str(candidate["id"])
        future = {key: _number(value) for key, value in evaluations[candidate_id]["capabilities"].items()}
        if set(future) != set(current):
            raise RuntimeError(f"Capability mismatch for pilot {candidate_id}")
        capability = sum(weights[key] * future[key] for key in current)
        forgetting = sum(weights[key] * max(0.0, best[key] - future[key]) for key in current)
        kl = _number(candidate["kl_to_heuristic"])
        utility = capability - retention_lambda * forgetting - kl_beta * kl
        scored.append(
            {
                "id": candidate_id,
                "label": candidate["label"],
                "capability_utility": capability,
                "forgetting": forgetting,
                "kl_to_heuristic": kl,
                "leader_utility": utility,
                "future_capabilities": future,
                "delta_from_current": {key: future[key] - current[key] for key in current},
            }
        )
    scored.sort(key=lambda item: (-item["leader_utility"], item["id"]))
    skillsp = next(item for item in scored if item["id"] == "skillsp")
    for index, item in enumerate(scored):
        if item["id"] == "skillsp":
            interval = (0.0, 0.0, 0.0)
        else:
            interval = _paired_delta_interval(
                plan=plan,
                candidate_id=str(item["id"]),
                best=best,
                retention_lambda=retention_lambda,
                kl_beta=kl_beta,
                candidate_kl=float(item["kl_to_heuristic"]),
                baseline_kl=float(skillsp["kl_to_heuristic"]),
                bootstrap_samples=bootstrap_samples,
                confidence_level=confidence_level,
                seed=seed + index * 1009,
            )
        item["paired_delta_lower"] = interval[0]
        item["paired_delta_median"] = interval[1]
        item["paired_delta_upper"] = interval[2]
    winner = scored[0]
    fallback = False
    if winner["id"] != "skillsp" and winner["paired_delta_lower"] <= min_improvement:
        winner, fallback = skillsp, True
    selected = next(item for item in candidates if item["id"] == winner["id"])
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
    full = _weighted_skill_sample(
        eligible, selected["probabilities"], int(plan["full_skill_target"]), seed=seed
    )
    _write(skill_output_path, full)
    ids = [str(key) for key in plan["skill_ids"]]
    prior = {str(key): float(value) for key, value in plan["heuristic_prior"].items()}
    probabilities = {str(key): float(value) for key, value in selected["probabilities"].items()}
    realized = _distribution(full, ids)
    objective = {
        "metric": "heldout_capability_p_hat",
        "formula": "capability - retention_lambda * forgetting - kl_beta * KL(P||H)",
        "retention_lambda": retention_lambda,
        "kl_beta": kl_beta,
        "min_improvement_over_skillsp": min_improvement,
        "selection_rule": "paired_bootstrap_lower_bound_gt_margin",
        "bootstrap_samples": bootstrap_samples,
        "confidence_level": confidence_level,
        "winner_paired_delta_lower": winner["paired_delta_lower"],
        "fallback_to_skillsp": fallback,
        "selected_candidate": winner["id"],
        "selected_leader_utility": winner["leader_utility"],
        "current_capabilities": current,
        "capability_best": best,
        "candidate_scores": {item["id"]: item for item in scored},
        "full_realized_distribution": realized,
        "full_realized_kl_to_selected": kl_divergence(realized, probabilities),
        "full_realized_kl_to_heuristic": kl_divergence(realized, prior),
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
            "source": "stackelberg_black_box",
            "heuristic_prior": prior,
            "probabilities_before": prior,
            "probabilities_after": probabilities,
            "objective": objective,
        }
    )
    state = {
        "version": 1,
        "status": "pending_formal_training",
        "mode": "stackelberg_black_box",
        "iteration": int(plan["iteration"]),
        "probabilities": probabilities,
        "skills": {
            key: {
                "probability_before": prior[key],
                "probability": probabilities[key],
                "last_updated_iteration": int(plan["iteration"]),
                "utility_source": "stackelberg_black_box",
                "selected_candidate": winner["id"],
            }
            for key in ids
        },
        "objective": objective,
        "history": history,
    }
    report = {
        "version": PLAN_VERSION,
        "selected_at": _now(),
        "iteration": int(plan["iteration"]),
        "mode": "stackelberg_black_box",
        "selected_candidate": winner["id"],
        "fallback_to_skillsp": fallback,
        "heuristic_prior": prior,
        "selected_probabilities": probabilities,
        "candidate_scores": scored,
        "objective": objective,
        "pilot_config": {
            "pilot_size": plan["pilot_size"],
            "skill_ratio": plan["pilot_skill_ratio"],
            "probe_count": plan["probe_count"],
            "candidate_prior_mix": plan["candidate_prior_mix"],
            "candidate_max_kl": plan["candidate_max_kl"],
            "runtime": plan["pilot_runtime"],
        },
        "full_training_config": plan["full_runtime"],
        "router_state_status": "pending_formal_training",
        "state_path": os.path.abspath(state_path),
        "skill_output_path": os.path.abspath(skill_output_path),
    }
    _write(report_path, report)
    plan.update(
        {
            "selected_candidate": winner["id"],
            "selection_report_path": os.path.abspath(report_path),
            "selection_status": "pending_formal_training",
            "pending_router_state": state,
            "selected_at": report["selected_at"],
        }
    )
    _write(plan_path, plan)
    return report


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def commit_selection(
    *,
    plan_path: str,
    state_path: str,
    solver_pool_path: str,
    model_path: str,
) -> Dict[str, object]:
    plan = _read(plan_path)
    if plan.get("selection_status") == "committed":
        return load_router_state(state_path, use_cache=False)
    pending = plan.get("pending_router_state")
    if not isinstance(pending, dict) or not plan.get("selected_candidate"):
        raise RuntimeError("Stackelberg plan has no pending selection to commit")

    resolved_model = Path(model_path).expanduser().resolve()
    if not (resolved_model / "config.json").is_file() or not any(
        resolved_model.glob("*.safetensors")
    ):
        raise RuntimeError(f"Formal merged model is incomplete: {resolved_model}")
    if not os.path.isfile(solver_pool_path):
        raise RuntimeError(f"Formal solver pool is missing: {solver_pool_path}")

    committed_at = _now()
    state = dict(pending)
    state.update(
        {
            "status": "committed",
            "committed_at": committed_at,
            "formal_model_path": str(resolved_model),
            "formal_dataset_path": os.path.abspath(solver_pool_path),
            "formal_dataset_sha256": _sha256_file(solver_pool_path),
        }
    )
    save_router_state(state, state_path)

    report_path = str(plan["selection_report_path"])
    report = _read(report_path)
    report.update(
        {
            "router_state_status": "committed",
            "committed_at": committed_at,
            "formal_model_path": str(resolved_model),
            "formal_dataset_sha256": state["formal_dataset_sha256"],
        }
    )
    _write(report_path, report)
    plan.update(
        {
            "selection_status": "committed",
            "committed_at": committed_at,
            "formal_model_path": str(resolved_model),
            "formal_dataset_sha256": state["formal_dataset_sha256"],
        }
    )
    plan.pop("pending_router_state", None)
    _write(plan_path, plan)
    return state





def cleanup_pilot(storage_path: str, experiment_name: str) -> bool:
    if "_pilot_" not in experiment_name or os.path.basename(experiment_name) != experiment_name:
        raise ValueError(f"Refusing to remove non-pilot experiment: {experiment_name}")
    root = Path(storage_path).expanduser().resolve() / "models"
    target = root / experiment_name
    if target.parent != root:
        raise ValueError(f"Pilot path escapes model root: {target}")
    if target.is_symlink():
        target.unlink()
        return True
    if target.exists():
        shutil.rmtree(target)
        return True
    return False


def _candidate_ids(value: str) -> List[str]:
    return list(dict.fromkeys(item.strip() for item in value.split(",") if item.strip()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Black-box Stackelberg curriculum utilities")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--skill-pool", required=True)
    prepare.add_argument("--explore-pool", required=True)
    prepare.add_argument("--library-path", required=True)
    prepare.add_argument("--storage-path", required=True)
    prepare.add_argument("--plan-path", required=True)
    prepare.add_argument("--probe-bank-path", required=True)
    prepare.add_argument("--probe-save-name", required=True)
    prepare.add_argument("--pilot-prefix", required=True)
    prepare.add_argument("--iteration", type=int, required=True)
    prepare.add_argument("--candidates", default=",".join(DEFAULT_CANDIDATES))
    prepare.add_argument("--pilot-size", type=int, default=384)
    prepare.add_argument("--skill-ratio", type=float, default=0.5)
    prepare.add_argument("--full-skill-target", type=int, required=True)
    prepare.add_argument("--probe-count", type=int, default=96)
    prepare.add_argument("--min-probes", type=int, default=32)
    prepare.add_argument("--num-shards", type=int, default=2)
    prepare.add_argument("--prior-mix", type=float, default=0.5)
    prepare.add_argument("--max-kl", type=float, default=0.12)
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
    listing = commands.add_parser("list-candidates")
    listing.add_argument("--plan-path", required=True)
    record = commands.add_parser("record")
    record.add_argument("--plan-path", required=True)
    record.add_argument("--candidate-id", required=True)
    record.add_argument("--storage-path", required=True)
    record.add_argument("--save-name", required=True)
    record.add_argument("--num-shards", type=int, required=True)
    record.add_argument("--num-samples", type=int, required=True)
    record.add_argument("--model-path", required=True)
    record.add_argument("--remove-result-files", action="store_true")
    select = commands.add_parser("select")
    select.add_argument("--plan-path", required=True)
    select.add_argument("--skill-output", required=True)
    select.add_argument("--state-path", required=True)
    select.add_argument("--report-path", required=True)
    select.add_argument("--avoid-pool", default="")
    select.add_argument("--retention-lambda", type=float, default=0.5)
    select.add_argument("--kl-beta", type=float, default=0.1)
    select.add_argument("--min-improvement", type=float, default=0.005)
    select.add_argument("--bootstrap-samples", type=int, default=2000)
    select.add_argument("--confidence-level", type=float, default=0.95)
    select.add_argument("--seed", type=int, default=104729)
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
        plan = prepare_plan(
            skill_pool_path=args.skill_pool,
            explore_pool_path=args.explore_pool,
            library_path=args.library_path,
            storage_path=args.storage_path,
            plan_path=args.plan_path,
            probe_bank_path=args.probe_bank_path,
            probe_save_name=args.probe_save_name,
            pilot_prefix=args.pilot_prefix,
            iteration=args.iteration,
            candidate_ids=_candidate_ids(args.candidates),
            pilot_size=args.pilot_size,
            skill_ratio=args.skill_ratio,
            full_skill_target=args.full_skill_target,
            probe_count=args.probe_count,
            min_probes=args.min_probes,
            num_shards=args.num_shards,
            prior_mix=args.prior_mix,
            max_kl=args.max_kl,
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
        print(f"STACKELBERG_CANDIDATE_COUNT={len(plan['candidates'])}")
        print(f"STACKELBERG_PROBE_COUNT={plan['probe_count']}")
    elif args.command == "list-candidates":
        for candidate_id, dataset_name in list_candidates(args.plan_path):
            print(f"{candidate_id}\t{dataset_name}")
    elif args.command == "record":
        result = record_evaluation(
            plan_path=args.plan_path,
            candidate_id=args.candidate_id,
            storage_path=args.storage_path,
            save_name=args.save_name,
            num_shards=args.num_shards,
            num_samples=args.num_samples,
            model_path=args.model_path,
            remove_result_files=args.remove_result_files,
        )
        print(f"STACKELBERG_EVAL_ID={args.candidate_id}")
        print(f"STACKELBERG_EVAL_OVERALL={result['overall']:.6f}")
    elif args.command == "select":
        report = select_curriculum(
            plan_path=args.plan_path,
            skill_output_path=args.skill_output,
            state_path=args.state_path,
            report_path=args.report_path,
            retention_lambda=args.retention_lambda,
            kl_beta=args.kl_beta,
            min_improvement=args.min_improvement,
            avoid_pool_path=args.avoid_pool,
            bootstrap_samples=args.bootstrap_samples,
            confidence_level=args.confidence_level,
            seed=args.seed,
        )
        print(f"STACKELBERG_SELECTED_CANDIDATE={report['selected_candidate']}")
        print(f"STACKELBERG_FALLBACK_TO_SKILLSP={int(report['fallback_to_skillsp'])}")
    elif args.command == "commit":
        state = commit_selection(
            plan_path=args.plan_path,
            state_path=args.state_path,
            solver_pool_path=args.solver_pool,
            model_path=args.model_path,
        )
        print(f"STACKELBERG_COMMITTED_CANDIDATE={state['objective']['selected_candidate']}")
    elif args.command == "cleanup-pilot":
        print(f"STACKELBERG_PILOT_REMOVED={int(cleanup_pilot(args.storage_path, args.experiment_name))}")

def _paired_delta_interval(
    *,
    plan: Mapping[str, object],
    candidate_id: str,
    best: Mapping[str, float],
    retention_lambda: float,
    kl_beta: float,
    candidate_kl: float,
    baseline_kl: float,
    bootstrap_samples: int,
    confidence_level: float,
    seed: int,
) -> Tuple[float, float, float]:
    evaluations = plan["evaluations"]
    candidate_values = evaluations[candidate_id]["per_probe"]
    baseline_values = evaluations["skillsp"]["per_probe"]
    probes = _read_list(str(plan["probe_bank_path"]))
    keys_by_capability: Dict[str, List[str]] = defaultdict(list)
    for probe in probes:
        key = record_key(probe)
        capability = str(probe["skill_stackelberg_capability"])
        if key not in candidate_values or key not in baseline_values:
            raise RuntimeError(f"Missing paired probe value for {candidate_id}: {key}")
        keys_by_capability[capability].append(key)
    if set(keys_by_capability) != set(best):
        raise RuntimeError(f"Capability mismatch in paired bootstrap for {candidate_id}")

    rng = random.Random(seed)
    deltas = []
    for _ in range(bootstrap_samples):
        candidate_capabilities = {}
        baseline_capabilities = {}
        for capability, keys in sorted(keys_by_capability.items()):
            sampled = [keys[rng.randrange(len(keys))] for _ in keys]
            candidate_capabilities[capability] = sum(
                _number(candidate_values[key]) for key in sampled
            ) / len(sampled)
            baseline_capabilities[capability] = sum(
                _number(baseline_values[key]) for key in sampled
            ) / len(sampled)

        capability_count = len(candidate_capabilities)
        candidate_utility = sum(candidate_capabilities.values()) / capability_count
        candidate_utility -= retention_lambda * sum(
            max(0.0, best[key] - candidate_capabilities[key])
            for key in candidate_capabilities
        ) / capability_count
        candidate_utility -= kl_beta * candidate_kl
        baseline_utility = sum(baseline_capabilities.values()) / capability_count
        baseline_utility -= retention_lambda * sum(
            max(0.0, best[key] - baseline_capabilities[key])
            for key in baseline_capabilities
        ) / capability_count
        baseline_utility -= kl_beta * baseline_kl
        deltas.append(candidate_utility - baseline_utility)

    deltas.sort()
    lower_index = max(0, min(len(deltas) - 1, int((1.0 - confidence_level) * len(deltas))))
    median_index = len(deltas) // 2
    upper_index = max(0, min(len(deltas) - 1, int(confidence_level * len(deltas)) - 1))
    return deltas[lower_index], deltas[median_index], deltas[upper_index]



if __name__ == "__main__":
    main()
