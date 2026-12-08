"""Persistent KL-mirror router for skill-conditioned curricula.

The original Skill-SP heuristic remains the default.  This module is loaded
only when ``SKILL_SP_ROUTER_MODE`` enables an experimental router.
"""

from __future__ import annotations

import copy
import fcntl
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence


ROUTER_STATE_VERSION = 1
ROUTER_MODES = {
    "heuristic",
    "myopic",
    "lookahead",
    "lookahead_cagrad",
    "stackelberg",
    "stackelberg_marginal",
}
_STATE_CACHE: Dict[str, tuple[int, int, Dict[str, object]]] = {}


def resolve_router_mode(mode: Optional[str] = None) -> str:
    resolved = str(mode or os.getenv("SKILL_SP_ROUTER_MODE", "heuristic")).strip().lower()
    if resolved not in ROUTER_MODES:
        raise ValueError(f"Unsupported SKILL_SP_ROUTER_MODE={resolved!r}; expected one of {sorted(ROUTER_MODES)}")
    return resolved


def default_router_state_path(library_path: Optional[str] = None) -> str:
    configured = os.getenv("SKILL_SP_ROUTER_STATE_PATH", "").strip()
    if configured:
        return os.path.abspath(os.path.expanduser(configured))

    resolved_library = library_path or os.getenv("SKILL_SP_LIBRARY_PATH", "")
    if resolved_library:
        return str(Path(resolved_library).expanduser().resolve().with_name("router_state.json"))

    storage_path = os.getenv("STORAGE_PATH", "").strip()
    if storage_path:
        return str(Path(storage_path).expanduser().resolve() / "skill_library" / "router_state.json")
    return str(Path(__file__).with_name("router_state.json"))


def _finite_nonnegative(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number) or number < 0.0:
        return default
    return number


def normalize_probabilities(
    skill_ids: Sequence[str],
    values: Mapping[str, object],
    fallback: Optional[Mapping[str, object]] = None,
) -> Dict[str, float]:
    ids = [str(skill_id) for skill_id in skill_ids]
    if not ids:
        return {}

    raw = {skill_id: _finite_nonnegative(values.get(skill_id), 0.0) for skill_id in ids}
    total = sum(raw.values())
    if total <= 0.0 and fallback is not None:
        raw = {skill_id: _finite_nonnegative(fallback.get(skill_id), 0.0) for skill_id in ids}
        total = sum(raw.values())
    if total <= 0.0:
        return {skill_id: 1.0 / len(ids) for skill_id in ids}
    return {skill_id: raw[skill_id] / total for skill_id in ids}


def reconcile_probabilities(
    skill_ids: Sequence[str],
    previous: Mapping[str, object],
    prior: Mapping[str, object],
) -> Dict[str, float]:
    """Reconcile router mass after skills are induced or retired.

    Existing skills retain their previous mass.  A newly induced skill starts
    with its heuristic-prior mass, after which the active set is renormalized.
    """

    ids = [str(skill_id) for skill_id in skill_ids]
    normalized_prior = normalize_probabilities(ids, prior)
    combined = {
        skill_id: (
            _finite_nonnegative(previous.get(skill_id), normalized_prior[skill_id])
            if skill_id in previous
            else normalized_prior[skill_id]
        )
        for skill_id in ids
    }
    return normalize_probabilities(ids, combined, normalized_prior)


def geometric_reference_distribution(
    skill_ids: Sequence[str],
    memory: Mapping[str, object],
    heuristic_prior: Mapping[str, object],
    heuristic_mix: float,
) -> Dict[str, float]:
    """Return Q proportional to memory**(1-lambda) * prior**lambda.

    heuristic_mix=0 is pure lookahead memory and heuristic_mix=1 returns
    the Skill-SP heuristic prior. Inputs are normalized and clipped away
    from zero before mixing so the operation is stable in log space.
    """

    if not math.isfinite(heuristic_mix) or not 0.0 <= heuristic_mix <= 1.0:
        raise ValueError("heuristic_mix must be finite and in [0, 1]")
    ids = [str(skill_id) for skill_id in skill_ids]
    if not ids:
        return {}
    normalized_memory = normalize_probabilities(ids, memory)
    normalized_prior = normalize_probabilities(ids, heuristic_prior)
    if heuristic_mix == 0.0:
        return normalized_memory
    if heuristic_mix == 1.0:
        return normalized_prior

    epsilon = 1e-300
    log_values = {
        skill_id: (
            (1.0 - heuristic_mix) * math.log(max(normalized_memory[skill_id], epsilon))
            + heuristic_mix * math.log(max(normalized_prior[skill_id], epsilon))
        )
        for skill_id in ids
    }
    maximum = max(log_values.values())
    return normalize_probabilities(
        ids,
        {skill_id: math.exp(log_values[skill_id] - maximum) for skill_id in ids},
    )


def aggressive_softmax_update(
    skill_ids: Sequence[str],
    utilities: Mapping[str, object],
    *,
    beta: float,
    utility_clip: float = 1.0,
    min_probability: float = 0.0,
) -> Dict[str, float]:
    """Return q_i proportional to exp(beta * Delta_i), independent of router memory."""

    ids = [str(skill_id) for skill_id in skill_ids]
    if not ids:
        return {}
    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError("beta must be finite and non-negative")
    if not math.isfinite(utility_clip) or utility_clip <= 0.0:
        raise ValueError("utility_clip must be finite and positive")
    if not math.isfinite(min_probability) or min_probability < 0.0:
        raise ValueError("min_probability must be finite and non-negative")
    logits = {}
    for skill_id in ids:
        try:
            utility = float(utilities.get(skill_id, 0.0))
        except (TypeError, ValueError):
            utility = 0.0
        if not math.isfinite(utility):
            utility = 0.0
        utility = max(-utility_clip, min(utility_clip, utility))
        logits[skill_id] = beta * utility
    offset = max(logits.values())
    probabilities = normalize_probabilities(
        ids, {skill_id: math.exp(logits[skill_id] - offset) for skill_id in ids}
    )
    floor = min(min_probability, 0.5 / len(ids))
    if floor > 0.0:
        free_mass = 1.0 - floor * len(ids)
        probabilities = {
            skill_id: floor + free_mass * probabilities[skill_id] for skill_id in ids
        }
        probabilities = normalize_probabilities(ids, probabilities)
    return probabilities


def mirror_descent_update(
    previous: Mapping[str, object],
    utilities: Mapping[str, object],
    *,
    eta: float,
    utility_clip: float = 1.0,
    min_probability: float = 0.0,
) -> Dict[str, float]:
    """Apply ``P_new ∝ P_old * exp(eta * utility)`` stably in log space."""

    ids = [str(skill_id) for skill_id in previous]
    if not ids:
        return {}
    if not math.isfinite(eta) or eta < 0.0:
        raise ValueError("eta must be finite and non-negative")
    if not math.isfinite(utility_clip) or utility_clip <= 0.0:
        raise ValueError("utility_clip must be finite and positive")
    if not math.isfinite(min_probability) or min_probability < 0.0:
        raise ValueError("min_probability must be finite and non-negative")

    base = normalize_probabilities(ids, previous)
    log_weights = {}
    for skill_id in ids:
        try:
            utility = float(utilities.get(skill_id, 0.0))
        except (TypeError, ValueError):
            utility = 0.0
        if not math.isfinite(utility):
            utility = 0.0
        utility = max(-utility_clip, min(utility_clip, utility))
        log_weights[skill_id] = math.log(max(base[skill_id], 1e-300)) + eta * utility

    offset = max(log_weights.values())
    exponentiated = {skill_id: math.exp(value - offset) for skill_id, value in log_weights.items()}
    updated = normalize_probabilities(ids, exponentiated)

    # Reserve at most half of the total mass for the probability floor.  This
    # keeps large, dynamically induced skill libraries numerically feasible.
    floor = min(min_probability, 0.5 / len(ids))
    if floor > 0.0:
        free_mass = 1.0 - floor * len(ids)
        updated = {skill_id: floor + free_mass * updated[skill_id] for skill_id in ids}
        updated = normalize_probabilities(ids, updated)
    return updated


def load_router_state(path: Optional[str] = None, *, use_cache: bool = True) -> Dict[str, object]:
    state_path = default_router_state_path() if path is None else os.path.abspath(os.path.expanduser(path))
    try:
        stat = os.stat(state_path)
    except FileNotFoundError:
        return {}

    cached = _STATE_CACHE.get(state_path)
    signature = (stat.st_mtime_ns, stat.st_size)
    if use_cache and cached is not None and cached[:2] == signature:
        return copy.deepcopy(cached[2])

    with open(state_path, "r", encoding="utf-8") as f:
        state = json.load(f)
    if not isinstance(state, dict):
        raise ValueError(f"Router state must be a JSON object: {state_path}")
    if int(state.get("version", ROUTER_STATE_VERSION)) != ROUTER_STATE_VERSION:
        raise ValueError(f"Unsupported router state version in {state_path}: {state.get('version')}")
    _STATE_CACHE[state_path] = (signature[0], signature[1], copy.deepcopy(state))
    return state


@contextmanager
def _state_write_lock(path: str):
    lock_path = f"{path}.lock"
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def save_router_state(state: Mapping[str, object], path: Optional[str] = None) -> str:
    state_path = default_router_state_path() if path is None else os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    payload = dict(state)
    payload["version"] = ROUTER_STATE_VERSION
    text = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    json.loads(text)

    with _state_write_lock(state_path):
        temporary_path = f"{state_path}.{os.getpid()}.tmp"
        try:
            with open(temporary_path, "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            os.replace(temporary_path, state_path)
        finally:
            try:
                if os.path.exists(temporary_path):
                    os.unlink(temporary_path)
            except OSError:
                pass

    stat = os.stat(state_path)
    _STATE_CACHE[state_path] = (stat.st_mtime_ns, stat.st_size, copy.deepcopy(payload))
    return state_path


def router_sampling_weights(
    skill_ids: Sequence[str],
    heuristic_weights: Sequence[float],
    *,
    mode: Optional[str] = None,
    state_path: Optional[str] = None,
    library_path: Optional[str] = None,
) -> list[float]:
    resolved_mode = resolve_router_mode(mode)
    if resolved_mode == "heuristic":
        return [float(weight) for weight in heuristic_weights]

    ids = [str(skill_id) for skill_id in skill_ids]
    if len(ids) != len(heuristic_weights):
        raise ValueError("skill_ids and heuristic_weights must have the same length")
    prior = normalize_probabilities(ids, dict(zip(ids, heuristic_weights)))
    resolved_state_path = state_path or default_router_state_path(library_path)
    try:
        state = load_router_state(resolved_state_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Warning: failed to load router state {resolved_state_path}; using heuristic prior: {exc}")
        return [prior[skill_id] for skill_id in ids]

    previous = state.get("probabilities", {}) if isinstance(state, dict) else {}
    if not isinstance(previous, dict) or not previous:
        return [prior[skill_id] for skill_id in ids]
    reconciled = reconcile_probabilities(ids, previous, prior)
    return [reconciled[skill_id] for skill_id in ids]


def update_router_state(
    skill_ids: Sequence[str],
    utilities: Mapping[str, object],
    heuristic_weights: Sequence[float],
    *,
    iteration: int,
    source: str,
    eta: float,
    utility_clip: float,
    min_probability: float,
    ema_beta: float = 0.0,
    heuristic_mix: float = 0.0,
    state_path: Optional[str] = None,
    library_path: Optional[str] = None,
    details: Optional[Mapping[str, Mapping[str, object]]] = None,
    objective: Optional[Mapping[str, object]] = None,
    update_rule: str = "mirror",
) -> Dict[str, object]:
    ids = [str(skill_id) for skill_id in skill_ids]
    if len(ids) != len(heuristic_weights):
        raise ValueError("skill_ids and heuristic_weights must have the same length")
    if not 0.0 <= ema_beta < 1.0:
        raise ValueError("ema_beta must be in [0, 1)")
    if not math.isfinite(heuristic_mix) or not 0.0 <= heuristic_mix <= 1.0:
        raise ValueError("heuristic_mix must be finite and in [0, 1]")
    if update_rule not in {"mirror", "aggressive_softmax"}:
        raise ValueError("update_rule must be mirror or aggressive_softmax")
    resolved_state_path = state_path or default_router_state_path(library_path)
    try:
        old_state = load_router_state(resolved_state_path, use_cache=False)
    except FileNotFoundError:
        old_state = {}

    prior = normalize_probabilities(ids, dict(zip(ids, heuristic_weights)))
    old_probabilities = old_state.get("probabilities", {}) if isinstance(old_state, dict) else {}
    if not isinstance(old_probabilities, dict):
        old_probabilities = {}
    memory = reconcile_probabilities(ids, old_probabilities, prior)
    before = geometric_reference_distribution(ids, memory, prior, heuristic_mix)

    old_skill_states = old_state.get("skills", {}) if isinstance(old_state, dict) else {}
    if not isinstance(old_skill_states, dict):
        old_skill_states = {}
    effective_utilities: Dict[str, float] = {}
    raw_utilities: Dict[str, float] = {}
    for skill_id in ids:
        try:
            raw = float(utilities.get(skill_id, 0.0))
        except (TypeError, ValueError):
            raw = 0.0
        if not math.isfinite(raw):
            raw = 0.0
        previous_utility = 0.0
        previous_skill_state = old_skill_states.get(skill_id, {})
        if isinstance(previous_skill_state, dict):
            try:
                previous_utility = float(previous_skill_state.get("utility", 0.0))
            except (TypeError, ValueError):
                previous_utility = 0.0
        raw_utilities[skill_id] = raw
        if update_rule == "aggressive_softmax":
            effective_utilities[skill_id] = raw
        else:
            effective_utilities[skill_id] = ema_beta * previous_utility + (1.0 - ema_beta) * raw

    if update_rule == "aggressive_softmax":
        after = aggressive_softmax_update(
            ids,
            effective_utilities,
            beta=eta,
            utility_clip=utility_clip,
            min_probability=min_probability,
        )
    else:
        after = mirror_descent_update(
            before,
            effective_utilities,
            eta=eta,
            utility_clip=utility_clip,
            min_probability=min_probability,
        )

    skill_states: Dict[str, Dict[str, object]] = {}
    for skill_id in ids:
        item = {}
        previous_item = old_skill_states.get(skill_id)
        if isinstance(previous_item, dict):
            item.update(previous_item)
        if details and isinstance(details.get(skill_id), Mapping):
            item.update(dict(details[skill_id]))
        item.update(
            {
                "probability_before": before[skill_id],
                "probability": after[skill_id],
                "raw_utility": raw_utilities[skill_id],
                "utility": effective_utilities[skill_id],
                "last_updated_iteration": int(iteration),
                "utility_source": source,
            }
        )
        skill_states[skill_id] = item

    history = old_state.get("history", []) if isinstance(old_state, dict) else []
    if not isinstance(history, list):
        history = []
    history = list(history)[-99:]
    history.append(
        {
            "iteration": int(iteration),
            "source": source,
            "heuristic_mix": float(heuristic_mix),
            "update_rule": update_rule,
            "probabilities_memory": memory,
            "heuristic_prior": prior,
            "probabilities_before": before,
            "probabilities_after": after,
            "utilities": effective_utilities,
            "objective": dict(objective or {}),
        }
    )

    state: Dict[str, object] = {
        "version": ROUTER_STATE_VERSION,
        "mode": source,
        "iteration": int(iteration),
        "update_rule": update_rule,
        "eta": float(eta),
        "utility_clip": float(utility_clip),
        "min_probability": min(float(min_probability), 0.5 / len(ids)) if ids else 0.0,
        "ema_beta": float(ema_beta),
        "heuristic_mix": float(heuristic_mix),
        "probabilities": after,
        "skills": skill_states,
        "objective": dict(objective or {}),
        "history": history,
    }
    save_router_state(state, resolved_state_path)
    return state
