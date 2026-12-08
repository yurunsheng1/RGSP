"""Delayed lookahead weighting for Questioner GRPO advantages.

This module deliberately operates after GRPO group normalization. It never
modifies rewards, router probabilities, or skill sampling.
"""

import json
import math
import re
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch


def _finite_float(value: object) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _extract_tilde_g(item: Mapping[str, object], *, mode: str) -> Optional[float]:
    """Extract the saved shrinkage-adjusted utility without recomputing probes."""
    for key in ("tilde_g", "lookahead_utility", "raw_utility"):
        value = _finite_float(item.get(key))
        if value is not None:
            return value

    gain = _finite_float(item.get("lookahead_gain"))
    shrinkage = _finite_float(item.get("lookahead_shrinkage"))
    if gain is not None:
        return gain * (1.0 if shrinkage is None else shrinkage)

    source = str(item.get("utility_source") or mode).lower()
    if "lookahead" in source:
        return _finite_float(item.get("utility"))
    return None


def load_lookahead_utilities(path: str) -> Dict[str, float]:
    """Load per-skill tilde_g from a router state or lookahead report JSON."""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Questioner lookahead utility file must contain a JSON object: {path}")

    mode = str(payload.get("mode") or "").lower()
    if mode and "lookahead" not in mode:
        raise ValueError(
            "Questioner lookahead weighting requires a lookahead router state/report, "
            f"but {path} has mode={mode!r}."
        )

    skill_entries = payload.get("skills")
    if not isinstance(skill_entries, Mapping):
        raise ValueError(f"Questioner lookahead utility file has no skill mapping: {path}")

    utilities: Dict[str, float] = {}
    for skill_id, raw_item in skill_entries.items():
        normalized_id = str(skill_id).strip()
        if not normalized_id or not isinstance(raw_item, Mapping):
            continue
        utility = _extract_tilde_g(raw_item, mode=mode)
        if utility is not None:
            utilities[normalized_id] = utility

    if skill_entries and not utilities:
        raise ValueError(f"No saved lookahead utilities were found in {path}")
    return utilities


def normalized_lookahead_weights(
    utilities: Mapping[str, float],
    *,
    beta: float = 0.5,
    min_weight: float = 0.5,
    max_weight: float = 2.0,
) -> Dict[str, float]:
    """Compute clip(exp(beta * tilde_g) / mean_skill_exp)."""
    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError("questioner_lookahead_beta must be finite and non-negative.")
    if not math.isfinite(min_weight) or min_weight <= 0.0:
        raise ValueError("questioner_lookahead_min_weight must be finite and positive.")
    if not math.isfinite(max_weight) or max_weight < min_weight:
        raise ValueError(
            "questioner_lookahead_max_weight must be finite and at least questioner_lookahead_min_weight."
        )

    scaled_utilities: Dict[str, float] = {}
    for raw_skill_id, raw_utility in utilities.items():
        skill_id = str(raw_skill_id).strip()
        utility = _finite_float(raw_utility)
        if skill_id and utility is not None:
            scaled_utility = beta * utility
            if not math.isfinite(scaled_utility):
                raise ValueError(f"Non-finite beta * tilde_g for skill {skill_id!r}.")
            scaled_utilities[skill_id] = scaled_utility

    if not scaled_utilities:
        return {}

    # Subtracting a shared offset preserves exp ratios while preventing overflow.
    offset = max(scaled_utilities.values())
    exponentiated = {
        skill_id: math.exp(value - offset) for skill_id, value in scaled_utilities.items()
    }

    mean_weight = math.fsum(exponentiated.values()) / len(exponentiated)
    return {
        skill_id: min(max(value / mean_weight, min_weight), max_weight)
        for skill_id, value in exponentiated.items()
    }


def _normalize_skill_id(value: object) -> str:
    if value is None:
        return ""
    skill_id = str(value).strip()
    return "" if skill_id.lower() in {"", "none", "nan"} else skill_id


def _metric_skill_id(skill_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", skill_id)[:128] or "unknown"


@dataclass
class QuestionerLookaheadWeighter:
    """Apply saved lookahead utilities to already-normalized GRPO advantages."""

    utilities: Mapping[str, float]
    beta: float = 0.5
    min_weight: float = 0.5
    max_weight: float = 2.0
    source_path: Optional[str] = None
    weights: Dict[str, float] = field(init=False)

    def __post_init__(self) -> None:
        self.weights = normalized_lookahead_weights(
            self.utilities,
            beta=self.beta,
            min_weight=self.min_weight,
            max_weight=self.max_weight,
        )

    @classmethod
    def from_json(
        cls,
        path: str,
        *,
        beta: float = 0.5,
        min_weight: float = 0.5,
        max_weight: float = 2.0,
    ) -> "QuestionerLookaheadWeighter":
        return cls(
            load_lookahead_utilities(path),
            beta=beta,
            min_weight=min_weight,
            max_weight=max_weight,
            source_path=path,
        )

    def weight_for(self, skill_id: object) -> float:
        normalized_id = _normalize_skill_id(skill_id)
        if not normalized_id:
            return 1.0
        return self.weights.get(normalized_id, 1.0)

    def reweight_advantages(
        self,
        advantages: torch.Tensor,
        skill_ids: Sequence[object],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Multiply each response advantage by its sample's skill weight."""
        normalized_ids = [_normalize_skill_id(skill_id) for skill_id in skill_ids]
        if len(normalized_ids) != advantages.shape[0]:
            raise ValueError(
                "questioner_skill_id batch length does not match advantages: "
                f"{len(normalized_ids)} != {advantages.shape[0]}"
            )

        sample_weights = [self.weight_for(skill_id) for skill_id in normalized_ids]
        weight_tensor = advantages.new_tensor(sample_weights)
        weight_tensor = weight_tensor.reshape((-1,) + (1,) * (advantages.ndim - 1))
        reweighted = advantages * weight_tensor

        sample_count = len(normalized_ids)
        no_skill_count = sum(not skill_id for skill_id in normalized_ids)
        missing_count = sum(
            bool(skill_id) and skill_id not in self.weights for skill_id in normalized_ids
        )
        known_skill_weights = [
            weight
            for skill_id, weight in zip(normalized_ids, sample_weights)
            if skill_id in self.weights
        ]
        metrics = {
            "questioner_lookahead/beta": float(self.beta),
            "questioner_lookahead/loaded_skill_count": float(len(self.weights)),
            "questioner_lookahead/mean_weight": (
                math.fsum(sample_weights) / sample_count if sample_count else 1.0
            ),
            "questioner_lookahead/min_weight": min(sample_weights, default=1.0),
            "questioner_lookahead/max_weight": max(sample_weights, default=1.0),
            "questioner_lookahead/mean_skill_weight": (
                math.fsum(known_skill_weights) / len(known_skill_weights)
                if known_skill_weights
                else 1.0
            ),
            "questioner_lookahead/no_skill_fraction": (
                no_skill_count / sample_count if sample_count else 0.0
            ),
            "questioner_lookahead/missing_utility_fraction": (
                missing_count / sample_count if sample_count else 0.0
            ),
        }

        for skill_id in sorted(set(normalized_ids)):
            if not skill_id:
                continue
            indices = [index for index, current_id in enumerate(normalized_ids) if current_id == skill_id]
            skill_mean = math.fsum(sample_weights[index] for index in indices) / len(indices)
            metrics[
                f"questioner_lookahead/skill_weight/{_metric_skill_id(skill_id)}"
            ] = skill_mean

        return reweighted, metrics

