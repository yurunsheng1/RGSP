"""Two-objective Conflict-Averse Gradient Descent utilities.

The Solver uses exactly two aggregate objectives: a plastic curriculum loss
and a stable retention loss.  Keeping this implementation two-dimensional
avoids a scipy dependency and, more importantly, avoids one gradient copy per
skill.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CAGradCoefficients:
    plastic: float
    stable: float
    plastic_weight: float
    stable_weight: float
    cosine: float
    plastic_norm: float
    stable_norm: float
    combined_norm: float


def _objective(weight: float, pp: float, ps: float, ss: float, scale: float) -> float:
    stable_weight = 1.0 - weight
    gw_dot_g0 = 0.5 * (
        weight * (pp + ps) + stable_weight * (ps + ss)
    )
    gw_sq = (
        weight * weight * pp
        + 2.0 * weight * stable_weight * ps
        + stable_weight * stable_weight * ss
    )
    return gw_dot_g0 + scale * math.sqrt(max(gw_sq, 0.0) + 1e-12)


def two_task_cagrad_coefficients(
    plastic_sq_norm: float,
    plastic_stable_dot: float,
    stable_sq_norm: float,
    *,
    conflict_aversion: float = 0.4,
    rescale: bool = True,
    normalize_gradients: bool = False,
) -> CAGradCoefficients:
    """Return coefficients for the exact two-task CAGrad objective.

    This is the one-dimensional specialization of the original CAGrad simplex
    problem.  A golden-section solve is deterministic and sufficiently precise
    for the scalar task weight while all large tensors stay sharded.
    """

    values = (plastic_sq_norm, plastic_stable_dot, stable_sq_norm, conflict_aversion)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("CAGrad inputs must be finite")
    if plastic_sq_norm < 0.0 or stable_sq_norm < 0.0:
        raise ValueError("CAGrad squared norms must be non-negative")
    if not 0.0 <= conflict_aversion < 1.0:
        raise ValueError("conflict_aversion must be in [0, 1)")

    eps = 1e-12
    plastic_norm = math.sqrt(max(plastic_sq_norm, 0.0))
    stable_norm = math.sqrt(max(stable_sq_norm, 0.0))
    cosine = plastic_stable_dot / max(plastic_norm * stable_norm, eps)
    cosine = max(-1.0, min(1.0, cosine))

    # A missing/zero retention signal should not attenuate learning progress.
    if plastic_norm <= eps or stable_norm <= eps:
        return CAGradCoefficients(
            plastic=1.0 if plastic_norm > eps else 0.0,
            stable=1.0 if stable_norm > eps and plastic_norm <= eps else 0.0,
            plastic_weight=1.0 if plastic_norm > eps else 0.0,
            stable_weight=1.0 if stable_norm > eps and plastic_norm <= eps else 0.0,
            cosine=cosine,
            plastic_norm=plastic_norm,
            stable_norm=stable_norm,
            combined_norm=plastic_norm if plastic_norm > eps else stable_norm,
        )

    # CAGrad is otherwise highly sensitive to objective scale. In the
    # plasticity/stability setting the teacher-forced retention gradient can
    # be tens of times larger than the policy gradient, making protection
    # dominate learning. Optimize over unit directions, then restore the
    # plastic gradient scale. Returned coefficients still multiply the raw
    # (unnormalized) gradients.
    if normalize_gradients:
        objective_pp = 1.0
        objective_ps = cosine
        objective_ss = 1.0
    else:
        objective_pp = plastic_sq_norm
        objective_ps = plastic_stable_dot
        objective_ss = stable_sq_norm

    g0_sq = 0.25 * (objective_pp + 2.0 * objective_ps + objective_ss)
    g0_norm = math.sqrt(max(g0_sq, 0.0) + eps)
    scale = conflict_aversion * g0_norm

    if conflict_aversion == 0.0:
        plastic_weight = stable_weight = 0.5
        plastic_coef = stable_coef = 0.5
    else:
        left, right = 0.0, 1.0
        inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
        x1 = right - inv_phi * (right - left)
        x2 = left + inv_phi * (right - left)
        f1 = _objective(x1, objective_pp, objective_ps, objective_ss, scale)
        f2 = _objective(x2, objective_pp, objective_ps, objective_ss, scale)
        for _ in range(64):
            if f1 <= f2:
                right, x2, f2 = x2, x1, f1
                x1 = right - inv_phi * (right - left)
                f1 = _objective(x1, objective_pp, objective_ps, objective_ss, scale)
            else:
                left, x1, f1 = x1, x2, f2
                x2 = left + inv_phi * (right - left)
                f2 = _objective(x2, objective_pp, objective_ps, objective_ss, scale)
        plastic_weight = 0.5 * (left + right)
        stable_weight = 1.0 - plastic_weight
        gw_sq = (
            plastic_weight * plastic_weight * objective_pp
            + 2.0 * plastic_weight * stable_weight * objective_ps
            + stable_weight * stable_weight * objective_ss
        )
        multiplier = scale / math.sqrt(max(gw_sq, 0.0) + eps)
        plastic_coef = 0.5 + multiplier * plastic_weight
        stable_coef = 0.5 + multiplier * stable_weight
        if rescale:
            denominator = 1.0 + conflict_aversion * conflict_aversion
            plastic_coef /= denominator
            stable_coef /= denominator

    if normalize_gradients:
        # Restore the plastic gradient scale while keeping equalized inputs.
        # The result remains coefficients on the original raw gradients.
        stable_coef *= plastic_norm / stable_norm

    combined_sq = (
        plastic_coef * plastic_coef * plastic_sq_norm
        + 2.0 * plastic_coef * stable_coef * plastic_stable_dot
        + stable_coef * stable_coef * stable_sq_norm
    )
    return CAGradCoefficients(
        plastic=plastic_coef,
        stable=stable_coef,
        plastic_weight=plastic_weight,
        stable_weight=stable_weight,
        cosine=cosine,
        plastic_norm=plastic_norm,
        stable_norm=stable_norm,
        combined_norm=math.sqrt(max(combined_sq, 0.0)),
    )


def combine_dense_gradients(
    plastic: torch.Tensor,
    stable: torch.Tensor,
    *,
    conflict_aversion: float = 0.4,
    rescale: bool = True,
    normalize_gradients: bool = False,
) -> tuple[torch.Tensor, CAGradCoefficients]:
    """Small dense reference implementation used by unit tests."""

    if plastic.shape != stable.shape:
        raise ValueError("plastic and stable gradients must have identical shapes")
    plastic_float = plastic.detach().float().reshape(-1)
    stable_float = stable.detach().float().reshape(-1)
    coefficients = two_task_cagrad_coefficients(
        float(torch.dot(plastic_float, plastic_float)),
        float(torch.dot(plastic_float, stable_float)),
        float(torch.dot(stable_float, stable_float)),
        conflict_aversion=conflict_aversion,
        rescale=rescale,
        normalize_gradients=normalize_gradients,
    )
    combined = plastic * coefficients.plastic + stable * coefficients.stable
    return combined, coefficients
