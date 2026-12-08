"""Euclidean projection onto g_update dot g_retention >= 0.

Inputs are loss gradients (AdamW subtracts them). This constrains the raw
pre-optimizer gradient, not the momentum/preconditioned AdamW displacement.
"""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class ProjectionCoefficients:
    plastic: float
    stable: float
    cosine: float
    plastic_norm: float
    stable_norm: float
    combined_norm: float
    dot_before: float
    dot_after: float


def retention_projection_coefficients(pp: float, ps: float, ss: float) -> ProjectionCoefficients:
    if not all(math.isfinite(x) for x in (pp, ps, ss)) or pp < 0 or ss < 0:
        raise ValueError("Gradient products must be finite with nonnegative squared norms")
    # Avoid an additive epsilon: it would leave a negative residual at small
    # retention scales. A zero retention gradient imposes no constraint.
    coefficient = max(0.0, -ps / ss) if ss > 0.0 else 0.0
    if not math.isfinite(coefficient):
        raise ValueError("Retention projection coefficient overflow")
    pn, sn = math.sqrt(pp), math.sqrt(ss)
    cosine = max(-1.0, min(1.0, ps / (pn * sn))) if pn > 0 and sn > 0 else 0.0
    combined = math.sqrt(max(0.0, pp + 2 * coefficient * ps + coefficient**2 * ss))
    return ProjectionCoefficients(1.0, coefficient, cosine, pn, sn, combined, ps, ps + coefficient * ss)
