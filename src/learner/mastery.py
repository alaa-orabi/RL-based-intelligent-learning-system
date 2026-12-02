"""Beta-inspired per-skill mastery estimation and updates."""

from __future__ import annotations

import math
from numbers import Real

from src.common.constants import (
    MASTERY_EVIDENCE_WEIGHT,
    MASTERY_PRIOR_ALPHA,
    MASTERY_PRIOR_BETA,
    MASTERY_THRESHOLD_DEVELOPING,
    MASTERY_THRESHOLD_PROFICIENT,
    MASTERY_THRESHOLD_WEAK,
)


def _require_positive_finite(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def _require_normalized_score(value, name: str = "activity_score") -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be between 0.0 and 1.0")
    return result



def mastery_at_least(mastery: float, threshold: float) -> bool:
    """Compare mastery against a threshold with floating-point tolerance."""
    score = _require_normalized_score(mastery, "mastery")
    limit = _require_normalized_score(threshold, "threshold")

    return score >= limit or math.isclose(
        score,
        limit,
        rel_tol=0.0,
        abs_tol=1e-12,
    )


def mastery_status(mastery: float) -> str:
    """Map an evidenced mastery value to the canonical label."""

    score = _require_normalized_score(mastery, "mastery")

    if not mastery_at_least(score, MASTERY_THRESHOLD_WEAK):
        return "Weak"

    if not mastery_at_least(score, MASTERY_THRESHOLD_DEVELOPING):
        return "Developing"

    if not mastery_at_least(score, MASTERY_THRESHOLD_PROFICIENT):
        return "Proficient"

    return "Mastered"


def initialize_skill_state() -> dict:
    """Return a zero-evidence Beta prior; 0.5 is not demonstrated mastery."""
    alpha = float(MASTERY_PRIOR_ALPHA)
    beta = float(MASTERY_PRIOR_BETA)
    return {
        "alpha": alpha,
        "beta": beta,
        "mastery": alpha / (alpha + beta),
        "evidence_count": 0,
        "has_evidence": False,
        "mastery_status": None,
    }


def estimate_mastery(alpha: float, beta: float) -> float:
    """Return the Beta posterior mean alpha / (alpha + beta)."""
    a = _require_positive_finite(alpha, "alpha")
    b = _require_positive_finite(beta, "beta")
    return a / (a + b)


def update_mastery(
    skill_state: dict,
    activity_score: float,
    weight: float = MASTERY_EVIDENCE_WEIGHT,
) -> dict:
    """Return an updated skill state using one normalized evidence score.

    The input dictionary is not mutated. Each call adds one evidence event,
    weighted by ``weight`` in the Beta parameters.
    """
    if not isinstance(skill_state, dict):
        raise TypeError("skill_state must be a dictionary")
    required = {"alpha", "beta", "evidence_count", "has_evidence", "mastery_status"}
    missing = required - set(skill_state)
    if missing:
        raise ValueError(f"Skill state is missing fields: {', '.join(sorted(missing))}")

    alpha = _require_positive_finite(skill_state["alpha"], "alpha")
    beta = _require_positive_finite(skill_state["beta"], "beta")
    score = _require_normalized_score(activity_score)
    evidence_weight = _require_positive_finite(weight, "weight")

    count = skill_state["evidence_count"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("evidence_count must be a non-negative integer")

    new_alpha = alpha + evidence_weight * score
    new_beta = beta + evidence_weight * (1.0 - score)
    mastery = estimate_mastery(new_alpha, new_beta)

    updated = dict(skill_state)
    updated.update({
        "alpha": new_alpha,
        "beta": new_beta,
        "mastery": mastery,
        "evidence_count": count + 1,
        "has_evidence": True,
        "mastery_status": mastery_status(mastery),
    })
    return updated
