"""Knowledge-gap identification. This module does not recommend actions."""

from __future__ import annotations

import math
from numbers import Real

from src.content.settings import curriculum_settings
from src.common.constants import (
    MASTERY_THRESHOLD_WEAK,
    PREREQUISITE_MASTERY_THRESHOLD,
    SKILL_IDS,
)
from src.learner.mastery import mastery_status, mastery_at_least


def identify_gaps(
    learner_state: dict,
    threshold: float | None = None,
) -> list[dict]:
    """Return evidenced-below-threshold and zero-evidence skills, weakest first."""
    if not isinstance(learner_state, dict):
        raise TypeError("learner_state must be a dictionary")
    if threshold is None:
        threshold = curriculum_settings()["mastery_threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, Real):
        raise TypeError("threshold must be numeric")
    threshold = float(threshold)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0.0 and 1.0")

    skills = learner_state.get("skills")
    if not isinstance(skills, dict):
        raise ValueError("Learner state is missing skill states")

    gaps = []
    for skill_id in SKILL_IDS:
        if skill_id not in skills:
            raise ValueError(f"Learner state is missing skill: {skill_id}")
        state = skills[skill_id]
        if not isinstance(state, dict):
            raise TypeError(f"Skill state for {skill_id} must be a dictionary")
        if "mastery" not in state or "has_evidence" not in state:
            raise ValueError(f"Skill state for {skill_id} is incomplete")

        mastery = state["mastery"]
        if isinstance(mastery, bool) or not isinstance(mastery, Real):
            raise TypeError(f"Mastery for {skill_id} must be numeric")
        mastery = float(mastery)
        if not math.isfinite(mastery) or not 0.0 <= mastery <= 1.0:
            raise ValueError(f"Mastery for {skill_id} must be between 0.0 and 1.0")

        has_evidence = state["has_evidence"]
        if not isinstance(has_evidence, bool):
            raise TypeError(f"has_evidence for {skill_id} must be boolean")

        if not has_evidence or not mastery_at_least(mastery, threshold):
            severity = (
                "high"
                if not mastery_at_least(mastery, MASTERY_THRESHOLD_WEAK)
                else "medium"
            )

            gaps.append(
                {
                    "skill_id": skill_id,
                    "mastery": mastery,
                    "has_evidence": has_evidence,
                    "severity": severity,
                    "status": mastery_status(mastery) if has_evidence else None,
                    "reason": "no evidence" if not has_evidence else "below threshold",
                }
            )

    return sorted(gaps, key=lambda gap: (gap["mastery"], gap["skill_id"]))
