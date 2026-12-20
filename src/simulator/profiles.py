"""Learner profiles and reproducible sampling of hidden true mastery (Person 3).

A profile is a *template*. Each episode draws its own hidden `true_mastery`
around the template values using the episode seed, so the same
(profile, seed) always gives the same learner and different seeds give
different learners of the same ability level.

The numbers below are ASSUMPTIONS (A3) chosen so that the three profiles are
clearly different; they are not project rules and need team confirmation.
"""

from __future__ import annotations

from dataclasses import dataclass
import random

from src.common.constants import SKILL_IDS

JITTER_STD = 0.05
MIN_TRUE_MASTERY = 0.02
MAX_TRUE_MASTERY = 0.98


@dataclass(frozen=True)
class LearnerProfile:
    """Template for a simulated learner."""

    name: str
    base_mastery: dict
    learning_rate: float
    description: str

    def __post_init__(self) -> None:
        if set(self.base_mastery) != set(SKILL_IDS):
            raise ValueError(f"base_mastery must define exactly these skills: {SKILL_IDS}")
        for skill_id, value in self.base_mastery.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"base_mastery[{skill_id}] must be within [0, 1]")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")


PROFILES: dict = {
    "beginner": LearnerProfile(
        name="beginner",
        base_mastery={"variables_types": 0.45, "conditionals": 0.25, "loops": 0.15},
        learning_rate=0.9,
        description="Knows little; weak on conditionals and loops.",
    ),
    "intermediate": LearnerProfile(
        name="intermediate",
        base_mastery={"variables_types": 0.75, "conditionals": 0.55, "loops": 0.35},
        learning_rate=1.0,
        description="Solid on variables, partial on conditionals, weak on loops.",
    ),
    "advanced": LearnerProfile(
        name="advanced",
        base_mastery={"variables_types": 0.92, "conditionals": 0.85, "loops": 0.70},
        learning_rate=1.1,
        description="Strong on all skills; loops are the weakest.",
    ),
}

PROFILE_NAMES = tuple(PROFILES)  # Training distribution stays fixed.
PROFILES["uneven"] = LearnerProfile(
    "uneven",
    {"variables_types": 0.91, "conditionals": 0.16, "loops": 0.80},
    0.85,
    "Held-out stress profile with nonmonotonic starting strengths.",
)


def get_profile(name: str) -> LearnerProfile:
    """Return a profile by (case-insensitive) name."""
    if not isinstance(name, str):
        raise TypeError("profile name must be a string")
    key = name.strip().lower()
    if key not in PROFILES:
        raise ValueError(f"Unknown profile '{name}'. Valid profiles: {', '.join(PROFILE_NAMES)}")
    return PROFILES[key]


def _clip(value: float) -> float:
    return max(MIN_TRUE_MASTERY, min(MAX_TRUE_MASTERY, value))


def sample_true_mastery(profile: LearnerProfile, seed: int) -> dict:
    """Draw the hidden true mastery of one learner. Deterministic for a seed."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    rng = random.Random(f"true-mastery:{profile.name}:{seed}")
    return {
        skill_id: _clip(profile.base_mastery[skill_id] + rng.gauss(0.0, JITTER_STD))
        for skill_id in SKILL_IDS
    }


def validate_true_mastery(values: dict) -> dict:
    """Validate a user-supplied true-mastery override (for custom demo learners)."""
    if not isinstance(values, dict) or set(values) != set(SKILL_IDS):
        raise ValueError(f"true_mastery override must define exactly these skills: {SKILL_IDS}")
    checked = {}
    for skill_id in SKILL_IDS:
        value = values[skill_id]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
            raise ValueError(f"true_mastery[{skill_id}] must be a number within [0, 1]")
        checked[skill_id] = float(value)
    return checked
