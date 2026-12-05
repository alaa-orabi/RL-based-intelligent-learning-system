"""Shared reward configuration for RL training and evaluation."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class RewardConfig:
    """Weights for observable learning signals; hidden mastery is never used."""

    mastery_gain: float = 10.0
    score: float = 0.10
    newly_completed: float = 0.15
    budget_cost: float = 0.05
    final_pass: float = 2.0
    final_fail: float = -1.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a finite number")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")

    def to_dict(self) -> dict[str, float]:
        return {key: float(value) for key, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, values: dict) -> "RewardConfig":
        expected = set(cls.__dataclass_fields__)
        if set(values) != expected:
            raise ValueError(f"Reward configuration must contain exactly: {sorted(expected)}")
        return cls(**values)


DEFAULT_REWARD_CONFIG = RewardConfig()
