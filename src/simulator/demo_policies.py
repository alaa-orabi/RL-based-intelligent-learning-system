"""Tiny demonstration policies (Person 3).

These exist ONLY to exercise the simulator, to generate sample trajectories,
and to give Person 4 / Person 5 a working example of the policy call
signature `policy(observation) -> action_id`.

They are NOT the project's baselines. The fixed-sequence and rule-based
baselines used in the final comparison belong to Person 5.
"""
from __future__ import annotations

import random

from src.simulator.config import FINAL_ACTION_ID


class RandomPolicy:
    """Pick uniformly among the eligible actions (reproducible via `seed`)."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def __call__(self, observation: dict) -> str:
        return self._rng.choice(observation["eligible_actions"])


class FirstEligiblePolicy:
    """Always take the first eligible action in catalogue order (lessons first)."""

    def __call__(self, observation: dict) -> str:
        return observation["eligible_actions"][0]


class GapTargetingDemoPolicy:
    """Work on the weakest skill that has an available action.

    Rules (all use agent-visible data only):
    1. If only the final is available, take it.
    2. Take the final when every estimated mastery >= `final_threshold`, or when
       few attempts remain.
    3. Otherwise pick the skill with the lowest estimate that has an eligible
       action; prefer a not-yet-completed lesson, then a not-yet-completed
       exercise, then any exercise (a retake).
    """

    def __init__(self, action_table: dict, final_threshold: float = 0.70,
                 min_attempts_before_final_push: int = 6) -> None:
        self._table = action_table
        self._threshold = final_threshold
        self._push = min_attempts_before_final_push

    def __call__(self, observation: dict) -> str:
        eligible = observation["eligible_actions"]
        non_final = [a for a in eligible if a != FINAL_ACTION_ID]
        if not non_final:
            return FINAL_ACTION_ID
        skills = observation["skills"]
        ready = all(s["has_evidence"] and s["mastery_estimate"] >= self._threshold
                    for s in skills.values())
        if FINAL_ACTION_ID in eligible and (ready or observation["attempts_remaining"] <= self._push):
            return FINAL_ACTION_ID

        def level(skill_id: str) -> float:
            return skills[skill_id]["mastery_estimate"]

        by_skill: dict = {}
        for action_id in non_final:
            by_skill.setdefault(self._table[action_id]["skill_id"], []).append(action_id)
        target = min(by_skill, key=lambda s: (level(s), s))
        candidates = by_skill[target]
        done_lessons = set(observation["completed_lessons"])
        done_exercises = set(observation["completed_exercises"])
        for action_id in candidates:
            meta = self._table[action_id]
            if meta["action_type"] == "lesson" and meta["content_id"] not in done_lessons:
                return action_id
        for action_id in candidates:
            meta = self._table[action_id]
            if meta["action_type"] != "lesson" and meta["content_id"] not in done_exercises:
                return action_id
        return candidates[0]
