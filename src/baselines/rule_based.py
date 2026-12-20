"""Rule-based baseline (Person 5).

A hand-written "teacher" policy. It reads only the agent-visible observation
(estimated mastery, completed items, eligible actions); it never sees hidden
simulator information.

Rules, in priority order:
 1. Only the final is available            -> take the final.
 2. Every skill has evidence and an estimated mastery >= MASTERY_TARGET
    and the final is available             -> take the final.
 3. Otherwise choose a skill to work on: skills that are still below the
    target come first, in curriculum order (prerequisites first); skills that
    already reached the target come after (their lessons/exercises are still
    needed to unlock the final).
 4. Inside that skill prefer: a new exercise (it gives mastery evidence)
    -> a new lesson -> (only for skills below the target) repeat an exercise.
 5. If nothing matched, repeat any eligible exercise in a fixed rotation.
"""

from __future__ import annotations

from src.common.constants import PREREQUISITE_MASTERY_THRESHOLD, SKILL_IDS
from src.simulator.actions import build_action_table
from src.simulator.config import FINAL_ACTION_ID


class RuleBasedPolicy:
    """policy(observation) -> action_id, same interface as the RL policies."""

    def __init__(
        self, action_table: dict | None = None, mastery_target: float | None = None
    ) -> None:
        self._table = action_table if action_table is not None else build_action_table()
        self._target = mastery_target

    def _reached(self, skill: dict, threshold: float) -> bool:
        return (
            bool(skill["has_evidence"])
            and skill["evidence_count"] >= 4
            and skill["mastery_estimate"] >= threshold
        )

    def __call__(self, observation: dict) -> str:
        eligible = observation["eligible_actions"]
        if not eligible:
            raise ValueError("No eligible action")
        non_final = [a for a in eligible if a != FINAL_ACTION_ID]
        skills = observation["skills"]
        threshold = (
            self._target
            if self._target is not None
            else observation.get("mastery_threshold", PREREQUISITE_MASTERY_THRESHOLD)
        )

        from src.rl.adaptive import fit_priority

        # Rule 1 and 2
        if not non_final:
            return FINAL_ACTION_ID
        if FINAL_ACTION_ID in eligible and all(
            self._reached(skills[s], threshold) for s in SKILL_IDS
        ):
            return FINAL_ACTION_ID

        # Rule 3
        below = [s for s in SKILL_IDS if not self._reached(skills[s], threshold)]
        above = [s for s in SKILL_IDS if self._reached(skills[s], threshold)]
        done_lessons = set(observation["completed_lessons"])
        done_exercises = set(observation["completed_exercises"])

        # Rule 4
        for skill_id in below + above:
            options = [a for a in non_final if self._table[a]["skill_id"] == skill_id]
            new_exercises = [
                a
                for a in options
                if self._table[a]["action_type"] == "exercise"
                and self._table[a]["content_id"] not in done_exercises
            ]
            if new_exercises:
                return max(
                    new_exercises,
                    key=lambda a: fit_priority(a, observation, self._table),
                )
            new_lessons = [
                a
                for a in options
                if self._table[a]["action_type"] == "lesson"
                and self._table[a]["content_id"] not in done_lessons
            ]
            if new_lessons:
                return new_lessons[0]
            if skill_id in below:
                repeats = [
                    a for a in options if self._table[a]["action_type"] == "exercise"
                ]
                if repeats:
                    return repeats[observation["step_index"] % len(repeats)]

        # Rule 5
        repeats = [a for a in non_final if self._table[a]["action_type"] == "exercise"]
        pool = repeats or non_final
        return pool[observation["step_index"] % len(pool)]
