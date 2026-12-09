"""Fixed-sequence baseline (Person 5).

Every learner follows the SAME curriculum order, whatever their results:
    lesson -> its exercises -> next lesson -> ... -> final assessment.

It never looks at mastery. The only reaction to the learner is forced by the
rules of the system: if the next item in the sequence is not eligible yet
(for example a lesson that is locked because the previous skill is below the
prerequisite threshold), the baseline repeats already-completed exercises in
a fixed rotation until the lesson unlocks.
"""
from __future__ import annotations

from src.simulator.config import FINAL_ACTION_ID

# Curriculum order: each lesson followed by the exercises that belong to it.
FIXED_SEQUENCE = (
    "ACT-L-LES001", "ACT-E-EX001",
    "ACT-L-LES002", "ACT-E-EX002", "ACT-E-EX003",
    "ACT-L-LES003", "ACT-E-EX004",
    "ACT-L-LES004", "ACT-E-EX005",
    "ACT-L-LES005", "ACT-E-EX006", "ACT-E-EX007",
    "ACT-L-LES006", "ACT-E-EX008",
    "ACT-L-LES007", "ACT-E-EX009",
    "ACT-L-LES008", "ACT-E-EX010", "ACT-E-EX011",
    "ACT-L-LES009", "ACT-E-EX012",
)


def _is_done(action_id: str, observation: dict) -> bool:
    content_id = action_id.split("-", 2)[2]
    if action_id.startswith("ACT-L-"):
        return content_id in observation["completed_lessons"]
    return content_id in observation["completed_exercises"]


class FixedSequencePolicy:
    """policy(observation) -> action_id, same interface as the RL policies."""

    def __init__(self, sequence=FIXED_SEQUENCE) -> None:
        self._sequence = tuple(sequence)

    def __call__(self, observation: dict) -> str:
        eligible = observation["eligible_actions"]
        if not eligible:
            raise ValueError("No eligible action")

        # 1. Next not-yet-done item of the fixed sequence that is allowed now.
        for action_id in self._sequence:
            if action_id in eligible and not _is_done(action_id, observation):
                return action_id

        # 2. Whole sequence finished (or the rest is locked): take the final.
        if FINAL_ACTION_ID in eligible:
            all_done = all(_is_done(a, observation) for a in self._sequence)
            only_final = all(a == FINAL_ACTION_ID for a in eligible)
            if all_done or only_final:
                return FINAL_ACTION_ID

        # 3. Blocked: repeat completed exercises in a fixed rotation.
        repeats = [a for a in self._sequence if a in eligible]
        if repeats:
            return repeats[observation["step_index"] % len(repeats)]
        return eligible[0]
