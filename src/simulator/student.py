"""Simulated student: hidden state and answer generation (Person 3).

This is the ONLY module that reads internal question records (which contain
the answer key). It is used to produce *plain answers* (strings). Answers are
then scored by Person 1's `score_assessment_by_id`; nothing is executed and
nothing here is ever placed into an agent observation.
"""

from __future__ import annotations

import math
import random

from src.api import get_assessment_questions
from src.common.constants import SKILL_IDS
from src.simulator.config import (
    ANSWER_STEEPNESS,
    DEFAULT_DYNAMICS,
    OPEN_ANSWER_GUESS_PROBABILITY,
    REQUIRED_MASTERY_BY_DIFFICULTY,
    SLIP_PROBABILITY,
    DynamicsConfig,
)
from src.simulator.profiles import (
    LearnerProfile,
    sample_true_mastery,
    validate_true_mastery,
)

_QUESTION_CACHE: dict = {}


def _internal_questions(assessment_id: str) -> list:
    """Internal question records (with answer key), cached read-only copies."""
    if assessment_id not in _QUESTION_CACHE:
        _QUESTION_CACHE[assessment_id] = get_assessment_questions(assessment_id, student_view=False)
    return _QUESTION_CACHE[assessment_id]


def probability_correct(
    true_mastery: float, difficulty: int, guess: float, slip: float = SLIP_PROBABILITY
) -> float:
    """Probability that a learner answers one question correctly (assumption A1)."""
    required = REQUIRED_MASTERY_BY_DIFFICULTY[int(difficulty)]
    logistic = 1.0 / (1.0 + math.exp(-ANSWER_STEEPNESS * (true_mastery - required)))
    return guess + (1.0 - guess - slip) * logistic


class SimulatedStudent:
    """A learner with hidden true mastery and a private random stream."""

    def __init__(
        self,
        profile: LearnerProfile,
        seed: int,
        true_mastery_override: dict | None = None,
        dynamics: DynamicsConfig = DEFAULT_DYNAMICS,
    ) -> None:
        self.profile = profile
        self.seed = seed
        self.dynamics = dynamics
        if true_mastery_override is not None:
            self._true_mastery = validate_true_mastery(true_mastery_override)
        else:
            self._true_mastery = sample_true_mastery(profile, seed)
        # Separate stream from the one that drew true mastery.
        self._rng = random.Random(f"responses:{profile.name}:{seed}")

    # -- hidden state (never exposed through observations) --------------------
    def _snapshot_true_mastery(self) -> dict:
        """Debug/test accessor. Do not put the result into observations."""
        return dict(self._true_mastery)

    # -- answering ------------------------------------------------------------
    def answer_assessment(self, assessment_id: str) -> dict:
        """Return {question_id: plain answer} for every question of an assessment."""
        return {
            question["question_id"]: self._answer_question(question)
            for question in _internal_questions(assessment_id)
        }

    def _answer_question(self, question: dict):
        if question["question_type"] == "mcq":
            guess = 1.0 / len(question["options"])
        else:
            guess = OPEN_ANSWER_GUESS_PROBABILITY
        mastery = self._true_mastery[question["skill_id"]]
        p_correct = probability_correct(
            mastery,
            question["difficulty"],
            guess * self.dynamics.guess_scale,
            self.dynamics.slip,
        )
        if self._rng.random() < p_correct:
            return question["correct_answer"]
        return self._wrong_answer(question)

    def _wrong_answer(self, question: dict):
        """A plausible wrong answer as plain text. Never executes anything."""
        expected = str(question["correct_answer"])
        if question["question_type"] == "mcq":
            distractors = [o for o in question["options"] if o != question["correct_answer"]]
            return self._rng.choice(distractors)
        try:
            number = float(expected)
        except ValueError:
            number = None
        if number is not None:
            offset = self._rng.choice([-2, -1, 1, 2])
            wrong = number + offset
            return str(int(wrong)) if wrong == int(wrong) else str(wrong)
        # Text answer (code trace producing a word / string).
        return f"{expected}_wrong"

    # -- learning (assumption A2) ---------------------------------------------
    def learn_from_lesson(self, skill_id: str) -> None:
        self._gain(skill_id, self.dynamics.lesson_gain)

    def learn_from_practice(self, skill_id: str) -> None:
        self._gain(skill_id, self.dynamics.practice_gain)

    def _gain(self, skill_id: str, base_gain: float) -> None:
        if not self.dynamics.enabled:
            return
        if skill_id not in SKILL_IDS:
            raise ValueError(f"Unknown skill: {skill_id}")
        current = self._true_mastery[skill_id]
        gain = base_gain * self.profile.learning_rate * (1.0 - current)
        self._true_mastery[skill_id] = min(0.99, current + gain)
