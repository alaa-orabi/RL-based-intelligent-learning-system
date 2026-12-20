"""Simulator configuration (Person 3).

Every number in this module is a documented ASSUMPTION of the simulator, not a
project rule. They are collected here so the team can review and change them
in one place. None of these values exist in the Person 1 / Person 2 contract.

Nothing here is visible to the RL agent.
"""

from __future__ import annotations

from dataclasses import dataclass

# Version of the trajectory / observation format produced by this package.
SIMULATOR_SCHEMA_VERSION = "1.1.0"

# --- Action identifiers -------------------------------------------------------
# RL activity IDs are defined by integration_contract.md section 18.
ACTION_PREFIX_LESSON = "ACT-L-"
ACTION_PREFIX_EXERCISE = "ACT-E-"
ACTION_PREFIX_PRACTICE = "ACT-P-"
# The final assessment has a single action ID. Whether the official or the
# exit-evaluation mode is used is decided by the learner state (terminated or
# not), exactly as in Person 2's eligibility rules.
FINAL_ACTION_ID = "FINAL001"

# --- Episode limits ------------------------------------------------------------
# Safety guard only. The real budget (60 counted attempts) is enforced by
# Person 2's code. Every learning action consumes at least one attempt, so a
# well-formed episode ends well before this limit.
DEFAULT_MAX_STEPS = 120

# --- Answer model (ASSUMPTION A1) ---------------------------------------------
# P(correct) = guess + (1 - guess - slip) * sigmoid(steepness * (mastery - required))
# where `required` is the mastery level at which the learner is "50% above the
# guess floor" for a question of a given difficulty.
REQUIRED_MASTERY_BY_DIFFICULTY = {1: 0.30, 2: 0.55, 3: 0.75}
ANSWER_STEEPNESS = 8.0
SLIP_PROBABILITY = 0.05
# Guess probability for question types without options.
OPEN_ANSWER_GUESS_PROBABILITY = 0.03


@dataclass(frozen=True)
class DynamicsConfig:
    """How hidden true mastery changes while the simulated learner studies.

    ASSUMPTION A2: the contract does not say whether learning changes the
    hidden state, but a learner whose ability never changes cannot benefit from
    any recommendation policy, so a small, bounded learning gain is modelled.

    gain = base_gain * profile.learning_rate * (1 - true_mastery)
    """

    enabled: bool = True
    lesson_gain: float = 0.25
    practice_gain: float = 0.05
    slip: float = SLIP_PROBABILITY
    guess_scale: float = 1.0


DEFAULT_DYNAMICS = DynamicsConfig()
