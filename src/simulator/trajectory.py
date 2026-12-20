"""Trajectory recording, schema validation, and JSON export (Person 3).

Trajectory schema (version 1.0.0). All fields are plain JSON types.

{
  "schema_version": "1.0.0",
  "contract_version": "1.2.0",
  "metadata": {                       # offline information about the episode
    "episode_id", "learner_id", "profile_name", "seed", "max_steps",
    "include_question_actions", "action_ids", "dynamics"
  },
  "initial_observation": <observation>,
  "diagnostic": {"attempt_id", "submitted_answers", "score", "skill_scores"},
  "steps": [
    {
      "step_index",                   # 0-based
      "observation",                  # observation BEFORE the action
      "action_id",
      "action_type",                  # lesson | exercise | practice_question | final
      "attempts": [ {attempt_id, activity_id, assessment_id, submitted_answers,
                     score, skill_scores, question_correct} ],
      "result": {action_id, action_type, score, skill_scores, passed, ...},
      "signals": {score, mastery_before, mastery_after, mastery_delta,
                  attempts_used_before, attempts_used_after, budget_cost,
                  newly_completed, is_retake},
      "next_observation",             # observation AFTER the action
      "terminated", "truncated", "termination_reason"
    }
  ],
  "outcome": {terminated, truncated, termination_reason, num_steps,
              attempts_used, course_completed, final_assessment,
              final_mastery_estimates},
  "hidden_debug": {...}               # ONLY when exported with include_hidden=True
}

`observation`, `next_observation`, `attempts`, `result` and `signals` contain
no hidden simulator information. `metadata.profile_name` is offline
bookkeeping (for analysis) and must not be used as a model input.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from src.simulator.config import SIMULATOR_SCHEMA_VERSION
from src.simulator.observation import assert_no_hidden_information

from src.common.constants import SCHEMA_VERSION as CONTRACT_VERSION

_REQUIRED_TOP = (
    "schema_version",
    "contract_version",
    "metadata",
    "initial_observation",
    "diagnostic",
    "steps",
    "outcome",
)
_REQUIRED_STEP = (
    "step_index",
    "observation",
    "action_id",
    "action_type",
    "attempts",
    "result",
    "signals",
    "next_observation",
    "terminated",
    "truncated",
    "termination_reason",
)
_REQUIRED_SIGNALS = (
    "score",
    "mastery_before",
    "mastery_after",
    "mastery_delta",
    "attempts_used_before",
    "attempts_used_after",
    "budget_cost",
    "newly_completed",
    "is_retake",
)
_REQUIRED_OUTCOME = (
    "terminated",
    "truncated",
    "termination_reason",
    "num_steps",
    "attempts_used",
    "course_completed",
    "final_assessment",
    "final_mastery_estimates",
)


class TrajectoryRecorder:
    """Accumulates one episode and produces the trajectory dictionary."""

    def __init__(self, metadata: dict, initial_observation: dict, diagnostic: dict) -> None:
        self._data = {
            "schema_version": SIMULATOR_SCHEMA_VERSION,
            "contract_version": CONTRACT_VERSION,
            "metadata": deepcopy(metadata),
            "initial_observation": deepcopy(initial_observation),
            "diagnostic": deepcopy(diagnostic),
            "steps": [],
            "outcome": None,
        }
        self._hidden: list = []

    def add_hidden_snapshot(self, step_index: int, true_mastery: dict) -> None:
        self._hidden.append({"step_index": step_index, "true_mastery": dict(true_mastery)})

    def add_step(self, record: dict) -> None:
        self._data["steps"].append(deepcopy(record))

    def finish(self, outcome: dict) -> None:
        self._data["outcome"] = deepcopy(outcome)

    def to_dict(self, include_hidden: bool = False) -> dict:
        data = deepcopy(self._data)
        if include_hidden:
            data["hidden_debug"] = {
                "warning": "Contains simulator-only true mastery. Never feed to an RL agent.",
                "true_mastery_by_step": deepcopy(self._hidden),
            }
        return data


def validate_trajectory(trajectory: dict) -> None:
    """Raise ValueError/AssertionError when a trajectory violates the schema."""
    for key in _REQUIRED_TOP:
        if key not in trajectory:
            raise ValueError(f"Trajectory is missing field: {key}")
    if trajectory["schema_version"] not in (SIMULATOR_SCHEMA_VERSION, "1.0.0"):
        raise ValueError("Unsupported trajectory schema_version")
    if trajectory["outcome"] is None:
        raise ValueError("Trajectory is not finished (outcome is None)")
    for key in _REQUIRED_OUTCOME:
        if key not in trajectory["outcome"]:
            raise ValueError(f"Outcome is missing field: {key}")
    steps = trajectory["steps"]
    if trajectory["outcome"]["num_steps"] != len(steps):
        raise ValueError("outcome.num_steps does not match the number of steps")
    previous_next = trajectory["initial_observation"]
    for index, step in enumerate(steps):
        for key in _REQUIRED_STEP:
            if key not in step:
                raise ValueError(f"Step {index} is missing field: {key}")
        if step["step_index"] != index:
            raise ValueError(f"Step {index} has a wrong step_index")
        for key in _REQUIRED_SIGNALS:
            if key not in step["signals"]:
                raise ValueError(f"Step {index} signals are missing field: {key}")
        if step["observation"] != previous_next:
            raise ValueError(
                f"Step {index} observation does not match the previous next_observation"
            )
        if step["action_id"] not in step["observation"]["eligible_actions"]:
            raise ValueError(f"Step {index} action was not eligible")
        previous_next = step["next_observation"]
    # Agent-visible parts must be free of hidden information.
    assert_no_hidden_information(trajectory["initial_observation"])
    for step in steps:
        for part in (
            "observation",
            "attempts",
            "result",
            "signals",
            "next_observation",
        ):
            assert_no_hidden_information(step[part])


def write_trajectory(trajectory: dict, path) -> Path:
    """Write a trajectory as UTF-8 JSON, creating parent folders."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(trajectory, indent=2, sort_keys=False), encoding="utf-8")
    return target


def read_trajectory(path) -> dict:
    """Load a trajectory JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
