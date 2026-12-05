"""Tabular Q-learning policy and safe application recommendation adapter."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping

from src.api import get_eligible_activities, get_exercises, get_lessons
from src.common.constants import PREREQUISITES
from src.rl.config import RewardConfig
from src.simulator.actions import build_action_table, build_eligibility_catalog
from src.simulator.observation import build_observation

POLICY_SCHEMA_VERSION = "1.0.0"
DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "outputs" / "main_policy.json"


def observation_state_key(observation: dict, action_table: dict) -> str:
    """Aggregate public learner observations into a compact tabular state."""
    skills = observation["skills"]
    skill_ids = list(skills)
    lessons_by_skill = {skill_id: 0 for skill_id in skill_ids}
    exercises_by_skill = {skill_id: 0 for skill_id in skill_ids}
    for action in action_table.values():
        skill_id = action["skill_id"]
        if skill_id not in skill_ids:
            continue
        if action["action_type"] == "lesson" and action["content_id"] in observation["completed_lessons"]:
            lessons_by_skill[skill_id] += 1
        elif action["action_type"] == "exercise" and action["content_id"] in observation["completed_exercises"]:
            exercises_by_skill[skill_id] += 1

    features = {
        "mastery": [
            min(10, max(0, int(float(skills[sid]["mastery_estimate"]) * 10 + 0.5)))
            for sid in skill_ids
        ],
        "evidence": [min(3, int(skills[sid]["evidence_count"])) for sid in skill_ids],
        "lessons": [lessons_by_skill[sid] for sid in skill_ids],
        "exercises": [exercises_by_skill[sid] for sid in skill_ids],
        "attempts_remaining": min(60, max(0, int(observation["attempts_remaining"]))),
        "learning_status": observation["learning_status"],
        "final_assessment": observation["final_assessment"] is not None,
    }
    return json.dumps(features, sort_keys=True, separators=(",", ":"))


class QLearningPolicy:
    """Choose the highest-valued currently eligible action from a trained table."""

    def __init__(
        self,
        q_values: Mapping[str, Mapping[str, float]],
        action_table: dict | None = None,
        reward_config: RewardConfig | None = None,
    ) -> None:
        self._q_values = {
            str(state): {str(action): float(value) for action, value in actions.items()}
            for state, actions in q_values.items()
        }
        if any(not math.isfinite(value) for values in self._q_values.values() for value in values.values()):
            raise ValueError("Q-values must be finite")
        self.action_table = action_table if action_table is not None else build_action_table()
        self.reward_config = reward_config or RewardConfig()

    @property
    def q_values(self) -> dict[str, dict[str, float]]:
        return {state: dict(values) for state, values in self._q_values.items()}

    def __call__(self, observation: dict) -> str:
        eligible = observation.get("eligible_actions", [])
        if not eligible:
            raise ValueError("Cannot recommend an action when none are eligible")
        state_key = observation_state_key(observation, self.action_table)
        values = self._q_values.get(state_key, {})
        return max(eligible, key=lambda action: values.get(action, 0.0))

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": POLICY_SCHEMA_VERSION,
            "algorithm": "tabular_q_learning",
            "reward_config": self.reward_config.to_dict(),
            "action_table": self.action_table,
            "q_values": self._q_values,
        }
        target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path = DEFAULT_POLICY_PATH) -> "QLearningPolicy":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") != POLICY_SCHEMA_VERSION:
            raise ValueError("Unsupported RL policy schema_version")
        if payload.get("algorithm") != "tabular_q_learning":
            raise ValueError("Unsupported RL policy algorithm")
        return cls(
            q_values=payload["q_values"],
            action_table=payload["action_table"],
            reward_config=RewardConfig.from_dict(payload["reward_config"]),
        )


def calculate_reward(
    signals: dict,
    next_observation: dict,
    reward_config: RewardConfig,
) -> float:
    """Calculate reward from simulator-provided, learner-visible feedback."""
    mastery_gain = sum(max(0.0, float(delta)) for delta in signals["mastery_delta"].values())
    score = signals["score"]
    reward = reward_config.mastery_gain * mastery_gain
    if score is not None:
        reward += reward_config.score * float(score)
    if signals["newly_completed"]:
        reward += reward_config.newly_completed
    reward -= reward_config.budget_cost * int(signals["budget_cost"])

    final = next_observation.get("final_assessment")
    if final is not None:
        reward += reward_config.final_pass if final["passed"] else reward_config.final_fail
    return reward


def recommend_next_activity(
    learner_state: dict,
    policy: QLearningPolicy | None = None,
) -> dict | None:
    """Recommend one policy-selected activity, restricted to canonical eligibility."""
    selected_policy = policy or QLearningPolicy.load()
    action_table = selected_policy.action_table
    catalog = build_eligibility_catalog(action_table)
    eligible = get_eligible_activities(
        catalog,
        learner_state,
        PREREQUISITES,
        get_lessons(),
        {},
        exercises=get_exercises(),
    )
    eligible_ids = []
    for item in eligible:
        if item.get("eligibility_mode") != "review" and item["activity_id"] not in eligible_ids:
            eligible_ids.append(item["activity_id"])
    if not eligible_ids:
        return None

    observation = build_observation(
        learner_state,
        eligible_ids,
        step_index=0,
        last_result=None,
        diagnostic_skill_scores=None,
    )
    action_id = selected_policy(observation)
    metadata = action_table[action_id]
    if metadata["action_type"] == "final":
        title = "Final Assessment"
        mastery = None
        label = "final assessment"
    else:
        content = get_lessons() if metadata["action_type"] == "lesson" else get_exercises()
        id_key = "lesson_id" if metadata["action_type"] == "lesson" else "exercise_id"
        content_item = next(
            (item for item in content if item[id_key] == metadata["content_id"]),
            None,
        )
        mastery = learner_state["skills"][metadata["skill_id"]]["mastery"]
        label = "lesson" if metadata["action_type"] == "lesson" else "exercise"
        title = content_item["title"] if content_item else metadata["content_id"]
    return {
        "action_id": action_id,
        "action_type": metadata["action_type"],
        "content_id": metadata["content_id"],
        "skill_id": metadata["skill_id"],
        "title": title,
        "estimated_mastery": float(mastery) if mastery is not None else None,
        "explanation": (
            f"The trained policy selected this eligible {label}."
            if mastery is None
            else (
                f"The trained policy selected this eligible {label} for "
                f"{metadata['skill_id']} (estimated mastery {mastery:.0%})."
            )
        ),
    }
