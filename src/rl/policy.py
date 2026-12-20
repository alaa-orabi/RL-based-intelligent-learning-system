"""Tabular Q-learning policy and safe application recommendation adapter."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping, Sequence

from src.content.settings import curriculum_settings
from src.api import get_eligible_activities, get_exercises, get_lessons
from src.common.constants import (
    MASTERY_THRESHOLD_DEVELOPING,
    MASTERY_THRESHOLD_PROFICIENT,
    MASTERY_THRESHOLD_WEAK,
    PREREQUISITES,
)
from src.learner.state import final_completed
from src.rl.adaptive import candidate_actions, fit_priority, preference_priority
from src.rl.config import RewardConfig
from src.simulator.actions import build_action_table, build_eligibility_catalog
from src.simulator.config import FINAL_ACTION_ID
from src.simulator.observation import build_observation

POLICY_SCHEMA_VERSION = "1.3.0"
SUPPORTED_POLICY_SCHEMA_VERSIONS = frozenset({"1.0.0", "1.1.0", POLICY_SCHEMA_VERSION})
DEFAULT_POLICY_PATH = (
    Path(__file__).resolve().parents[2] / "outputs" / "main_policy.json"
)


def _mastery_bin(mastery_estimate: float) -> int:
    """Bucket mastery using canonical curriculum thresholds."""
    if mastery_estimate < MASTERY_THRESHOLD_WEAK:
        return 0
    if mastery_estimate < MASTERY_THRESHOLD_DEVELOPING:
        return 1
    if mastery_estimate < MASTERY_THRESHOLD_PROFICIENT:
        return 2
    return 3


def _budget_bucket(attempts_remaining: int) -> int:
    """Coarse budget bucket so every step does not create a brand-new state."""
    if attempts_remaining <= 0:
        return 0
    if attempts_remaining <= 10:
        return 1
    if attempts_remaining <= 25:
        return 2
    return 3


def observation_state_key(
    observation: dict, action_table: dict, mode: str = "full"
) -> str:
    """Aggregate public learner observations into a compact tabular state."""
    skills = observation["skills"]
    skill_ids = list(skills)
    completed_lessons = set(observation["completed_lessons"])
    completed_exercises = set(observation["completed_exercises"])
    lessons_remaining = {skill_id: 0 for skill_id in skill_ids}
    exercises_completed = {skill_id: 0 for skill_id in skill_ids}
    for action in action_table.values():
        skill_id = action["skill_id"]
        if skill_id not in skill_ids:
            continue
        if (
            action["action_type"] == "lesson"
            and action["content_id"] not in completed_lessons
        ):
            lessons_remaining[skill_id] += 1
        elif (
            action["action_type"] == "exercise"
            and action["content_id"] in completed_exercises
        ):
            exercises_completed[skill_id] += 1

    features = {
        "m": [
            _mastery_bin(float(skills[sid]["mastery_estimate"])) for sid in skill_ids
        ],
        "ll": [min(1, lessons_remaining[sid]) for sid in skill_ids],
        "ex": [min(2, exercises_completed[sid]) for sid in skill_ids],
        "b": _budget_bucket(int(observation["attempts_remaining"])),
        "fin": FINAL_ACTION_ID in observation.get("eligible_actions", ()),
    }
    if mode == "full":
        features["rep"] = min(
            3, max(observation.get("exercise_visits", {}).values(), default=0)
        )
        features["ev"] = [min(2, skills[s]["evidence_count"] // 4) for s in skill_ids]
    return json.dumps(features, sort_keys=True, separators=(",", ":"))


def _tie_break_priority(action_id: str, observation: dict, action_table: dict) -> int:
    """On exact Q-value ties, prefer uncompleted activities and final over retakes."""
    meta = action_table.get(action_id)
    if meta is None:
        return 0
    kind = meta["action_type"]
    if kind == "final":
        return 2
    if kind == "lesson":
        return 3 if meta["content_id"] not in observation["completed_lessons"] else 0
    if kind == "exercise":
        return 2 if meta["content_id"] not in observation["completed_exercises"] else 0
    return 1


class QLearningPolicy:
    """Choose the highest-valued currently eligible action from a trained table."""

    def __init__(
        self,
        q_values: Mapping[str, Mapping[str, float]],
        action_table: dict | None = None,
        reward_config: RewardConfig | None = None,
        training_metadata: Mapping | None = None,
        feature_mode: str = "full",
    ) -> None:
        self.feature_mode = feature_mode
        self._q_values = {
            str(state): {str(action): float(value) for action, value in actions.items()}
            for state, actions in q_values.items()
        }
        if any(
            not math.isfinite(value)
            for values in self._q_values.values()
            for value in values.values()
        ):
            raise ValueError("Q-values must be finite")
        self.action_table = (
            action_table if action_table is not None else build_action_table()
        )
        self.reward_config = reward_config or RewardConfig()
        self._training_metadata = dict(training_metadata or {})

    @property
    def q_values(self) -> dict[str, dict[str, float]]:
        return {state: dict(values) for state, values in self._q_values.items()}

    @property
    def training_metadata(self) -> dict:
        """Reproducibility details captured when this policy was trained."""
        return dict(self._training_metadata)

    def set_training_metadata(self, metadata: Mapping) -> None:
        """Attach JSON-safe training details before saving a policy artifact."""
        if not isinstance(metadata, Mapping):
            raise TypeError("training metadata must be a mapping")
        try:
            json.dumps(metadata)
        except (TypeError, ValueError) as exc:
            raise ValueError("training metadata must be JSON-serializable") from exc
        self._training_metadata = dict(metadata)

    def __call__(self, observation: dict) -> str:
        eligible = observation.get("eligible_actions", [])
        if not eligible:
            raise ValueError("Cannot recommend an action when none are eligible")
        eligible = candidate_actions(observation, self.action_table, self.feature_mode)
        state_key = observation_state_key(
            observation,
            self.action_table,
            "full" if self.feature_mode == "no_difficulty" else self.feature_mode,
        )
        values = self._q_values.get(state_key, {})
        return max(
            eligible,
            key=lambda action: (
                values.get(action, 0.0),
                preference_priority(observation, self.action_table[action]),
                _tie_break_priority(action, observation, self.action_table),
                fit_priority(action, observation, self.action_table)
                if self.feature_mode == "full"
                else 0,
            ),
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": POLICY_SCHEMA_VERSION,
            "algorithm": "tabular_q_learning",
            "feature_mode": self.feature_mode,
            "reward_config": self.reward_config.to_dict(),
            "action_table": self.action_table,
            "q_values": self._q_values,
            "training_metadata": self._training_metadata,
        }
        target.write_text(
            json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
        )
        return target

    @classmethod
    def load(cls, path: str | Path = DEFAULT_POLICY_PATH) -> "QLearningPolicy":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") not in SUPPORTED_POLICY_SCHEMA_VERSIONS:
            raise ValueError("Unsupported RL policy schema_version")
        if payload.get("algorithm") != "tabular_q_learning":
            raise ValueError("Unsupported RL policy algorithm")
        stored = payload["action_table"]
        canonical = build_action_table(any(a.startswith("ACT-P-") for a in stored))
        # JSON serialization sorts keys. Restore the simulator's stable catalogue
        # order so equal-value actions break ties identically in the app.
        table = {
            a: {**meta, **stored[a]} for a, meta in canonical.items() if a in stored
        }
        if set(table) != set(stored):
            raise ValueError("Unrecognised action in policy")
        return cls(
            q_values=payload["q_values"],
            action_table=table,
            reward_config=RewardConfig.from_dict(payload["reward_config"]),
            training_metadata=payload.get("training_metadata", {}),
            feature_mode=payload.get("feature_mode", "legacy"),
        )


def load_policy_safely(
    path: str | Path = DEFAULT_POLICY_PATH,
) -> tuple[QLearningPolicy | None, str | None]:
    """Load a policy for the application without letting a bad artifact break the UI."""
    try:
        return QLearningPolicy.load(path), None
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return None, str(exc)


def _normalise_goal_skill_ids(goal_skill_ids: Sequence[str] | None) -> set[str]:
    if goal_skill_ids is None:
        return set()
    if isinstance(goal_skill_ids, str):
        raise TypeError("goal_skill_ids must be a sequence of skill IDs, not a string")
    valid_ids = set(PREREQUISITES)
    goal_ids = set(goal_skill_ids)
    invalid_ids = goal_ids - valid_ids
    if invalid_ids:
        raise ValueError(f"Unknown goal skill IDs: {sorted(invalid_ids)}")
    return goal_ids


def calculate_reward(
    signals: dict,
    next_observation: dict,
    reward_config: RewardConfig,
) -> float:
    """Calculate reward from simulator-provided, learner-visible feedback."""
    mastery_delta = sum(float(delta) for delta in signals["mastery_delta"].values())
    score = signals["score"]
    reward = reward_config.mastery_gain * mastery_delta
    if score is not None and not signals.get("is_retake", False):
        reward += reward_config.score * float(score)
    if signals["newly_completed"]:
        reward += reward_config.newly_completed
    reward -= reward_config.repetition * min(4, int(signals.get("prior_visits", 0)))
    reward -= reward_config.budget_cost * int(signals["budget_cost"])

    final = next_observation.get("final_assessment")
    if final is not None:
        if final.get("mode", "official_final") == "official_final" and final["passed"]:
            reward += reward_config.final_pass
        else:
            reward += reward_config.final_fail
    return reward


def recommend_next_activity(
    learner_state: dict,
    policy: QLearningPolicy | None = None,
    goal_skill_ids: Sequence[str] | None = None,
) -> dict | None:
    """Recommend one eligible activity, optionally prioritising selected goal skills.

    Goals act as an application-level preference filter.  They never bypass
    prerequisite or attempt-budget eligibility, and callers may omit them for
    the default curriculum-wide recommendation.
    """
    if final_completed(learner_state):
        return None
    selected_policy = policy or QLearningPolicy.load()
    action_table = selected_policy.action_table
    catalog = build_eligibility_catalog(action_table)
    eligible = get_eligible_activities(
        catalog,
        learner_state,
        None,
        get_lessons(),
        {},
        exercises=get_exercises(),
    )
    eligible_ids = []
    for item in eligible:
        if (
            item.get("eligibility_mode") != "review"
            and item["activity_id"] not in eligible_ids
        ):
            eligible_ids.append(item["activity_id"])
    if not eligible_ids:
        return None

    from src.learner.oversight import apply_overrides

    eligible_ids, directed, blocked = apply_overrides(
        learner_state, eligible_ids, action_table
    )
    if not eligible_ids:
        return None
    goal_ids = _normalise_goal_skill_ids(goal_skill_ids)
    goal_eligible_ids = [
        action_id
        for action_id in eligible_ids
        if action_table[action_id]["skill_id"] in goal_ids
    ]
    if goal_eligible_ids:
        eligible_ids = goal_eligible_ids

    observation = build_observation(
        learner_state,
        eligible_ids,
        step_index=0,
        last_result=None,
        diagnostic_skill_scores=None,
    )
    action_id = selected_policy(observation)
    if action_id not in eligible_ids:
        raise ValueError("Policy returned an ineligible action")
    metadata = action_table[action_id]
    if metadata["action_type"] == "final":
        title = "Final Assessment"
        mastery = None
    else:
        content = (
            get_lessons() if metadata["action_type"] == "lesson" else get_exercises()
        )
        id_key = "lesson_id" if metadata["action_type"] == "lesson" else "exercise_id"
        content_item = next(
            (item for item in content if item[id_key] == metadata["content_id"]),
            None,
        )
        mastery = learner_state["skills"][metadata["skill_id"]]["mastery"]
        title = metadata.get("title") or (
            content_item["title"] if content_item else metadata["content_id"]
        )
    from src.rl.reasons import explain, alternatives

    skill = metadata["skill_id"]
    recent = observation["recent_scores"].get(skill, [])
    review_id = (
        metadata.get("lesson_id")
        if recent
        and recent[-1] < 0.5
        and metadata.get("lesson_id") in learner_state["completed_lessons"]
        and metadata["action_type"] != "challenge"
        else None
    )
    details = explain(
        observation,
        metadata,
        action_table,
        directed or blocked,
        bool(goal_eligible_ids),
        review_id,
    )
    return {
        **details,
        "alternatives": alternatives(observation, action_id, action_table),
        "recommended_by_educator": directed or blocked,
        "action_id": action_id,
        "action_type": metadata["action_type"],
        "content_id": metadata["content_id"],
        "skill_id": skill,
        "title": title,
        "estimated_mastery": float(mastery)
        if mastery is not None and learner_state["skills"][skill]["has_evidence"]
        else None,
    }
