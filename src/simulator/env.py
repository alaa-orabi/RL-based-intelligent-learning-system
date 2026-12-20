"""Learning environment: episode lifecycle, stepping, stopping (Person 3).

Gymnasium-style interface WITHOUT the gymnasium dependency:

    env = LearningEnv(profile="beginner", seed=7)
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(obs["eligible_actions"][0])

All learning logic is delegated to Person 1 / Person 2 code through
`src.api`: scoring (`score_assessment_by_id`), learner-state updates
(`update_learner_state`), attempt IDs (`generate_attempt_id`) and eligibility
(`get_eligible_activities`, `check_eligibility`). This module only orchestrates.

REWARD: the reward is owned by Person 4 / Person 5 (configurable reward is a
project requirement). `step()` therefore always returns reward 0.0 and puts the
raw ingredients in `info["signals"]`.
"""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256

from src.content.settings import curriculum_settings
from src.api import (
    check_eligibility,
    generate_attempt_id,
    get_eligible_activities,
    get_exercises,
    get_lessons,
    initialize_learner_state,
    score_assessment_by_id,
    update_learner_state,
)
from src.common.constants import (
    DIAGNOSTIC_ASSESSMENT_ID,
    FINAL_ASSESSMENT_ID,
    PREREQUISITES,
    SKILL_IDS,
)
from src.simulator.actions import build_action_table, build_eligibility_catalog
from src.simulator.config import (
    DEFAULT_DYNAMICS,
    DEFAULT_MAX_STEPS,
    FINAL_ACTION_ID,
    DynamicsConfig,
)
from src.simulator.observation import build_observation
from src.simulator.profiles import get_profile
from src.simulator.student import SimulatedStudent
from src.simulator.trajectory import TrajectoryRecorder


class InvalidActionError(ValueError):
    """Raised when an action is unknown or not currently eligible."""


class LearningEnv:
    """Training environment around one simulated learner at a time."""

    def __init__(
        self,
        profile: str = "beginner",
        seed: int = 0,
        max_steps: int = DEFAULT_MAX_STEPS,
        include_question_actions: bool = False,
        dynamics: DynamicsConfig = DEFAULT_DYNAMICS,
        record_trajectory: bool = True,
    ) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")
        if not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        get_profile(profile)  # validate early
        self._default_profile = profile
        self._base_seed = seed
        self._episode_counter = 0
        self._max_steps = max_steps
        self._include_question_actions = include_question_actions
        self._dynamics = dynamics
        self._record_trajectory = record_trajectory
        self._action_table = build_action_table(include_question_actions)
        self._catalog = build_eligibility_catalog(self._action_table)
        self._lessons = get_lessons()
        self._exercises = get_exercises()
        self._state: dict | None = None
        self._student: SimulatedStudent | None = None
        self._recorder: TrajectoryRecorder | None = None
        self._observation: dict | None = None
        self._eligible: list = []
        self._step_index = 0
        self._finished = False
        self._diagnostic_scores: dict | None = None
        self._last_result: dict | None = None
        self._episode_meta: dict = {}

    # ------------------------------------------------------------------ public
    @property
    def action_ids(self) -> list:
        """All action IDs in the (fixed) action space, in a stable order."""
        return list(self._action_table)

    @property
    def action_table(self) -> dict:
        """Public content metadata per action (skill, difficulty, lesson link)."""
        return deepcopy(self._action_table)

    def reset(
        self,
        profile: str | None = None,
        seed: int | None = None,
        true_mastery_override: dict | None = None,
        learner_id: str | None = None,
    ):
        """Start a fresh episode. Returns (observation, info).

        * `seed=None` uses `base_seed + episode_counter`, so a run of many
          resets is reproducible yet every episode has a different learner.
        * An explicit `seed` reproduces exactly that learner and episode.
        * `true_mastery_override` builds a custom learner (e.g. for demos).
        The diagnostic (DIAG001) is taken automatically at the start.
        """
        profile_name = profile if profile is not None else self._default_profile
        profile_obj = get_profile(profile_name)
        if seed is None:
            seed = self._base_seed + self._episode_counter
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")
        self._episode_counter += 1

        self._student = SimulatedStudent(
            profile_obj,
            seed,
            true_mastery_override=true_mastery_override,
            dynamics=self._dynamics,
        )
        identity = sha256(f"{profile_obj.name}:{seed}".encode("ascii")).hexdigest()[:16]
        learner_id = learner_id or f"SIM-{identity}"
        self._state = initialize_learner_state(learner_id)
        self._step_index = 0
        self._finished = False
        self._last_result = None

        diagnostic = self._take_diagnostic()
        self._diagnostic_scores = dict(diagnostic["skill_scores"])
        self._eligible = self._compute_eligible()
        self._observation = self._make_observation()
        self._episode_meta = {
            "episode_id": f"{learner_id}",
            "learner_id": learner_id,
            "profile_name": profile_obj.name,
            "seed": seed,
            "max_steps": self._max_steps,
            "include_question_actions": self._include_question_actions,
            "action_ids": self.action_ids,
            "dynamics": {
                "enabled": self._dynamics.enabled,
                "lesson_gain": self._dynamics.lesson_gain,
                "practice_gain": self._dynamics.practice_gain,
                "slip": self._dynamics.slip,
                "guess_scale": self._dynamics.guess_scale,
            },
        }
        if self._record_trajectory:
            self._recorder = TrajectoryRecorder(
                self._episode_meta, self._observation, diagnostic
            )
            self._recorder.add_hidden_snapshot(
                0, self._student._snapshot_true_mastery()
            )
        info = {
            "episode_id": self._episode_meta["episode_id"],
            "seed": seed,
            "num_actions": len(self._action_table),
        }
        return deepcopy(self._observation), info

    def step(self, action_id: str):
        """Execute one action. Returns (observation, reward, terminated, truncated, info)."""
        if self._state is None:
            raise RuntimeError("Call reset() before step().")
        if self._finished:
            raise RuntimeError("Episode is finished; call reset().")
        if action_id not in self._action_table:
            raise InvalidActionError(f"Unknown action: {action_id}")
        if action_id not in self._eligible:
            raise InvalidActionError(f"Action is not currently eligible: {action_id}")

        meta = self._action_table[action_id]
        before_obs = self._observation
        mastery_before = {s: self._state["skills"][s]["mastery"] for s in SKILL_IDS}
        used_before = int(self._state["learning_attempt_count"])
        completed_before = set(self._state["completed_activities"])
        is_retake = meta["content_id"] in self._state["completed_exercises"]

        kind = meta["action_type"]
        if kind == "lesson":
            attempts = self._run_lesson(meta)
        elif kind in ("exercise", "practice_question"):
            attempts = self._run_practice(meta)
        elif kind in ("challenge", "checkpoint"):
            attempts = self._run_extension(meta)
        else:
            attempts = self._run_final()

        self._step_index += 1
        result = self._summarise(meta, attempts)
        self._last_result = result

        terminated, reason = self._check_termination()
        self._eligible = [] if terminated else self._compute_eligible()
        if not terminated and not self._eligible:
            terminated, reason = True, "no_eligible_actions"
        truncated = (not terminated) and self._step_index >= self._max_steps
        if truncated:
            reason = "max_steps_reached"
        self._finished = terminated or truncated

        next_obs = self._make_observation()
        mastery_after = {s: self._state["skills"][s]["mastery"] for s in SKILL_IDS}
        used_after = int(self._state["learning_attempt_count"])
        completed_after = set(self._state["completed_activities"])
        signals = {
            "score": result["score"],
            "mastery_before": mastery_before,
            "mastery_after": mastery_after,
            "mastery_delta": {
                s: mastery_after[s] - mastery_before[s] for s in SKILL_IDS
            },
            "attempts_used_before": used_before,
            "attempts_used_after": used_after,
            "budget_cost": used_after - used_before,
            "newly_completed": meta["content_id"]
            in (completed_after - completed_before),
            "is_retake": bool(is_retake),
            "prior_visits": before_obs.get("exercise_visits", {}).get(
                meta["content_id"], 0
            ),
        }
        if self._record_trajectory:
            self._recorder.add_step(
                {
                    "step_index": self._step_index - 1,
                    "observation": before_obs,
                    "action_id": action_id,
                    "action_type": kind,
                    "attempts": attempts,
                    "result": result,
                    "signals": signals,
                    "next_observation": next_obs,
                    "terminated": terminated,
                    "truncated": truncated,
                    "termination_reason": reason if self._finished else None,
                }
            )
            self._recorder.add_hidden_snapshot(
                self._step_index, self._student._snapshot_true_mastery()
            )
            if self._finished:
                self._recorder.finish(self._outcome(terminated, truncated, reason))
        self._observation = next_obs
        info = {
            "action_id": action_id,
            "signals": signals,
            "attempts": deepcopy(attempts),
            "termination_reason": reason if self._finished else None,
        }
        return deepcopy(next_obs), 0.0, terminated, truncated, info

    def get_trajectory(self, include_hidden: bool = False) -> dict:
        """Trajectory of the current/last episode (finished or in progress)."""
        if self._recorder is None:
            raise RuntimeError("No episode has been started.")
        return self._recorder.to_dict(include_hidden=include_hidden)

    def offline_learner_record(self):
        """Private research input for aggregate analysis; never passed to a policy."""
        if not self._finished:
            raise ValueError("Finish the episode before cohort analysis")
        return deepcopy(self._state)

    def debug_true_mastery(self) -> dict:
        """UNSAFE: hidden true mastery. For tests and offline analysis only."""
        if self._student is None:
            raise RuntimeError("No episode has been started.")
        return self._student._snapshot_true_mastery()

    # ---------------------------------------------------------------- internals
    def _offline_id(self) -> str:
        # This private, single-owner episode never writes a shared learner file.
        return f"ATT-{self._state['learner_id']}-{len(self._state['attempt_history']) + 1:04d}"

    def _take_diagnostic(self) -> dict:
        answers = self._student.answer_assessment(DIAGNOSTIC_ASSESSMENT_ID)
        result = score_assessment_by_id(DIAGNOSTIC_ASSESSMENT_ID, answers)
        attempt_id = self._offline_id()
        self._state = update_learner_state(
            self._state,
            DIAGNOSTIC_ASSESSMENT_ID,
            attempt_id,
            "diagnostic",
            result,
            DIAGNOSTIC_ASSESSMENT_ID,
            answers,
            _offline_owned=True,
        )
        return {
            "attempt_id": attempt_id,
            "submitted_answers": answers,
            "score": result["normalized_score"],
            "skill_scores": dict(result["skill_scores"]),
        }

    def _compute_eligible(self) -> list:
        eligible = get_eligible_activities(
            self._catalog,
            self._state,
            None,
            self._lessons,
            {},
            exercises=self._exercises,
        )
        ids: list = []
        for item in eligible:
            if item.get("eligibility_mode") == "review":
                continue  # passive review: no state update, not an action
            action_id = item["activity_id"]
            if action_id in self._action_table and action_id not in ids:
                ids.append(action_id)
        return ids

    def _make_observation(self) -> dict:
        return build_observation(
            self._state, self._eligible, self._step_index,
            self._last_result, self._diagnostic_scores,
        )

    def _run_lesson(self, meta: dict) -> list:
        attempt_id = self._offline_id()
        self._state = update_learner_state(
            self._state, meta["lesson_id"], attempt_id, "lesson", _offline_owned=True
        )
        self._student.learn_from_lesson(meta["skill_id"])
        return [
            {
                "attempt_id": attempt_id,
                "activity_id": meta["lesson_id"],
                "assessment_id": None,
                "submitted_answers": None,
                "score": None,
                "skill_scores": {},
                "question_correct": None,
            }
        ]

    def _run_practice(self, meta: dict) -> list:
        """Submit each mapped PRAC question as its own attempt (assumption D1)."""
        exercise_id = meta.get("exercise_id", meta["content_id"])
        attempts: list = []
        for assessment_id in meta["assessment_ids"]:
            descriptor = {
                "activity_id": f"ACT-P-{assessment_id}",
                "activity_type": "practice",
            }
            if not check_eligibility(
                descriptor, self._state, exercises=self._exercises
            ):
                break  # attempt budget exhausted in the middle of an exercise
            answers = self._student.answer_assessment(assessment_id)
            result = score_assessment_by_id(assessment_id, answers)
            attempt_id = self._offline_id()
            self._state = update_learner_state(
                self._state,
                exercise_id,
                attempt_id,
                "practice",
                result,
                assessment_id,
                answers,
                _offline_owned=True,
            )
            self._student.learn_from_practice(meta["skill_id"])
            attempts.append(
                {
                    "attempt_id": attempt_id,
                    "activity_id": exercise_id,
                    "assessment_id": assessment_id,
                    "submitted_answers": answers,
                    "score": result["normalized_score"],
                    "skill_scores": dict(result["skill_scores"]),
                    "question_correct": {
                        q["question_id"]: q["correct"]
                        for q in result["question_results"]
                    },
                }
            )
        return attempts

    def _run_extension(self, meta):
        aid = meta["content_id"]
        answers = self._student.answer_assessment(aid)
        result = score_assessment_by_id(aid, answers)
        attempt_id = self._offline_id()
        self._state = update_learner_state(
            self._state,
            aid,
            attempt_id,
            meta["action_type"],
            result,
            aid,
            answers,
            _offline_owned=True,
        )
        if meta["action_type"] == "challenge":
            self._student.learn_from_practice(meta["skill_id"])
        return [
            dict(
                attempt_id=attempt_id,
                activity_id=aid,
                assessment_id=aid,
                submitted_answers=answers,
                score=result["score"],
                skill_scores=dict(result["skill_scores"]),
                question_correct={
                    q["question_id"]: q["correct"] for q in result["question_results"]
                },
            )
        ]

    def _run_final(self) -> list:
        terminated = self._state.get("learning_status") == "terminated"
        answers = self._student.answer_assessment(FINAL_ASSESSMENT_ID)
        result = score_assessment_by_id(FINAL_ASSESSMENT_ID, answers)
        result["assessment_mode"] = (
            "exit_evaluation" if terminated else "official_final"
        )
        attempt_id = self._offline_id()
        self._state = update_learner_state(
            self._state,
            FINAL_ASSESSMENT_ID,
            attempt_id,
            "final",
            result,
            FINAL_ASSESSMENT_ID,
            answers,
            _offline_owned=True,
        )
        # Final feedback is aggregate-only (contract section 15): no per-question flags.
        return [
            {
                "attempt_id": attempt_id,
                "activity_id": FINAL_ASSESSMENT_ID,
                "assessment_id": FINAL_ASSESSMENT_ID,
                "submitted_answers": answers,
                "score": result["normalized_score"],
                "skill_scores": dict(result["skill_scores"]),
                "question_correct": None,
            }
        ]

    def _summarise(self, meta: dict, attempts: list) -> dict:
        kind = meta["action_type"]
        scores = [a["score"] for a in attempts if a["score"] is not None]
        skill_scores: dict = {}
        for attempt in attempts:
            for skill_id, value in attempt["skill_scores"].items():
                skill_scores.setdefault(skill_id, []).append(value)
        final = self._state.get("final_assessment") if kind == "final" else None
        return {
            "action_id": meta["action_id"],
            "action_type": kind,
            "score": (sum(scores) / len(scores)) if scores else None,
            "skill_scores": {k: sum(v) / len(v) for k, v in skill_scores.items()},
            "questions_attempted": len(attempts) if kind != "lesson" else 0,
            "passed": final["passed"] if final else None,
            "assessment_mode": final["mode"] if final else None,
        }

    def _check_termination(self):
        final = self._state.get("final_assessment")
        if final:
            if final["mode"] == "exit_evaluation":
                return True, "exit_evaluation_completed"
            if final["course_completed"]:
                return True, "course_completed"
            return True, "final_failed"
        return False, None

    def _outcome(self, terminated: bool, truncated: bool, reason: str | None) -> dict:
        final = self._state.get("final_assessment")
        return {
            "terminated": terminated,
            "truncated": truncated,
            "termination_reason": reason,
            "num_steps": self._step_index,
            "attempts_used": int(self._state["learning_attempt_count"]),
            "course_completed": bool(self._state["course_completed"]),
            "final_assessment": (
                {"score": final["score"], "percentage": final["percentage"],
                 "passed": final["passed"], "mode": final["mode"]} if final else None
            ),
            "final_mastery_estimates": {
                s: self._state["skills"][s]["mastery"] for s in SKILL_IDS
            },
        }


def run_episode(env: LearningEnv, policy, profile: str | None = None, seed: int | None = None) -> dict:
    """Run one full episode with `policy(observation) -> action_id`; return its trajectory."""
    observation, _ = env.reset(profile=profile, seed=seed)
    done = False
    while not done:
        action_id = policy(observation)
        observation, _, terminated, truncated, _ = env.step(action_id)
        done = terminated or truncated
    return env.get_trajectory()
