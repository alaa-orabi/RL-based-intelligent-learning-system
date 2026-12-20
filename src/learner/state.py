"""Learner-state transitions for contract v1.3.0.

State updates are immutable: a new dictionary is returned and the caller's
input is never changed. Student code is never executed here.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import math
from numbers import Real
import re
from uuid import uuid4
from typing import Any

from src.common.constants import (
    LESSON_IDS,
    ALLOW_DIAGNOSTIC_RETAKE,
    ALLOW_FINAL_RETAKE,
    ALLOW_LESSON_REVIEWS,
    ALLOW_PRACTICE_RETAKES,
    CURRICULUM_ID,
    FINAL_PASS_THRESHOLD,
    FINAL_ASSESSMENT_ID,
    MAX_LEARNING_ACTIVITY_ATTEMPTS,
    SCHEMA_VERSION,
    SKILL_IDS,
)
from src.common.schemas import DuplicateActivityError, DuplicateAttemptError
from src.content.enrichment import extension_index
from src.content.content_bank import get_exercises
from src.learner.eligibility import check_eligibility, final_unlock_requirements_met
from src.learner.mastery import initialize_skill_state, update_mastery

_ATTEMPT_RE = re.compile(r"^ATT-(?P<learner>.+)-(?P<sequence>\d{4,})$")
_LESSON_RE = re.compile(r"^LES\d{3}$")
_EXERCISE_RE = re.compile(r"^EX\d{3}$")
_PRACTICE_RE = re.compile(r"^PRAC\d{3}$")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _validate_nonempty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _require_bounded_number(
    value: Any, name: str, low: float, high: float
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be numeric")
    numeric = float(value)
    if not math.isfinite(numeric) or not low <= numeric <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return numeric


def _validate_activity_result(
    activity_type: str,
    activity_id: str,
    canonical_activity_id: str,
    normalized_assessment_id: str | None,
    parent_exercise: dict | None,
    activity_result: dict | None,
    learning_status: str,
) -> tuple[dict | None, float | None, float | None, bool | None, str]:
    """Validate activity_result strictly before any state mutation."""
    result = activity_result or {}
    skill_scores = result.get("skill_scores")

    if activity_type in {"practice", "diagnostic", "final", "challenge", "checkpoint"}:
        if not isinstance(skill_scores, dict) or not skill_scores:
            raise ValueError("Scored activities require activity_result.skill_scores")
    elif skill_scores is not None and not isinstance(skill_scores, dict):
        raise TypeError("activity_result.skill_scores must be a dictionary")

    if skill_scores:
        if activity_type == "practice" and set(skill_scores) != {
            parent_exercise["skill_id"]
        }:
            raise ValueError(
                "Practice activity skill_scores must contain only its associated skill"
            )
        if activity_type == "lesson":
            from src.content.content_bank import get_lessons

            lesson = next(
                item for item in get_lessons() if item["lesson_id"] == activity_id
            )
            if not set(skill_scores).issubset({lesson["skill_id"]}):
                raise ValueError("Lesson activity may update only its associated skill")
        if activity_type in {"diagnostic", "final"}:
            if set(skill_scores) != set(SKILL_IDS):
                raise ValueError(
                    f"{activity_type.title()} result must include scores for all curriculum skills"
                )
        for skill_id, score in skill_scores.items():
            if skill_id not in SKILL_IDS:
                raise ValueError(f"Unknown skill in skill_scores: {skill_id}")
            _require_bounded_number(score, f"skill_scores[{skill_id}]", 0.0, 1.0)

    # Validate assessment_id embedded in activity_result when present.
    if "assessment_id" in result and result["assessment_id"] is not None:
        embedded_aid = result["assessment_id"]
        if not isinstance(embedded_aid, str):
            raise ValueError("activity_result.assessment_id must be a string or None")
        if activity_type == "lesson":
            raise ValueError("Lesson activity_result must not specify an assessment_id")
        if activity_type == "diagnostic" and embedded_aid != "DIAG001":
            raise ValueError(
                f"Invalid diagnostic assessment_id in activity_result: {embedded_aid}"
            )
        if activity_type == "final" and embedded_aid != FINAL_ASSESSMENT_ID:
            raise ValueError(
                f"Invalid final assessment_id in activity_result: {embedded_aid}"
            )
        if activity_type == "practice":
            expected_aid = normalized_assessment_id or canonical_activity_id
            if embedded_aid != expected_aid:
                raise ValueError(
                    f"Practice assessment_id mismatch in activity_result: {embedded_aid} != {expected_aid}"
                )

    raw_norm = result.get("normalized_score")
    raw_score = result.get("score")
    numeric_score: float | None = None
    if raw_norm is not None:
        numeric_score = _require_bounded_number(raw_norm, "normalized_score", 0.0, 1.0)
    if raw_score is not None:
        score_val = _require_bounded_number(raw_score, "score", 0.0, 1.0)
        if numeric_score is not None and not math.isclose(
            numeric_score, score_val, rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError("activity_result.score and normalized_score do not match")
        if numeric_score is None:
            numeric_score = score_val

    percentage_val: float | None = None
    if "percentage" in result and result["percentage"] is not None:
        percentage_val = _require_bounded_number(
            result["percentage"], "percentage", 0.0, 100.0
        )
        if numeric_score is not None and not math.isclose(
            percentage_val, numeric_score * 100.0, rel_tol=0.0, abs_tol=1e-3
        ):
            raise ValueError(
                "activity_result.percentage is inconsistent with normalized score"
            )

    passed_flag = result.get("passed")
    mode = result.get("assessment_mode", "official_final")
    if activity_type == "final":
        if numeric_score is None:
            raise ValueError("Final activity_result must include normalized score")
        if not isinstance(passed_flag, bool):
            raise ValueError("Final activity_result must include boolean passed")
        expected_passed = numeric_score >= FINAL_PASS_THRESHOLD
        if passed_flag != expected_passed:
            raise ValueError(
                "Final passed flag is inconsistent with FINAL_PASS_THRESHOLD"
            )
        if mode not in {"official_final", "exit_evaluation"}:
            raise ValueError(f"Unknown final assessment mode: {mode}")
        if learning_status != "terminated" and mode == "exit_evaluation":
            raise ValueError("exit_evaluation is only available to terminated learners")
        if percentage_val is None:
            percentage_val = numeric_score * 100.0
    elif passed_flag is not None and not isinstance(passed_flag, bool):
        raise TypeError("activity_result.passed must be boolean or None")

    return skill_scores, numeric_score, percentage_val, passed_flag, mode


def _validate_attempt_id(learner_id: str, attempt_id: str) -> None:
    attempt_id = _validate_nonempty(attempt_id, "attempt_id")
    match = _ATTEMPT_RE.fullmatch(attempt_id)
    if not match or match.group("learner") != learner_id:
        raise ValueError(
            f"attempt_id must use ATT-{learner_id}-<sequence> format"
        )


from functools import lru_cache


@lru_cache(maxsize=1)
def _exercise_index() -> tuple[dict[str, dict], dict[str, dict]]:
    exercises = get_exercises()
    by_id = {item["exercise_id"]: item for item in exercises}
    by_practice = {}
    for exercise in exercises:
        for question_id in exercise.get("question_ids", []):
            number = int(question_id[2:])
            by_practice[f"PRAC{number:03d}"] = exercise
    return by_id, by_practice


def _normalise_practice_ids(activity_id: str, assessment_id: str | None):
    by_exercise, by_practice = _exercise_index()
    if _EXERCISE_RE.fullmatch(activity_id):
        exercise = by_exercise.get(activity_id)
        if exercise is None:
            raise ValueError(f"Unknown activity_id: {activity_id}")
        if assessment_id is not None:
            mapped = by_practice.get(assessment_id)
            if mapped is None or mapped["exercise_id"] != activity_id:
                raise ValueError(
                    f"Assessment {assessment_id} does not belong to exercise {activity_id}"
                )
        return exercise, assessment_id
    if _PRACTICE_RE.fullmatch(activity_id):
        exercise = by_practice.get(activity_id)
        if exercise is None:
            raise ValueError(f"Unknown practice activity_id: {activity_id}")
        if assessment_id is not None and assessment_id != activity_id:
            raise ValueError("A PRAC activity_id must match its assessment_id")
        return exercise, activity_id
    raise ValueError(f"Unknown practice activity_id: {activity_id}")


def migrate_state(state):
    """Upgrade the envelope only. Published historical posteriors remain intact."""
    if isinstance(state, dict) and state.get("schema_version") == "1.2.0":
        state = {**state, "schema_version": SCHEMA_VERSION}
        if "persistence" in state:
            state["persistence"] = {
                **state["persistence"],
                "schema_version": SCHEMA_VERSION,
            }
    return state


def _validate_state(state: dict) -> None:
    if not isinstance(state, dict):
        raise TypeError("learner_state must be a dictionary")
    if state.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {state.get('schema_version')}")
    for field in ("learner_id", "curriculum_id", "skills", "completed_lessons",
                  "completed_activities", "attempt_history"):
        if field not in state:
            raise ValueError(f"Learner state is missing field: {field}")
    if not isinstance(state["skills"], dict):
        raise TypeError("learner_state.skills must be a dictionary")
    for skill_id in SKILL_IDS:
        if skill_id not in state["skills"]:
            raise ValueError(f"Learner state is missing skill: {skill_id}")
    for field in ("completed_lessons", "completed_activities", "attempt_history"):
        if not isinstance(state[field], list):
            raise TypeError(f"learner_state.{field} must be a list")
    for field in ("completed_exercises", "completed_practice_assessments", "activity_history", "submission_records"):
        if field in state and not isinstance(state[field], list):
            raise TypeError(f"learner_state.{field} must be a list")
    if "assessment_attempts" in state and not isinstance(state["assessment_attempts"], dict):
        raise TypeError("learner_state.assessment_attempts must be a dictionary")
    count = state.get("learning_attempt_count", 0)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("learning_attempt_count must be a non-negative integer")


def _final_unlock_requirements_met(state: dict) -> bool:
    """Delegate final-unlock checks to the canonical eligibility engine."""
    return final_unlock_requirements_met(state)


def _all_lesson_ids() -> tuple[str, ...]:
    from src.common.constants import LESSON_IDS
    return LESSON_IDS


def final_completed(state: dict) -> bool:
    """The guided path ends after either kind of final assessment has been recorded."""
    return state.get("final_assessment") is not None


def initialize_learner_state(
    learner_id: str,
    curriculum_id: str = CURRICULUM_ID,
    skill_ids: list[str] | None = None,
) -> dict:
    """Create a fresh learner state with no demonstrated mastery."""
    learner_id = _validate_nonempty(learner_id, "learner_id")
    curriculum_id = _validate_nonempty(curriculum_id, "curriculum_id")
    if skill_ids is None:
        skill_ids = list(SKILL_IDS)
    if not isinstance(skill_ids, list) or not skill_ids:
        raise ValueError("skill_ids must be a non-empty list")
    if any(not isinstance(skill, str) or not skill.strip() for skill in skill_ids):
        raise ValueError("Every skill_id must be a non-empty string")
    if len(set(skill_ids)) != len(skill_ids):
        raise ValueError("skill_ids must be unique")
    if set(skill_ids) != set(SKILL_IDS):
        raise ValueError(f"skill_ids must contain the curriculum skills: {', '.join(SKILL_IDS)}")
    skill_ids = list(SKILL_IDS)

    return {
        "schema_version": SCHEMA_VERSION,
        "learner_id": learner_id,
        "curriculum_id": curriculum_id,
        "skills": {skill: initialize_skill_state() for skill in skill_ids},
        "completed_lessons": [],
        "completed_exercises": [],
        "completed_practice_assessments": [],
        "completed_activities": [],
        "activity_history": [],
        "attempt_history": [],
        "assessment_attempts": {},
        "submission_records": [],
        "learning_attempt_count": 0,
        "learning_status": "active",
        "termination_reason": None,
        "terminated_at": None,
        "final_assessment": None,
        "course_completed": False,
        "last_activity_at": None,
    }


def generate_attempt_id(learner_state: dict) -> str:
    """Allocate an independent UUID4, encoded as decimal for legacy ID readers."""
    learner_state = migrate_state(learner_state)
    _validate_state(learner_state)
    return f"ATT-{learner_state['learner_id']}-{uuid4().int}"


def update_learner_state(
    learner_state: dict,
    activity_id: str,
    attempt_id: str,
    activity_type: str,
    activity_result: dict | None = None,
    assessment_id: str | None = None,
    submitted_answers: dict | None = None,
    *,
    _offline_owned: bool = False,
) -> dict:
    """Apply one submitted activity attempt and return a new learner state.

    ``exercise`` is accepted as a deprecated alias for ``practice``. For a
    practice question, use its parent EXxxx as activity_id and PRACxxx as
    assessment_id; PRACxxx may also be supplied as activity_id for legacy
    callers. The exercise is counted once after all its mapped PRAC items are
    complete; each submitted attempt is recorded separately.
    """
    learner_state = migrate_state(learner_state)
    _validate_state(learner_state)
    learner_id = learner_state["learner_id"]
    activity_id = _validate_nonempty(activity_id, "activity_id")
    attempt_id = _validate_nonempty(attempt_id, "attempt_id")
    _validate_attempt_id(learner_id, attempt_id)

    if activity_type == "exercise":
        activity_type = "practice"
    if activity_type not in {
        "lesson",
        "practice",
        "diagnostic",
        "final",
        "challenge",
        "checkpoint",
    }:
        raise ValueError(f"Unknown activity_type: {activity_type}")

    existing_attempts = {
        item.get("attempt_id") for item in learner_state["attempt_history"]
    }
    if attempt_id in existing_attempts:
        raise DuplicateAttemptError(attempt_id)

    if submitted_answers is not None and not isinstance(submitted_answers, dict):
        raise TypeError("submitted_answers must be a dictionary or None")
    if activity_result is not None and not isinstance(activity_result, dict):
        raise TypeError("activity_result must be a dictionary or None")

    if final_completed(learner_state) and activity_type != "final":
        raise ValueError("The learning path ended with the recorded final assessment")
    current_attempt_count = int(learner_state.get("learning_attempt_count", 0))
    if current_attempt_count >= MAX_LEARNING_ACTIVITY_ATTEMPTS and activity_type in {
        "lesson",
        "practice",
        "challenge",
        "checkpoint",
    }:
        if _final_unlock_requirements_met(learner_state):
            raise ValueError(
                "Activity budget exhausted; the unlocked final assessment is available"
            )
        raise ValueError(
            "Learning activity budget exhausted; no further learning activities are available"
        )

    if activity_type == "final":
        normalized_assessment_id = assessment_id or FINAL_ASSESSMENT_ID
        if activity_id not in {FINAL_ASSESSMENT_ID, normalized_assessment_id}:
            raise ValueError("Final activity_id must be FINAL001")
        if normalized_assessment_id != FINAL_ASSESSMENT_ID:
            raise ValueError("Final assessment_id must be FINAL001")
    else:
        normalized_assessment_id = assessment_id

    if learner_state.get("learning_status", "active") == "terminated":
        if activity_type != "final":
            raise ValueError(
                "Learning is terminated; only the exit evaluation is available"
            )
        if (
            learner_state.get("assessment_attempts", {}).get(FINAL_ASSESSMENT_ID)
            or learner_state.get("final_assessment")
            or FINAL_ASSESSMENT_ID in learner_state.get("completed_activities", [])
        ) and not ALLOW_FINAL_RETAKE:
            raise DuplicateActivityError(FINAL_ASSESSMENT_ID)
        if (
            activity_result is None
            or activity_result.get("assessment_mode") != "exit_evaluation"
        ):
            raise ValueError(
                "Learning is terminated; only the exit evaluation is available"
            )

    if _offline_owned:
        # Only the simulator owns this snapshot; historical entries are append-only.
        new_state = {
            k: (list(v) if isinstance(v, list) else v) for k, v in learner_state.items()
        }
        new_state["skills"] = dict(learner_state["skills"])
        new_state["assessment_attempts"] = {
            k: list(v) for k, v in learner_state["assessment_attempts"].items()
        }
    else:
        new_state = deepcopy(learner_state)
    timestamp = _now()
    parent_exercise = None
    canonical_activity_id = activity_id
    counted_for_budget = False
    activity_completed_now = False

    if activity_type == "lesson":
        if assessment_id is not None:
            raise ValueError("assessment_id must not be supplied for a lesson")

        if activity_id not in LESSON_IDS:
            raise ValueError(f"Unknown lesson activity_id: {activity_id}")

        # A completed lesson can be reviewed passively,
        # but cannot be submitted again as a new completion.
        if activity_id in new_state["completed_lessons"]:
            raise DuplicateActivityError(activity_id)

        if not check_eligibility(
            {"activity_id": activity_id, "activity_type": "lesson"}, new_state
        ):
            raise ValueError(f"Prerequisites not met for lesson {activity_id}")

        new_state["completed_lessons"].append(activity_id)

        canonical_activity_id = activity_id
        activity_completed_now = True
        counted_for_budget = True

    elif activity_type in ("challenge", "checkpoint"):
        if assessment_id not in (None, activity_id) or not check_eligibility(
            {"activity_id": activity_id, "activity_type": activity_type}, new_state
        ):
            raise ValueError("Extension activity is not eligible")
        form = extension_index()[activity_id]
        if (
            set((activity_result or {}).get("skill_scores", {})) != {form["skill_id"]}
            or (activity_result or {}).get("assessment_id", activity_id) != activity_id
        ):
            raise ValueError("Extension result must match the assigned form")
        normalized_assessment_id = activity_id
        counted_for_budget = True
        activity_completed_now = True
        new_state["completed_activities"].append(activity_id)
    elif activity_type == "practice":
        parent_exercise, normalized_assessment_id = _normalise_practice_ids(
            activity_id, assessment_id
        )
        canonical_activity_id = parent_exercise["exercise_id"]
        lesson_id = parent_exercise["lesson_id"]
        if lesson_id not in new_state["completed_lessons"]:
            raise ValueError(
                f"Practice is unavailable until associated lesson {lesson_id} is completed"
            )
        if (
            not ALLOW_PRACTICE_RETAKES
            and canonical_activity_id in new_state["completed_exercises"]
        ):
            raise DuplicateActivityError(canonical_activity_id)
        if normalized_assessment_id is not None:
            if not _PRACTICE_RE.fullmatch(normalized_assessment_id):
                raise ValueError(
                    f"Unknown practice assessment_id: {normalized_assessment_id}"
                )
            prior = new_state.get("assessment_attempts", {}).get(
                normalized_assessment_id, []
            )
            already_completed = normalized_assessment_id in new_state.get(
                "completed_practice_assessments", []
            )
            if (prior or already_completed) and not ALLOW_PRACTICE_RETAKES:
                raise DuplicateActivityError(normalized_assessment_id)
        counted_for_budget = True

    elif activity_type == "diagnostic":
        if new_state.get("onboarding") == "default":
            raise ValueError("The default baseline was selected")
        normalized_assessment_id = normalized_assessment_id or "DIAG001"
        if activity_id not in {"DIAG001", normalized_assessment_id}:
            raise ValueError("Diagnostic activity_id must be DIAG001")
        if normalized_assessment_id != "DIAG001":
            raise ValueError("Diagnostic assessment_id must be DIAG001")
        if (
            new_state.get("assessment_attempts", {}).get("DIAG001")
            or "DIAG001" in new_state.get("completed_activities", [])
        ) and not ALLOW_DIAGNOSTIC_RETAKE:
            raise DuplicateActivityError("DIAG001")
        canonical_activity_id = "DIAG001"

    elif activity_type == "final":
        normalized_assessment_id = normalized_assessment_id or FINAL_ASSESSMENT_ID
        if activity_id not in {FINAL_ASSESSMENT_ID, normalized_assessment_id}:
            raise ValueError("Final activity_id must be FINAL001")
        if normalized_assessment_id != FINAL_ASSESSMENT_ID:
            raise ValueError("Final assessment_id must be FINAL001")
        if (
            new_state.get("assessment_attempts", {}).get(FINAL_ASSESSMENT_ID)
            or new_state.get("final_assessment")
            or FINAL_ASSESSMENT_ID in new_state.get("completed_activities", [])
        ) and not ALLOW_FINAL_RETAKE:
            raise DuplicateActivityError(FINAL_ASSESSMENT_ID)
        mode = (activity_result or {}).get("assessment_mode")
        if new_state.get("learning_status") == "terminated":
            if mode != "exit_evaluation":
                raise ValueError("Terminated learners may only take exit_evaluation")
        elif not _final_unlock_requirements_met(new_state):
            raise ValueError("Final assessment is locked")
        canonical_activity_id = FINAL_ASSESSMENT_ID

    skill_scores, numeric_score, percentage_val, passed, mode = (
        _validate_activity_result(
            activity_type=activity_type,
            activity_id=activity_id,
            canonical_activity_id=canonical_activity_id,
            normalized_assessment_id=normalized_assessment_id,
            parent_exercise=parent_exercise,
            activity_result=activity_result,
            learning_status=new_state.get("learning_status", "active"),
        )
    )

    if activity_type == "diagnostic" and (activity_result or {}).get(
        "question_results"
    ):
        from src.content.content_bank import get_questions

        expected = {
            q["question_id"]: q["skill_id"] for q in get_questions("diagnostic")
        }
        items = activity_result["question_results"]
        if (
            len(items) != len(expected)
            or {i["question_id"]: i["skill_id"] for i in items} != expected
        ):
            raise ValueError(
                "Diagnostic evidence must match the complete diagnostic form"
            )
        for item in items:
            sid = item["skill_id"]
            new_state["skills"][sid] = update_mastery(
                new_state["skills"][sid], item["score"]
            )
    elif activity_type in ("challenge", "checkpoint"):
        # Each of the two distinct scored items is one Bernoulli observation.
        items = activity_result.get("question_results", [])
        form = extension_index()[activity_id]
        if len(items) != 2 or {i["question_id"] for i in items} != set(
            form["question_ids"]
        ):
            raise ValueError("Extension requires both scored items")
        sid = form["skill_id"]
        for item in items:
            new_state["skills"][sid] = update_mastery(
                new_state["skills"][sid], item["score"]
            )
    elif skill_scores:
        for skill_id, score in skill_scores.items():
            if skill_id not in new_state["skills"]:
                raise ValueError(f"Learner state is missing skill: {skill_id}")
            new_state["skills"][skill_id] = update_mastery(
                new_state["skills"][skill_id], score
            )

    # Store the assessment-attempt relation before appending the attempt.
    if normalized_assessment_id:
        new_state.setdefault("assessment_attempts", {}).setdefault(
            normalized_assessment_id, []
        ).append(attempt_id)

    if activity_type == "practice":
        if normalized_assessment_id:
            completed_assessments = new_state.setdefault(
                "completed_practice_assessments", []
            )
            if normalized_assessment_id not in completed_assessments:
                completed_assessments.append(normalized_assessment_id)
            # The parent exercise becomes a unique completed activity only
            # after all its mapped practice questions have been submitted.
            all_assessment_ids = [
                f"PRAC{int(qid[2:]):03d}"
                for qid in parent_exercise.get("question_ids", [])
            ]
            if all(item in completed_assessments for item in all_assessment_ids):
                if canonical_activity_id not in new_state.setdefault(
                    "completed_exercises", []
                ):
                    new_state["completed_exercises"].append(canonical_activity_id)
                activity_completed_now = True
        else:
            # Aggregate exercise submission (already scored as one activity).
            if canonical_activity_id not in new_state.setdefault(
                "completed_exercises", []
            ):
                new_state["completed_exercises"].append(canonical_activity_id)
            activity_completed_now = True
        if (
            activity_completed_now
            and canonical_activity_id not in new_state["completed_activities"]
        ):
            new_state["completed_activities"].append(canonical_activity_id)

    elif activity_type == "diagnostic":
        if canonical_activity_id not in new_state["completed_activities"]:
            new_state["completed_activities"].append(canonical_activity_id)
        activity_completed_now = True

    elif activity_type == "final":
        new_state["final_assessment"] = {
            "assessment_id": FINAL_ASSESSMENT_ID,
            "score": numeric_score,
            "percentage": percentage_val,
            "passed": passed,
            "threshold": FINAL_PASS_THRESHOLD,
            "mode": mode,
            "course_completed": bool(passed and mode == "official_final"),
        }
        new_state["course_completed"] = bool(passed and mode == "official_final")
        if canonical_activity_id not in new_state["completed_activities"]:
            new_state["completed_activities"].append(canonical_activity_id)
        activity_completed_now = True

    if activity_type == "lesson":
        if canonical_activity_id not in new_state["completed_activities"]:
            new_state["completed_activities"].append(canonical_activity_id)

    # A first completion is recorded once; attempt_history records every
    # submission, including legitimate practice retakes.
    if activity_completed_now and canonical_activity_id not in {
        item.get("activity_id") for item in new_state["activity_history"]
    }:
        new_state["activity_history"].append(
            {
                "activity_id": canonical_activity_id,
                "activity_type": activity_type,
                "assessment_id": normalized_assessment_id,
                "completion_attempt_id": attempt_id,
                "completed_at": timestamp,
            }
        )

    from src.learner.privacy import engagement_flag, bounded_answers

    flag = engagement_flag(submitted_answers)
    submitted_answers = bounded_answers(submitted_answers)
    attempt_record = {
        "attempt_id": attempt_id,
        "activity_id": canonical_activity_id,
        "activity_type": activity_type,
        "assessment_id": normalized_assessment_id,
        "learner_id": learner_id,
        "status": "submitted",
        "submitted_answers": deepcopy(submitted_answers)
        if submitted_answers is not None
        else None,
        "skill_scores": deepcopy(skill_scores) if skill_scores else {},
        "created_at": timestamp,
    }
    if flag:
        attempt_record["engagement_flag"] = flag
    attempt_record["mastery_after"] = {
        s: v["mastery"] if v["has_evidence"] else None
        for s, v in new_state["skills"].items()
    }
    new_state["attempt_history"].append(attempt_record)

    if counted_for_budget:
        new_state["learning_attempt_count"] = (
            int(new_state.get("learning_attempt_count", 0)) + 1
        )

    # A submission record is not eligible for feedback until save_learner_state
    # persists it and load_learner_state returns persisted=True.
    if normalized_assessment_id and submitted_answers is not None:
        new_state.setdefault("submission_records", []).append(
            {
                "attempt_id": attempt_id,
                "learner_id": learner_id,
                "assessment_id": normalized_assessment_id,
                "assessment_type": activity_type,
                "status": "submitted",
                "answers": deepcopy(submitted_answers),
                "persisted": False,
                "activity_result": deepcopy(activity_result or {}),
                "created_at": timestamp,
            }
        )

    new_state["last_activity_at"] = timestamp

    # Terminate only after the budget is exhausted AND normal final unlock is
    # still unavailable. A learner who has unlocked the final keeps access.
    if (
        new_state["learning_attempt_count"] >= MAX_LEARNING_ACTIVITY_ATTEMPTS
        and not _final_unlock_requirements_met(new_state)
        and new_state.get("learning_status") != "terminated"
    ):
        new_state["learning_status"] = "terminated"
        new_state["termination_reason"] = "activity_budget_exhausted"
        new_state["terminated_at"] = timestamp

    return new_state
