"""Activity eligibility and completion-based final unlock rules."""

from __future__ import annotations
from src.content.enrichment import extension_index, ready_for_extension
from src.content.settings import curriculum_settings
from src.common.constants import LESSON_IDS
from copy import deepcopy
from functools import lru_cache
import re

from src.common.constants import (
    ALLOW_DIAGNOSTIC_RETAKE,
    ALLOW_FINAL_RETAKE,
    ALLOW_LESSON_REVIEWS,
    ALLOW_PRACTICE_RETAKES,
    FINAL_ASSESSMENT_ID,
    FINAL_ASSESSMENT_UNLOCK_MODE,
    MAX_LEARNING_ACTIVITY_ATTEMPTS,
    MINIMUM_PRACTICE_PER_SKILL,
    PREREQUISITES,
    PREREQUISITE_MASTERY_THRESHOLD,
    SKILL_IDS,
)
from src.content.content_bank import get_exercises, get_lessons
from src.learner.mastery import mastery_at_least

_RL_LESSON = re.compile(r"^ACT-L-(LES\d{3})$")
_RL_EXERCISE = re.compile(r"^ACT-E-(EX\d{3})$")
_RL_PRACTICE = re.compile(r"^ACT-P-(PRAC\d{3})$")


def _activity_identity(
    activity: dict,
) -> tuple[str, str, str | None, str | None, str | None]:

    if not isinstance(activity, dict):
        raise TypeError("activity must be a dictionary")

    raw_id = (
        activity.get("activity_id")
        or activity.get("rl_activity_id")
        or activity.get("id")
    )

    activity_type = activity.get("activity_type") or activity.get("type")

    lesson_id = activity.get("lesson_id")
    exercise_id = activity.get("exercise_id")
    assessment_id = activity.get("assessment_id")

    if raw_id is None:
        raw_id = exercise_id or assessment_id or lesson_id

    if not isinstance(raw_id, str):
        raise ValueError(
            "Activity must include activity_id, lesson_id, "
            "exercise_id, or assessment_id"
        )

    if activity_type == "exercise":
        activity_type = "practice"

    # Resolve RL activity IDs.
    match = _RL_LESSON.fullmatch(raw_id)

    if match:
        if activity_type not in (None, "lesson"):
            raise ValueError("Inconsistent RL lesson activity type")

        raw_id = match.group(1)
        activity_type = "lesson"

    match = _RL_EXERCISE.fullmatch(raw_id)

    if match:
        if activity_type not in (None, "practice"):
            raise ValueError("Inconsistent RL exercise activity type")

        raw_id = match.group(1)
        activity_type = "practice"

    match = _RL_PRACTICE.fullmatch(raw_id)

    if match:
        if activity_type not in (None, "practice"):
            raise ValueError("Inconsistent RL practice activity type")

        raw_id = match.group(1)
        activity_type = "practice"

        if assessment_id is not None and assessment_id != raw_id:
            raise ValueError("Inconsistent RL practice assessment ID")

        assessment_id = raw_id

    if raw_id in extension_index():
        form = extension_index()[raw_id]
        if activity_type not in (None, form["activity_type"]) or assessment_id not in (
            None,
            raw_id,
        ):
            raise ValueError("Inconsistent extension assessment")
        return raw_id, form["activity_type"], form["lesson_id"], None, raw_id

    # Infer activity type when omitted.
    if activity_type is None:
        if raw_id.startswith("LES"):
            activity_type = "lesson"

        elif raw_id.startswith(("EX", "PRAC")):
            activity_type = "practice"

        elif raw_id.startswith("DIAG"):
            activity_type = "diagnostic"

        elif raw_id.startswith("FINAL"):
            activity_type = "final"

    if activity_type not in {
        "lesson",
        "practice",
        "diagnostic",
        "final",
    }:
        raise ValueError(f"Unknown activity_type: {activity_type}")

    # Validate lesson identity.
    if activity_type == "lesson":
        lesson_id = lesson_id or raw_id

        if lesson_id not in LESSON_IDS or raw_id != lesson_id:
            raise ValueError(f"Unknown or inconsistent lesson ID: {raw_id}")

        if assessment_id is not None or exercise_id is not None:
            raise ValueError("Lesson cannot include an exercise or assessment ID")

    # Validate practice identity.
    elif activity_type == "practice":
        if raw_id.startswith("EX"):
            if exercise_id is not None and exercise_id != raw_id:
                raise ValueError(f"Inconsistent exercise ID: {raw_id}")

            exercise_id = raw_id

        elif raw_id.startswith("PRAC"):
            if assessment_id is not None and assessment_id != raw_id:
                raise ValueError(f"Inconsistent practice assessment ID: {raw_id}")

            assessment_id = raw_id

        else:
            raise ValueError(f"Unknown practice activity: {raw_id}")

    # Validate diagnostic identity.
    elif activity_type == "diagnostic":
        assessment_id = assessment_id or "DIAG001"

        if raw_id != "DIAG001" or assessment_id != "DIAG001":
            raise ValueError(f"Unknown or inconsistent diagnostic ID: {raw_id}")

    # Validate final identity.
    elif activity_type == "final":
        assessment_id = assessment_id or FINAL_ASSESSMENT_ID

        if raw_id != FINAL_ASSESSMENT_ID or assessment_id != FINAL_ASSESSMENT_ID:
            raise ValueError(f"Unknown or inconsistent final ID: {raw_id}")

    return (
        raw_id,
        activity_type,
        lesson_id,
        exercise_id,
        assessment_id,
    )


# All internal indexes are read-only. The public content API still returns deep copies.
_default_lessons = lru_cache(maxsize=1)(get_lessons)
_default_exercises = lru_cache(maxsize=1)(get_exercises)


def _exercise_indexes(exercises: list[dict] | None = None):
    exercises = exercises if exercises is not None else _default_exercises()
    by_id = {item["exercise_id"]: item for item in exercises}
    by_practice = {}
    for item in exercises:
        for qid in item.get("question_ids", []):
            by_practice[f"PRAC{int(qid[2:]):03d}"] = item
    return by_id, by_practice


def final_unlock_requirements_met(
    state: dict,
    exercises: list[dict] | None = None,
    unlock_rules: dict | None = None,
) -> bool:
    """Return True when completion-based (or configured) final unlock rules are met."""
    return _final_requirements_met(
        state,
        exercises if exercises is not None else _default_exercises(),
        unlock_rules or {},
    )


def _final_requirements_met(
    state: dict,
    exercises: list[dict],
    unlock_rules: dict
) -> bool:

    # Validate actual completed lesson IDs
    required_lessons = unlock_rules.get(
        "required_lessons",
        len(LESSON_IDS)
    )

    valid_completed_lessons = (
        set(state.get("completed_lessons", []))
        & set(LESSON_IDS)
    )

    if len(valid_completed_lessons) < required_lessons:
        return False

    # Validate minimum practice exercises per skill
    minimums = dict(MINIMUM_PRACTICE_PER_SKILL)
    minimums.update(
        unlock_rules.get("minimum_practice_per_skill", {})
    )

    by_id, _ = _exercise_indexes(exercises)

    completed = set(
        state.get("completed_exercises", [])
    )

    completed.update(
        item
        for item in state.get("completed_activities", [])
        if item in by_id
    )

    for skill_id in SKILL_IDS:

        count = sum(
            1
            for ex_id in completed
            if ex_id in by_id
            and by_id[ex_id]["skill_id"] == skill_id
        )

        if count < int(minimums.get(skill_id, 0)):
            return False

    # Optional mastery-based unlock
    mode = unlock_rules.get(
        "mode",
        FINAL_ASSESSMENT_UNLOCK_MODE
    )

    if mode == "mastery_based":

        threshold = float(
            unlock_rules.get(
                "mastery_threshold",
                PREREQUISITE_MASTERY_THRESHOLD
            )
        )

        for skill_id in SKILL_IDS:

            skill = state.get("skills", {}).get(
                skill_id, {}
            )

            if (
                not skill.get("has_evidence")
                or not mastery_at_least(
                    float(skill.get("mastery", 0)),
                    threshold,
                )
            ):
                return False


    elif mode != "completion_based":

        raise ValueError(
            f"Unknown final unlock mode: {mode}"
        )

    return True


def check_eligibility(
    activity: dict,
    learner_state: dict,
    prerequisite_map: dict | None = None,
    lessons: list | None = None,
    unlock_rules: dict | None = None,
    exercises: list | None = None,
) -> bool:
    """Return True only when the activity can currently be attempted/reviewed.

    Practice is deliberately available after its own lesson is completed,
    even when mastery is below the prerequisite threshold; this is the
    remediation path that prevents learning deadlocks.
    """
    if not isinstance(learner_state, dict):
        raise TypeError("learner_state must be a dictionary")
    rules = unlock_rules or {}
    if prerequisite_map is None or "prerequisite_threshold" not in rules:
        cfg = curriculum_settings()
        rules = {"prerequisite_threshold": cfg["mastery_threshold"], **rules}
        if prerequisite_map is None:
            prerequisite_map = cfg["prerequisites"]
    prereqs = prerequisite_map
    lesson_items = lessons if lessons is not None else _default_lessons()
    raw_id, kind, lesson_id, exercise_id, assessment_id = _activity_identity(activity)
    completed_lessons = set(learner_state.get("completed_lessons", []))
    completed_activities = set(learner_state.get("completed_activities", []))
    assessment_attempts = learner_state.get("assessment_attempts", {})
    terminated = learner_state.get("learning_status") == "terminated"

    if learner_state.get("final_assessment") and kind != "final":
        return (
            kind == "lesson" and lesson_id in completed_lessons and ALLOW_LESSON_REVIEWS
        )
    if kind in ("challenge", "checkpoint"):
        return (
            not terminated
            and not learner_state.get("final_assessment")
            and learner_state.get("learning_attempt_count", 0)
            < MAX_LEARNING_ACTIVITY_ATTEMPTS
            and ready_for_extension(
                extension_index()[raw_id],
                learner_state,
                prereqs,
                rules["prerequisite_threshold"],
            )
        )
    if kind == "diagnostic":
        if terminated or learner_state.get("onboarding") == "default":
            return False
        if assessment_attempts.get("DIAG001") or "DIAG001" in completed_activities:
            return bool(ALLOW_DIAGNOSTIC_RETAKE)
        return True

    if kind == "lesson":
        # Reject unknown or inconsistent lesson IDs.
        if lesson_id not in LESSON_IDS or raw_id != lesson_id:
            raise ValueError(f"Unknown or inconsistent lesson ID: {raw_id}")

        lesson = next(
            (item for item in lesson_items if item.get("lesson_id") == lesson_id),
            None,
        )

        if lesson is None:
            raise ValueError(f"Unknown lesson: {lesson_id}")

        skill_id = lesson.get("skill_id")
        if not skill_id:
            raise ValueError(f"Lesson {lesson_id} has no skill_id")
        if (
            activity.get("skill_id") is not None
            and activity.get("skill_id") != skill_id
        ):
            raise ValueError(f"Lesson {lesson_id} has an inconsistent skill_id")
        if activity.get("topic_id") is not None and activity.get(
            "topic_id"
        ) != lesson.get("topic_id"):
            raise ValueError(f"Lesson {lesson_id} has an inconsistent topic_id")

        if terminated:
            return False

        if lesson_id in completed_lessons:
            return bool(ALLOW_LESSON_REVIEWS)

        if (
            int(learner_state.get("learning_attempt_count", 0))
            >= MAX_LEARNING_ACTIVITY_ATTEMPTS
        ):
            return False

        threshold = float(
            rules.get(
                "prerequisite_threshold",
                PREREQUISITE_MASTERY_THRESHOLD,
            )
        )

        for prerequisite_skill in prereqs.get(skill_id, []):
            state = learner_state.get("skills", {}).get(prerequisite_skill)

            if not state:
                raise ValueError(
                    f"Learner state is missing skill: {prerequisite_skill}"
                )

            if not state.get("has_evidence") or not mastery_at_least(
                float(state.get("mastery", 0.0)),
                threshold,
            ):
                return False

        return True

    if kind == "practice":
        by_id, by_practice = _exercise_indexes(exercises)

        exercise = None

        # Validate the supplied exercise.
        if exercise_id is not None:
            exercise = by_id.get(exercise_id)

            if exercise is None:
                raise ValueError(f"Unknown practice activity: {exercise_id}")

        # Validate the supplied practice assessment.
        if assessment_id is not None:
            assessment_exercise = by_practice.get(assessment_id)

            if assessment_exercise is None:
                raise ValueError(f"Unknown practice assessment: {assessment_id}")

            # Both IDs must identify the same parent exercise.
            if (
                exercise is not None
                and exercise["exercise_id"] != assessment_exercise["exercise_id"]
            ):
                raise ValueError(
                    "Practice assessment does not belong to the supplied exercise"
                )

            exercise = assessment_exercise

        if exercise is None:
            raise ValueError(f"Unknown practice activity: {raw_id}")

        if lesson_id is not None and lesson_id != exercise["lesson_id"]:
            raise ValueError("Practice activity has an inconsistent lesson ID")
        if (
            activity.get("skill_id") is not None
            and activity.get("skill_id") != exercise["skill_id"]
        ):
            raise ValueError("Practice activity has an inconsistent skill_id")
        if (
            activity.get("topic_id") is not None
            and activity.get("topic_id") != exercise["topic_id"]
        ):
            raise ValueError("Practice activity has an inconsistent topic_id")

        # Apply learning status and budget restrictions.
        if (
            terminated
            or int(learner_state.get("learning_attempt_count", 0))
            >= MAX_LEARNING_ACTIVITY_ATTEMPTS
        ):
            return False

        # The associated lesson must be completed first.
        if exercise["lesson_id"] not in completed_lessons:
            return False

        # Practice retakes follow the existing policy.
        completed_exercises = set(learner_state.get("completed_exercises", []))
        already_attempted = bool(
            (assessment_id and assessment_attempts.get(assessment_id))
            or exercise["exercise_id"] in completed_exercises
        )
        if already_attempted and not ALLOW_PRACTICE_RETAKES:
            return False

        return True

    if kind == "final":
        mode = activity.get("assessment_mode", activity.get("mode", "official_final"))

        if mode not in {
            "official_final",
            "exit_evaluation",
        }:
            raise ValueError(f"Unknown final assessment mode: {mode}")

        if assessment_attempts.get(FINAL_ASSESSMENT_ID) or learner_state.get(
            "final_assessment"
        ):
            return bool(ALLOW_FINAL_RETAKE)

        if terminated:
            return mode == "exit_evaluation"

        if mode == "exit_evaluation":
            return False

        exercise_items = exercises if exercises is not None else _default_exercises()

        return _final_requirements_met(learner_state, exercise_items, rules)

    return False


def get_eligible_activities(
    activities: list,
    learner_state: dict,
    prerequisite_map: dict | None = None,
    lessons: list | None = None,
    unlock_rules: dict | None = None,
    exercises: list | None = None,
) -> list[dict]:
    """Filter the supplied activity catalogue, preserving IDs and adding a mode label."""
    if not isinstance(activities, list):
        raise TypeError("activities must be a list")
    cfg = curriculum_settings()
    prerequisite_map = (
        cfg["prerequisites"] if prerequisite_map is None else prerequisite_map
    )
    unlock_rules = {
        "prerequisite_threshold": cfg["mastery_threshold"],
        **(unlock_rules or {}),
    }
    _, by_practice = _exercise_indexes(exercises)
    completed_lessons = set(learner_state.get("completed_lessons", []))
    completed_exercises = set(learner_state.get("completed_exercises", []))
    assessment_attempts = learner_state.get("assessment_attempts", {})
    eligible = []
    for activity in activities:
        if check_eligibility(
            activity,
            learner_state,
            prerequisite_map,
            lessons,
            unlock_rules,
            exercises=exercises,
        ):
            item = deepcopy(activity)
            raw_id, kind, lesson_id, exercise_id, assessment_id = _activity_identity(
                item
            )
            if kind == "lesson" and lesson_id in completed_lessons:
                item["eligibility_mode"] = "review"
            elif kind == "practice":
                parent_ex = by_practice.get(assessment_id) if assessment_id else None
                canonical_ex_id = exercise_id or (
                    parent_ex["exercise_id"] if parent_ex else None
                )
                if (assessment_id and assessment_attempts.get(assessment_id)) or (
                    canonical_ex_id and canonical_ex_id in completed_exercises
                ):
                    item["eligibility_mode"] = "retake"
                else:
                    item["eligibility_mode"] = "new"
            elif (
                kind == "final" and learner_state.get("learning_status") == "terminated"
            ):
                item["eligibility_mode"] = "exit_evaluation"
            else:
                item["eligibility_mode"] = "new"
            eligible.append(item)
    return eligible
