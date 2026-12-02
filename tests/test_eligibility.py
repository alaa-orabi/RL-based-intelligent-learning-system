"""Activity eligibility, prerequisite mastery, remedial practice, and final unlock."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.constants import SKILL_IDS, PREREQUISITES  # noqa: E402
from src.learner.state import initialize_learner_state, update_learner_state  # noqa: E402
from src.learner.eligibility import check_eligibility, get_eligible_activities  # noqa: E402
from src.content.content_bank import get_lessons, get_exercises  # noqa: E402


def _attempt(n, learner="ELIG"):
    return f"ATT-{learner}-{n:04d}"


def _complete_lesson(state, lesson_id, n):
    return update_learner_state(state, lesson_id, _attempt(n, state["learner_id"]), "lesson")


def _complete_exercise(state, exercise, n, score=0.5):
    return update_learner_state(
        state, exercise["exercise_id"], _attempt(n, state["learner_id"]), "practice",
        {"skill_scores": {exercise["skill_id"]: score}},
    )


def test_diagnostic_is_available_at_zero_mastery():
    state = initialize_learner_state("ELIG")
    assert check_eligibility({"activity_id": "DIAG001", "activity_type": "diagnostic"}, state)


def test_prerequisite_lessons_require_evidenced_mastery_but_remediation_does_not():
    state = initialize_learner_state("ELIG")
    lessons = get_lessons()
    conditionals = next(item for item in lessons if item["lesson_id"] == "LES004")
    assert not check_eligibility(conditionals, state, PREREQUISITES, lessons, {})
    state = _complete_lesson(state, "LES001", 1)
    practice = next(item for item in get_exercises() if item["exercise_id"] == "EX001")
    assert check_eligibility(practice, state, PREREQUISITES, lessons, {})
    # A weak evidenced prerequisite still leaves its own practice available.
    assert state["skills"]["variables_types"]["has_evidence"] is False


def test_lesson_review_is_available_without_creating_an_attempt():
    state = _complete_lesson(initialize_learner_state("ELIG"), "LES001", 1)
    lesson = next(item for item in get_lessons() if item["lesson_id"] == "LES001")
    assert check_eligibility(lesson, state, PREREQUISITES, get_lessons(), {})
    eligible = get_eligible_activities([lesson], state, PREREQUISITES, get_lessons(), {})
    assert eligible[0]["eligibility_mode"] == "review"
    assert state["learning_attempt_count"] == 1


def test_final_unlock_requires_all_lessons_and_two_unique_exercises_per_skill():
    state = initialize_learner_state("ELIG")
    lessons = get_lessons()
    exercises = get_exercises()
    final = {"activity_id": "FINAL001", "assessment_id": "FINAL001", "activity_type": "final"}
    assert not check_eligibility(final, state, PREREQUISITES, lessons, {})
    n = 1
    for skill in SKILL_IDS:
        for lesson in [item for item in lessons if item["skill_id"] == skill]:
            n += 1
            state = _complete_lesson(state, lesson["lesson_id"], n)
        skill_exercises = [item for item in exercises if item["skill_id"] == skill][:2]
        score = 1.0 if skill in ("variables_types", "conditionals") else 0.5
        for exercise in skill_exercises:
            n += 1
            state = _complete_exercise(state, exercise, n, score=score)
    assert check_eligibility(final, state, PREREQUISITES, lessons, {})


def test_terminated_learner_only_gets_exit_evaluation():
    state = initialize_learner_state("ELIG")
    state["learning_status"] = "terminated"
    final_official = {"activity_id": "FINAL001", "assessment_id": "FINAL001", "activity_type": "final", "assessment_mode": "official_final"}
    final_exit = {"activity_id": "FINAL001", "assessment_id": "FINAL001", "activity_type": "final", "assessment_mode": "exit_evaluation"}
    assert not check_eligibility(final_official, state, PREREQUISITES, get_lessons(), {})
    assert check_eligibility(final_exit, state, PREREQUISITES, get_lessons(), {})
    assert not check_eligibility({"activity_id": "LES001", "activity_type": "lesson"}, state, PREREQUISITES, get_lessons(), {})


def test_rl_practice_activity_id_is_resolved_and_retake_is_labelled():
    state = _complete_lesson(initialize_learner_state("ELIG"), "LES001", 1)
    state["assessment_attempts"] = {"PRAC001": ["ATT-ELIG-0002"]}
    rl_practice = {"activity_id": "ACT-P-PRAC001", "activity_type": "practice"}
    assert check_eligibility(rl_practice, state, PREREQUISITES, get_lessons(), {})
    eligible = get_eligible_activities([rl_practice], state, PREREQUISITES, get_lessons(), {})
    assert eligible[0]["eligibility_mode"] == "retake"


def test_invalid_lesson_id_does_not_unlock_final():
    from copy import deepcopy

    state = initialize_learner_state("ELIG-REGRESSION")

    lessons = get_lessons()
    exercises = get_exercises()

    final = {
        "activity_id": "FINAL001",
        "assessment_id": "FINAL001",
        "activity_type": "final",
    }

    state["completed_lessons"] = [
        lesson["lesson_id"]
        for lesson in lessons
    ]

    state["completed_exercises"] = [
        exercise["exercise_id"]
        for skill in SKILL_IDS
        for exercise in [
            item for item in exercises
            if item["skill_id"] == skill
        ][:2]
    ]

    state["completed_activities"] = (
        state["completed_lessons"]
        + state["completed_exercises"]
    )

    assert check_eligibility(
        final, state, PREREQUISITES, lessons, {}
    )

    invalid_state = deepcopy(state)

    invalid_state["completed_lessons"].remove("LES009")
    invalid_state["completed_lessons"].append("LES999")

    invalid_state["completed_activities"].remove("LES009")
    invalid_state["completed_activities"].append("LES999")

    assert len(invalid_state["completed_lessons"]) == 9

    assert not check_eligibility(
        final, invalid_state, PREREQUISITES, lessons, {}
    )


def test_prerequisite_threshold_floating_point_consistency():
    import math
    from src.learner.mastery import mastery_status

    lesson = next(
        item for item in get_lessons()
        if item["lesson_id"] == "LES004"
    )

    cases = [
        (0.6999, False),
        (math.nextafter(0.70, 0.0), True),
        (0.70, True),
        (0.85, True),
    ]

    for mastery, expected in cases:

        state = initialize_learner_state("ELIG-PRECISION")

        state["skills"]["variables_types"].update({
            "alpha": mastery * 100,
            "beta": (1 - mastery) * 100,
            "mastery": mastery,
            "has_evidence": True,
            "evidence_count": 98,
            "mastery_status": mastery_status(mastery),
        })

        assert check_eligibility(
            lesson,
            state,
            lessons=get_lessons(),
        ) is expected

        # A high prior without evidence must not unlock the lesson.
        state["skills"]["variables_types"]["has_evidence"] = False

        assert not check_eligibility(
            lesson,
            state,
            lessons=get_lessons(),
        )


def test_unknown_and_inconsistent_lesson_ids_are_rejected():

    state = initialize_learner_state("ELIG-INVALID")

    invalid_activities = [
        {
            "activity_id": "LES999",
            "activity_type": "lesson",
            "skill_id": "variables_types",
        },
        {
            "activity_id": "ACT-L-LES999",
            "activity_type": "lesson",
        },
        {
            "activity_id": "LES999",
            "lesson_id": "LES001",
            "activity_type": "lesson",
        },
    ]

    for activity in invalid_activities:

        with pytest.raises(ValueError, match="lesson"):
            check_eligibility(
                activity,
                state,
                lessons=get_lessons(),
            )

    assert check_eligibility(
        {
            "activity_id": "LES001",
            "activity_type": "lesson",
        },
        state,
    )

    assert check_eligibility(
        {
            "activity_id": "ACT-L-LES001",
            "activity_type": "lesson",
        },
        state,
    )


def test_optional_mastery_based_final_threshold_consistency():
    import math
    from src.learner.mastery import mastery_status

    state = initialize_learner_state("ELIG-FINAL-PRECISION")

    lessons = get_lessons()
    exercises = get_exercises()

    state["completed_lessons"] = [
        lesson["lesson_id"]
        for lesson in lessons
    ]

    state["completed_exercises"] = [
        exercise["exercise_id"]
        for skill_id in SKILL_IDS
        for exercise in [
            item for item in exercises
            if item["skill_id"] == skill_id
        ][:2]
    ]

    boundary = math.nextafter(0.70, 0.0)

    for skill_id in SKILL_IDS:

        state["skills"][skill_id].update({
            "alpha": boundary * 100,
            "beta": (1 - boundary) * 100,
            "mastery": boundary,
            "has_evidence": True,
            "evidence_count": 98,
            "mastery_status": mastery_status(boundary),
        })

    final = {
        "activity_id": "FINAL001",
        "assessment_id": "FINAL001",
        "activity_type": "final",
    }

    rules = {
        "mode": "mastery_based",
        "mastery_threshold": 0.70,
    }

    assert check_eligibility(
        final,
        state,
        lessons=lessons,
        unlock_rules=rules,
    )

    state["skills"]["variables_types"].update({
        "alpha": 69.99,
        "beta": 30.01,
        "mastery": 0.6999,
        "mastery_status": "Developing",
    })

    assert not check_eligibility(
        final,
        state,
        lessons=lessons,
        unlock_rules=rules,
    )


def test_diagnostic_activity_ids_are_validated():

    state = initialize_learner_state("ELIG-DIAG-ID")

    invalid_activities = [
        {
            "activity_id": "DIAG999",
            "activity_type": "diagnostic",
        },
        {
            "activity_id": "DIAG001",
            "assessment_id": "DIAG999",
            "activity_type": "diagnostic",
        },
    ]

    for activity in invalid_activities:

        with pytest.raises(ValueError):
            check_eligibility(activity, state)

    assert check_eligibility(
        {
            "activity_id": "DIAG001",
            "assessment_id": "DIAG001",
            "activity_type": "diagnostic",
        },
        state,
    )


def test_practice_activity_ids_and_mapping_are_validated():

    state = _complete_lesson(
        initialize_learner_state("ELIG-PRAC-ID"),
        "LES001",
        1,
    )

    invalid_activities = [
        {
            "activity_id": "EX999",
            "activity_type": "practice",
        },
        {
            "activity_id": "EX001",
            "assessment_id": "PRAC999",
            "activity_type": "practice",
        },
        {
            "activity_id": "EX001",
            "assessment_id": "PRAC007",
            "activity_type": "practice",
        },
        {
            "activity_id": "EX999",
            "exercise_id": "EX001",
            "activity_type": "practice",
        },
        {
            "activity_id": "ACT-P-PRAC001",
            "assessment_id": "PRAC002",
            "activity_type": "practice",
        },
        {
            "activity_id": "PRAC001",
            "exercise_id": "EX005",
            "activity_type": "practice",
        },
    ]

    for activity in invalid_activities:

        with pytest.raises(ValueError):
            check_eligibility(activity, state)

    valid_activities = [
        {
            "activity_id": "EX001",
            "activity_type": "practice",
        },
        {
            "activity_id": "EX001",
            "assessment_id": "PRAC001",
            "activity_type": "practice",
        },
        {
            "activity_id": "ACT-E-EX001",
            "activity_type": "practice",
        },
        {
            "activity_id": "ACT-P-PRAC001",
            "activity_type": "practice",
        },
        {
            "activity_id": "PRAC001",
            "activity_type": "practice",
        },
        next(
            item for item in get_exercises()
            if item["exercise_id"] == "EX001"
        ),
    ]

    for activity in valid_activities:

        assert check_eligibility(activity, state)


def test_final_activity_ids_and_modes_are_validated():

    state = initialize_learner_state("ELIG-FINAL-ID")

    state["learning_status"] = "terminated"
    state["learning_attempt_count"] = 60

    invalid_activities = [
        {
            "activity_id": "FINAL999",
            "activity_type": "final",
            "assessment_mode": "exit_evaluation",
        },
        {
            "activity_id": "FINAL001",
            "assessment_id": "FINAL999",
            "activity_type": "final",
            "assessment_mode": "exit_evaluation",
        },
        {
            "activity_id": "FINAL001",
            "assessment_id": "FINAL001",
            "activity_type": "final",
            "assessment_mode": "invalid_mode",
        },
    ]

    for activity in invalid_activities:

        with pytest.raises(ValueError):
            check_eligibility(activity, state)

    assert check_eligibility(
        {
            "activity_id": "FINAL001",
            "assessment_id": "FINAL001",
            "activity_type": "final",
            "assessment_mode": "exit_evaluation",
        },
        state,
    )

    assert not check_eligibility(
        {
            "activity_id": "FINAL001",
            "activity_type": "final",
            "assessment_mode": "official_final",
        },
        state,
    )


def test_conflicting_skill_or_topic_and_aggregate_retake_label():
    state = _complete_lesson(initialize_learner_state("ELIG-CONSIST"), "LES001", 1)
    with pytest.raises(ValueError, match="inconsistent skill_id"):
        check_eligibility({"activity_id": "LES001", "skill_id": "loops", "activity_type": "lesson"}, state)
    with pytest.raises(ValueError, match="inconsistent topic_id"):
        check_eligibility({"activity_id": "EX001", "topic_id": "TOP03", "activity_type": "practice"}, state)

    state = _complete_exercise(state, get_exercises()[0], 2, score=1.0)
    eligible = get_eligible_activities(
        [{"activity_id": "PRAC001", "activity_type": "practice"}],
        state,
        PREREQUISITES,
        get_lessons(),
        {},
    )
    assert len(eligible) == 1
    assert eligible[0]["eligibility_mode"] == "retake"


def test_custom_exercises_injection_in_eligibility():
    custom_exercises = [
        {
            "exercise_id": "EX_CUSTOM_1",
            "topic_id": "TOP01",
            "lesson_id": "LES001",
            "skill_id": "variables_types",
            "title": "Custom Exercise 1",
            "question_ids": ["PR099"],
        }
    ]
    state = _complete_lesson(initialize_learner_state("INJECT-EX"), "LES001", 1)
    custom_activity = {
        "activity_id": "EX_CUSTOM_1",
        "assessment_id": "PRAC099",
        "activity_type": "practice",
    }
    assert check_eligibility(
        custom_activity,
        state,
        PREREQUISITES,
        get_lessons(),
        {},
        exercises=custom_exercises,
    )
    eligible = get_eligible_activities(
        [custom_activity],
        state,
        PREREQUISITES,
        get_lessons(),
        {},
        exercises=custom_exercises,
    )
    assert len(eligible) == 1
    assert eligible[0]["eligibility_mode"] == "new"

    # Without injecting custom_exercises, EX_CUSTOM_1 is unknown against the bank.
    with pytest.raises(ValueError, match="Unknown practice"):
        check_eligibility(custom_activity, state, PREREQUISITES, get_lessons(), {})
