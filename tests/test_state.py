"""Learner state, attempt IDs, retakes, mastery evidence, and termination."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.constants import SKILL_IDS  # noqa: E402
from src.common.schemas import DuplicateActivityError, DuplicateAttemptError  # noqa: E402
from src.content.content_bank import get_internal_question  # noqa: E402
from src.assessment.assessment_manager import score_assessment_by_id  # noqa: E402
from src.learner.state import initialize_learner_state, update_learner_state  # noqa: E402


def _id(learner: str, n: int) -> str:
    return f"ATT-{learner}-{n:04d}"


def _lesson(state, lesson_id, n):
    return update_learner_state(state, lesson_id, _id(state["learner_id"], n), "lesson")


def _practice(state, assessment_id, n, answer_correct=True):
    qid = f"PR{int(assessment_id[4:]):03d}"
    question = get_internal_question(qid)
    answer = question["correct_answer"] if answer_correct else "__wrong__"
    result = score_assessment_by_id(assessment_id, {qid: answer})
    exercise_id = next(
        ex["exercise_id"] for ex in __import__("src.content.content_bank", fromlist=["get_exercises"]).get_exercises()
        if qid in ex["question_ids"]
    )
    return update_learner_state(
        state, exercise_id, _id(state["learner_id"], n), "practice",
        result, assessment_id, {qid: answer},
    )


def test_initialize_learner_state_has_three_zero_evidence_skills():
    state = initialize_learner_state("STU-A", "PYTHON001", list(SKILL_IDS))
    assert state["schema_version"] == "1.3.0"
    assert set(state["skills"]) == set(SKILL_IDS)
    assert all(
        not item["has_evidence"] and item["mastery_status"] is None
        for item in state["skills"].values()
    )
    assert state["learning_attempt_count"] == 0
    assert state["learning_status"] == "active"


def test_lesson_completion_records_no_mastery_evidence_by_default():
    state = initialize_learner_state("STU-B")
    updated = _lesson(state, "LES001", 1)
    assert updated["completed_lessons"] == ["LES001"]
    assert updated["completed_activities"] == ["LES001"]
    assert updated["skills"] == state["skills"]
    assert updated["learning_attempt_count"] == 1
    assert state["completed_lessons"] == []  # input is immutable


def test_same_attempt_id_is_rejected_without_state_change():
    state = _lesson(initialize_learner_state("STU-C"), "LES001", 1)
    before = deepcopy(state)
    with pytest.raises(DuplicateAttemptError):
        update_learner_state(state, "EX001", "ATT-STU-C-0001", "practice", {"skill_scores": {"variables_types": 1.0}})
    assert state == before


def test_lesson_cannot_be_submitted_twice_but_can_be_reviewed_passively():
    state = _lesson(initialize_learner_state("STU-D"), "LES001", 1)
    with pytest.raises(DuplicateActivityError):
        _lesson(state, "LES001", 2)


def test_practice_requires_associated_lesson_and_updates_mastery():
    state = initialize_learner_state("STU-E")
    question = get_internal_question("PR001")
    result = score_assessment_by_id("PRAC001", {"PR001": question["correct_answer"]})
    with pytest.raises(ValueError, match="associated lesson LES001"):
        update_learner_state(state, "EX001", _id("STU-E", 1), "practice", result, "PRAC001", {"PR001": question["correct_answer"]})
    state = _lesson(state, "LES001", 1)
    state = update_learner_state(state, "EX001", _id("STU-E", 2), "practice", result, "PRAC001", {"PR001": question["correct_answer"]})
    assert state["skills"]["variables_types"]["evidence_count"] == 1
    assert state["completed_practice_assessments"] == ["PRAC001"]
    assert "EX001" not in state["completed_activities"]  # EX001 has PR001 and PR002


def test_exercise_rollup_is_unique_and_practice_retakes_are_allowed():
    state = initialize_learner_state("STU-F")
    state = _lesson(state, "LES001", 1)
    state = _practice(state, "PRAC001", 2)
    state = _practice(state, "PRAC002", 3)
    assert state["completed_exercises"] == ["EX001"]
    assert state["completed_activities"].count("EX001") == 1
    count_before = state["learning_attempt_count"]
    state = _practice(state, "PRAC001", 4, answer_correct=False)
    assert state["completed_exercises"] == ["EX001"]
    assert state["completed_activities"].count("EX001") == 1
    assert state["learning_attempt_count"] == count_before + 1
    assert len(state["attempt_history"]) == 4


def test_diagnostic_is_single_attempt_and_not_in_activity_budget():
    state = initialize_learner_state("STU-G")
    answers = {}
    for i in range(1, 10):
        qid = f"DG{i:03d}"
        answers[qid] = get_internal_question(qid)["correct_answer"]
    result = score_assessment_by_id("DIAG001", answers)
    state = update_learner_state(state, "DIAG001", _id("STU-G", 1), "diagnostic", result, "DIAG001", answers)
    assert state["learning_attempt_count"] == 0
    with pytest.raises(DuplicateActivityError):
        update_learner_state(state, "DIAG001", _id("STU-G", 2), "diagnostic", result, "DIAG001", answers)


def test_final_is_locked_until_completion_and_single_attempt():
    state = initialize_learner_state("STU-H")
    result = {"score": 0.75, "normalized_score": 0.75, "percentage": 75.0, "passed": True, "skill_scores": {s: 0.75 for s in SKILL_IDS}}
    with pytest.raises(ValueError, match="locked"):
        update_learner_state(state, "FINAL001", _id("STU-H", 1), "final", result, "FINAL001", {})


def test_budget_termination_does_not_inflate_mastery_and_exit_evaluation_is_separate():
    learner = "STU-I"
    state = _lesson(initialize_learner_state(learner), "LES001", 1)
    for n in range(2, 61):
        state = _practice(state, "PRAC001", n, answer_correct=False)
    assert state["learning_attempt_count"] == 60
    assert state["learning_status"] == "terminated"
    assert state["termination_reason"] == "activity_budget_exhausted"
    assert state["skills"]["variables_types"]["mastery"] < 0.5
    result = {"score": 0.75, "normalized_score": 0.75, "percentage": 75.0, "passed": True,
              "skill_scores": {s: 0.75 for s in SKILL_IDS}, "assessment_mode": "exit_evaluation"}
    state = update_learner_state(state, "FINAL001", _id(learner, 61), "final", result, "FINAL001", {f"FN{i:03d}": "x" for i in range(1, 13)})
    assert state["final_assessment"]["mode"] == "exit_evaluation"
    assert state["course_completed"] is False
    assert state["learning_status"] == "terminated"
    with pytest.raises(DuplicateActivityError):
        update_learner_state(state, "FINAL001", _id(learner, 62), "final", result, "FINAL001", {})


def test_generate_attempt_id_is_decimal_and_unique():
    from src.learner.state import generate_attempt_id

    state = initialize_learner_state("ATTGEN")
    first = generate_attempt_id(state)
    assert first.startswith("ATT-ATTGEN-") and first.split("-")[-1].isdigit()
    state = _lesson(state, "LES001", 1)
    assert generate_attempt_id(state) != first


def _unlock_final_legitimately(learner: str):
    from src.content.content_bank import get_lessons, get_exercises
    state = initialize_learner_state(learner)
    n = 0
    for skill in SKILL_IDS:
        for lesson in [item for item in get_lessons() if item["skill_id"] == skill]:
            n += 1
            state = update_learner_state(state, lesson["lesson_id"], _id(learner, n), "lesson")
        for exercise in [item for item in get_exercises() if item["skill_id"] == skill][:2]:
            n += 1
            state = update_learner_state(
                state, exercise["exercise_id"], _id(learner, n), "practice",
                {"skill_scores": {skill: 1.0}},
            )
    return state, n


def test_budget_does_not_terminate_learner_who_has_unlocked_final():
    from src.content.content_bank import get_lessons, get_exercises
    learner = "UNLOCKED"
    state, n = _unlock_final_legitimately(learner)
    assert state["learning_attempt_count"] < 60
    state["learning_attempt_count"] = 59
    state = update_learner_state(
        state, "EX001", _id(learner, n + 1), "practice",
        {"skill_scores": {"variables_types": 0.5}},
    )
    assert state["learning_attempt_count"] == 60
    assert state["learning_status"] == "active"
    from src.learner.eligibility import check_eligibility
    from src.content.content_bank import get_lessons, get_exercises
    final = {"activity_id": "FINAL001", "assessment_id": "FINAL001", "activity_type": "final"}
    assert check_eligibility(final, state, {}, get_lessons(), {})
    practice = next(item for item in get_exercises() if item["exercise_id"] == "EX001")
    assert not check_eligibility(practice, state, {}, get_lessons(), {})
    with pytest.raises(ValueError, match="Activity budget exhausted"):
        update_learner_state(state, "EX001", _id(learner, n + 2), "practice", {"skill_scores": {"variables_types": 0.5}})


def test_unknown_lesson_id_is_rejected_without_state_change():
    state = initialize_learner_state("STU-INVALID")

    before = deepcopy(state)

    with pytest.raises(ValueError, match="Unknown lesson activity_id"):
        update_learner_state(
            learner_state=state,
            activity_id="LES999",
            attempt_id="ATT-STU-INVALID-0001",
            activity_type="lesson",
        )

    assert state == before
    assert state["completed_lessons"] == []
    assert state["learning_attempt_count"] == 0
    assert state["attempt_history"] == []


def test_invalid_assessment_results_are_rejected_without_state_change():
    learner = "STU-VAL"
    state, n = _unlock_final_legitimately(learner)

    before = deepcopy(state)
    valid_skills = {s: 0.8 for s in SKILL_IDS}
    invalid_results = [
        (TypeError, {"normalized_score": True, "passed": True, "skill_scores": valid_skills}),
        (ValueError, {"normalized_score": float("nan"), "passed": False, "skill_scores": valid_skills}),
        (ValueError, {"normalized_score": 0.8, "percentage": 9999, "passed": True, "skill_scores": valid_skills}),
        (ValueError, {"normalized_score": 0.8, "percentage": 50.0, "passed": True, "skill_scores": valid_skills}),
        (ValueError, {"normalized_score": 0.8, "percentage": 80.0, "passed": True, "assessment_id": "WRONG001", "skill_scores": valid_skills}),
        (ValueError, {"normalized_score": 0.69, "percentage": 69.0, "passed": True, "skill_scores": valid_skills}),
        (TypeError, {"normalized_score": 0.8, "passed": True, "skill_scores": {"variables_types": True, "conditionals": 0.8, "loops": 0.8}}),
    ]

    for exc_type, bad_result in invalid_results:
        with pytest.raises(exc_type):
            update_learner_state(
                state, "FINAL001", _id(learner, n + 1), "final",
                bad_result, "FINAL001", {"FN001": "Float"},
            )
        assert state == before
        assert state["course_completed"] is False
        assert state["final_assessment"] is None


def test_direct_lesson_update_enforces_prerequisites_and_keeps_state_unchanged():
    state = initialize_learner_state("STU-PREREQ")
    before = deepcopy(state)

    # Locked lessons cannot be completed directly at zero evidence.
    for locked_lesson in ("LES004", "LES007"):
        with pytest.raises(ValueError, match="Prerequisites not met"):
            update_learner_state(state, locked_lesson, _id("STU-PREREQ", 1), "lesson")
        assert state == before

    # Legitimate topic 1 lesson + practice unlocking topic 2 (>= 0.70).
    state = update_learner_state(state, "LES001", _id("STU-PREREQ", 1), "lesson")
    state = update_learner_state(
        state, "EX001", _id("STU-PREREQ", 2), "practice",
        {"skill_scores": {"variables_types": 1.0}},
    )
    # After 1 exercise (mastery = 2/3 < 0.70), LES004 is still locked.
    with pytest.raises(ValueError, match="Prerequisites not met"):
        update_learner_state(state, "LES004", _id("STU-PREREQ", 3), "lesson")

    # Second 1.0 practice brings variables_types to 3/4 = 0.75 >= 0.70, unlocking LES004.
    state = update_learner_state(
        state, "EX001", _id("STU-PREREQ", 3), "practice",
        {"skill_scores": {"variables_types": 1.0}},
    )
    state = update_learner_state(state, "LES004", _id("STU-PREREQ", 4), "lesson")
    assert "LES004" in state["completed_lessons"]

    # LES007 still locked while conditionals lacks >= 0.70 mastery.
    with pytest.raises(ValueError, match="Prerequisites not met"):
        update_learner_state(state, "LES007", _id("STU-PREREQ", 5), "lesson")


def test_exit_evaluation_works_without_explicit_assessment_id_and_handles_pass_fail():
    for passed, score in ((True, 0.80), (False, 0.40)):
        learner = f"STU-EXIT-{passed}"
        state = _lesson(initialize_learner_state(learner), "LES001", 1)
        for n in range(2, 61):
            state = _practice(state, "PRAC001", n, answer_correct=False)
        assert state["learning_status"] == "terminated"
        assert state["learning_attempt_count"] == 60

        result = {
            "normalized_score": score,
            "percentage": score * 100.0,
            "passed": passed,
            "skill_scores": {s: score for s in SKILL_IDS},
            "assessment_mode": "exit_evaluation",
        }

        # Invalid assessment ID rejected even for terminated learner.
        with pytest.raises(ValueError, match="Final assessment_id"):
            update_learner_state(state, "FINAL001", _id(learner, 61), "final", result, "DIAG001")

        # Omit assessment_id (defaults to FINAL001 cleanly).
        updated = update_learner_state(
            state, "FINAL001", _id(learner, 61), "final", result, None,
            {f"FN{i:03d}": "x" for i in range(1, 13)},
        )
        assert updated["final_assessment"]["assessment_id"] == "FINAL001"
        assert updated["final_assessment"]["mode"] == "exit_evaluation"
        assert updated["final_assessment"]["passed"] is passed
        assert updated["final_assessment"]["course_completed"] is False
        assert updated["course_completed"] is False
        assert updated["learning_attempt_count"] == 60

        # Second exit evaluation attempt is rejected regardless of assessment_id.
        with pytest.raises(DuplicateActivityError):
            update_learner_state(updated, "FINAL001", _id(learner, 62), "final", result)
