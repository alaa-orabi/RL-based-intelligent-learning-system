"""Verified-submission feedback and answer-key protection."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import constants as C  # noqa: E402
from src.common.constants import SKILL_IDS  # noqa: E402
from src.common.schemas import SubmissionNotVerifiedError  # noqa: E402
from src.content.content_bank import get_internal_question, get_lessons, get_exercises  # noqa: E402
from src.assessment.assessment_manager import score_assessment_by_id  # noqa: E402
from src.learner.state import initialize_learner_state, update_learner_state  # noqa: E402
from src.learner.persistence import save_learner_state, load_learner_state  # noqa: E402
from src.assessment.feedback import get_feedback  # noqa: E402


def _attempt(learner, n):
    return f"ATT-{learner}-{n:04d}"


def _final_ready_state(learner="FEEDBACK"):
    state = initialize_learner_state(learner)
    n = 0
    for skill in SKILL_IDS:
        for lesson in [item for item in get_lessons() if item["skill_id"] == skill]:
            n += 1
            state = update_learner_state(state, lesson["lesson_id"], _attempt(learner, n), "lesson")
        for exercise in [item for item in get_exercises() if item["skill_id"] == skill][:2]:
            n += 1
            state = update_learner_state(
                state, exercise["exercise_id"], _attempt(learner, n), "practice",
                {"skill_scores": {skill: 1.0}},
            )
    return state, n


def test_final_feedback_mode_is_aggregate_only():
    assert C.FINAL_FEEDBACK_MODE == "aggregate_only"
    assert C.ALLOW_FINAL_RETAKE is False
    assert C.ALLOW_DIAGNOSTIC_RETAKE is False


def test_feedback_requires_persisted_verified_submission(tmp_path):
    learner = "FEEDBACK"
    state = initialize_learner_state(learner)
    state = update_learner_state(state, "LES001", _attempt(learner, 1), "lesson")
    question = get_internal_question("PR001")
    answer = question["correct_answer"]
    result = score_assessment_by_id("PRAC001", {"PR001": answer})
    state = update_learner_state(
        state, "EX001", _attempt(learner, 2), "practice", result,
        "PRAC001", {"PR001": answer},
    )
    with pytest.raises(SubmissionNotVerifiedError):
        get_feedback(learner, "PRAC001", _attempt(learner, 2), "PR001", state)
    path = tmp_path / "state.json"
    save_learner_state(state, path)
    persisted = load_learner_state(path)
    feedback = get_feedback(learner, "PRAC001", _attempt(learner, 2), "PR001", persisted)
    assert feedback["question_id"] == "PR001"
    assert feedback["correct"] is True
    assert feedback["correct_answer"] == answer
    assert "explanation" in feedback


def test_unverified_feedback_error_does_not_leak_answer_or_explanation(tmp_path):
    learner = "FEEDBACK"
    state = initialize_learner_state(learner)
    path = tmp_path / "state.json"
    save_learner_state(state, path)
    persisted = load_learner_state(path)
    with pytest.raises(SubmissionNotVerifiedError) as exc:
        get_feedback(learner, "PRAC001", "ATT-FEEDBACK-9999", "PR001", persisted)
    message = str(exc.value).casefold()
    assert "correct_answer" not in message
    assert "explanation" not in message
    assert "correct" not in message


def test_final_feedback_is_aggregate_only_after_submission(tmp_path):
    learner = "FINAL-FEEDBACK"
    state, n = _final_ready_state(learner)
    final_questions = [get_internal_question(f"FN{i:03d}") for i in range(1, 13)]
    answers = {item["question_id"]: item["correct_answer"] for item in final_questions}
    result = score_assessment_by_id("FINAL001", answers)
    n += 1
    state = update_learner_state(
        state, "FINAL001", _attempt(learner, n), "final", result,
        "FINAL001", answers,
    )
    path = tmp_path / "final-state.json"
    save_learner_state(state, path)
    persisted = load_learner_state(path)
    feedback = get_feedback(learner, "FINAL001", _attempt(learner, n), "FN001", persisted)
    assert feedback["feedback_mode"] == "aggregate_only"
    assert feedback["assessment_id"] == "FINAL001"
    assert feedback["percentage"] == pytest.approx(100.0)
    assert "correct_answer" not in feedback
    assert "explanation" not in feedback
    assert "question_id" not in feedback


def test_feedback_rejects_wrong_learner_and_assessment(tmp_path):
    learner = "FEEDBACK"
    state = initialize_learner_state(learner)
    state = update_learner_state(state, "LES001", _attempt(learner, 1), "lesson")
    q = get_internal_question("PR001")
    answers = {"PR001": q["correct_answer"]}
    result = score_assessment_by_id("PRAC001", answers)
    state = update_learner_state(state, "EX001", _attempt(learner, 2), "practice", result, "PRAC001", answers)
    path = tmp_path / "state.json"
    save_learner_state(state, path)
    persisted = load_learner_state(path)
    with pytest.raises(SubmissionNotVerifiedError):
        get_feedback("OTHER", "PRAC001", _attempt(learner, 2), "PR001", persisted)
    with pytest.raises(SubmissionNotVerifiedError):
        get_feedback(learner, "DIAG001", _attempt(learner, 2), "PR001", persisted)


def test_final_aggregate_feedback_works_without_question_id(tmp_path):
    learner = "FINAL-NO-QID"
    state, n = _final_ready_state(learner)
    final_questions = [get_internal_question(f"FN{i:03d}") for i in range(1, 13)]
    answers = {item["question_id"]: item["correct_answer"] for item in final_questions}
    result = score_assessment_by_id("FINAL001", answers)
    n += 1
    state = update_learner_state(
        state, "FINAL001", _attempt(learner, n), "final", result, "FINAL001", answers
    )
    path = tmp_path / "final-no-qid.json"
    save_learner_state(state, path)
    persisted = load_learner_state(path)

    feedback = get_feedback(learner, "FINAL001", _attempt(learner, n), submission_store=persisted)
    assert feedback["feedback_mode"] == "aggregate_only"
    assert feedback["passed"] is True
    assert "correct_answer" not in feedback

    # Invalid question_id passed explicitly is still rejected.
    with pytest.raises(SubmissionNotVerifiedError):
        get_feedback(learner, "FINAL001", _attempt(learner, n), "FN999", persisted)


def test_aggregate_exercise_submission_does_not_fabricate_feedback(tmp_path):
    learner = "AGG-EX"
    state = initialize_learner_state(learner)
    state = update_learner_state(state, "LES001", _attempt(learner, 1), "lesson")
    state = update_learner_state(
        state, "EX001", _attempt(learner, 2), "practice",
        {"skill_scores": {"variables_types": 1.0}}, None, {"PR001": "Integer"},
    )
    path = tmp_path / "agg.json"
    save_learner_state(state, path)
    persisted = load_learner_state(path)
    with pytest.raises(SubmissionNotVerifiedError):
        get_feedback(learner, "PRAC001", _attempt(learner, 2), "PR001", persisted)


def test_final_feedback_threshold_uses_final_pass_threshold_constant(monkeypatch, tmp_path):
    import src.assessment.feedback as feedback_mod

    learner = "FINAL-THRESH"
    state, n = _final_ready_state(learner)
    final_questions = [get_internal_question(f"FN{i:03d}") for i in range(1, 13)]
    answers = {item["question_id"]: item["correct_answer"] for item in final_questions}
    result = score_assessment_by_id("FINAL001", answers)
    result["skill_scores"] = {"variables_types": 0.75, "conditionals": 0.85, "loops": 0.90}
    result["normalized_score"] = 0.78
    result["score"] = 0.78
    result["percentage"] = 78.0

    n += 1
    state = update_learner_state(
        state, "FINAL001", _attempt(learner, n), "final", result, "FINAL001", answers
    )
    path = tmp_path / "final-thresh.json"
    save_learner_state(state, path)
    persisted = load_learner_state(path)
    persisted["submission_records"][-1]["activity_result"].pop("passed", None)

    monkeypatch.setattr(feedback_mod, "FINAL_PASS_THRESHOLD", 0.80)
    fb = feedback_mod.get_feedback(learner, "FINAL001", _attempt(learner, n), submission_store=persisted)
    assert fb["passed"] is False
    assert fb["general_areas"] == ["variables_types"]
