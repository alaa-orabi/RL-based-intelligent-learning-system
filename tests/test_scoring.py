"""Unit tests for Phase 4 assessment scoring."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.assessment.assessment_manager import (  # noqa: E402
    get_assessment_questions, score_assessment_by_id,
)
from src.assessment.scoring import score_answer, score_assessment  # noqa: E402
from src.common.constants import FINAL_PASS_THRESHOLD, SCHEMA_VERSION  # noqa: E402
from src.content.content_bank import get_internal_question, get_student_question  # noqa: E402


def test_mcq_scoring_is_case_and_whitespace_insensitive():
    q = get_internal_question("DG001")
    result = score_answer(q, "  string  ")
    assert result["correct"] is True
    assert result["score"] == 1.0
    assert result["earned_points"] == result["max_points"] == 1.0


def test_numeric_scoring_accepts_equivalent_number_formats():
    q = get_internal_question("DG002")
    assert score_answer(q, "8.0")["correct"] is True
    assert score_answer(q, 8)["correct"] is True
    assert score_answer(q, "8.01")["correct"] is False


def test_code_trace_scoring_compares_output_as_plain_text_or_number():
    assert score_answer(get_internal_question("PR002"), " 53 ")["correct"] is True
    assert score_answer(get_internal_question("DG006"), "warm")["correct"] is True
    assert score_answer(get_internal_question("DG006"), "WARM")["correct"] is False
    assert score_answer(get_internal_question("DG006"), "cold")["correct"] is False


def test_missing_and_invalid_answers_earn_zero():
    q = get_internal_question("DG002")
    missing = score_answer(q, None)
    blank = score_answer(q, "   ")
    invalid = score_answer(q, "eight")
    assert missing["answer_status"] == "missing"
    assert blank["answer_status"] == "missing"
    assert invalid["answer_status"] == "invalid"
    assert all(r["earned_points"] == 0.0 for r in (missing, blank, invalid))


def test_student_view_cannot_be_used_for_scoring():
    with pytest.raises(ValueError, match="Internal question record"):
        score_answer(get_student_question("DG001"), "String")


def test_invalid_answer_python_objects_are_rejected():
    with pytest.raises(TypeError):
        score_answer(get_internal_question("DG002"), {"answer": 8})
    with pytest.raises(TypeError):
        score_answer(get_internal_question("DG002"), True)


def test_assessment_scores_missing_answers_as_incorrect_and_returns_skill_scores():
    questions = get_assessment_questions("DIAG001")
    answers = {"DG001": "String", "DG002": "8", "DG003": "my_name"}
    result = score_assessment(questions, answers)
    assert result["schema_version"] == SCHEMA_VERSION
    assert result["total_max_points"] == sum(q["points"] for q in questions)
    assert result["total_earned_points"] == 3.0
    assert result["normalized_score"] == pytest.approx(3 / result["total_max_points"])
    assert result["percentage"] == pytest.approx(result["normalized_score"] * 100)
    assert result["passed"] is None  # pass/fail is only defined for final
    assert set(result["skill_scores"]) == {"variables_types", "conditionals", "loops"}
    assert result["skill_scores"]["variables_types"] == pytest.approx(1.0)
    assert len(result["question_results"]) == 9
    assert result["question_results"][3]["answer_status"] == "missing"


def test_final_assessment_pass_threshold_and_per_skill_scores():
    questions = get_assessment_questions("FINAL001")
    answers = {q["question_id"]: q["correct_answer"] for q in questions}
    result = score_assessment(questions, answers)
    assert result["normalized_score"] == 1.0
    assert result["percentage"] == 100.0
    assert result["passed"] is True
    assert all(score == 1.0 for score in result["skill_scores"].values())
    assert FINAL_PASS_THRESHOLD == 0.70

    # Leave the highest-value questions unanswered to ensure a clear fail.
    ordered = sorted(questions, key=lambda q: q["points"], reverse=True)
    low_score_answers = {q["question_id"]: q["correct_answer"] for q in ordered[4:]}
    failed = score_assessment(questions, low_score_answers)
    assert failed["normalized_score"] < FINAL_PASS_THRESHOLD
    assert failed["passed"] is False


def test_exact_70_percent_passes_with_weighted_synthetic_assessment():
    questions = [
        {"question_id": "Q1", "assessment_type": "final", "skill_id": "s1",
         "question_type": "numeric", "correct_answer": "1", "points": 7},
        {"question_id": "Q2", "assessment_type": "final", "skill_id": "s2",
         "question_type": "numeric", "correct_answer": "1", "points": 3},
    ]
    result = score_assessment(questions, {"Q1": "1"})
    assert result["normalized_score"] == pytest.approx(0.70)
    assert result["passed"] is True


def test_empty_assessment_and_unknown_answer_ids_raise():
    with pytest.raises(ValueError, match="at least one question"):
        score_assessment([], {})
    with pytest.raises(ValueError, match="unknown question IDs"):
        score_assessment([get_internal_question("DG001")], {"UNKNOWN": "x"})


def test_duplicate_question_ids_raise():
    q = get_internal_question("DG001")
    with pytest.raises(ValueError, match="Duplicate question_id"):
        score_assessment([q, dict(q)], {"DG001": "String"})


def test_assessment_manager_resolves_ids():
    assert len(get_assessment_questions("DIAG001")) == 9
    assert len(get_assessment_questions("FINAL001")) == 12
    assert [q["question_id"] for q in get_assessment_questions("PRAC005")] == ["PR005"]
    assert len(get_assessment_questions("PRAC005", student_view=True)) == 1
    with pytest.raises(ValueError):
        get_assessment_questions("PRAC999")


def test_score_assessment_by_id_adds_assessment_id():
    result = score_assessment_by_id("PRAC001", {"PR001": "Integer"})
    assert result["assessment_id"] == "PRAC001"
    assert result["normalized_score"] == 1.0


def test_student_question_views_keep_code_context_for_all_types():
    # MCQ and numeric questions can have code context too; it is not secret.
    assert get_student_question("DG001")["code_snippet"] == "name = 'Nada'"
    assert "code_snippet" in get_student_question("PR003")
    assert "correct_answer" not in get_student_question("PR003")
    assert "explanation" not in get_student_question("PR003")
