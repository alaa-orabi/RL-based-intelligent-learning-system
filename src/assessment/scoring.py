"""Assessment scoring for the Personalized Learning System.

Scores are normalized to 0.0-1.0 internally. Student-provided Python is
never executed; code-trace answers are compared as plain values/text.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math
from typing import Any

from src.common.constants import FINAL_PASS_THRESHOLD, SCHEMA_VERSION
from src.content.content_bank import get_internal_question

_ALLOWED_ANSWER_TYPES = (str, int, float)


def _validate_question(question: dict) -> None:
    if not isinstance(question, dict):
        raise TypeError("question must be a dictionary")
    if "correct_answer" not in question:
        raise ValueError("Internal question record required for scoring")

    required = ("question_id", "skill_id", "question_type", "points")
    missing = [field for field in required if field not in question]
    if missing:
        raise ValueError(f"Question is missing required fields: {', '.join(missing)}")

    if not isinstance(question["skill_id"], str) or not question["skill_id"].strip():
        raise ValueError("Question skill_id must be a non-empty string")
    if question["question_type"] not in {"mcq", "numeric", "code_trace"}:
        raise ValueError(f"Unsupported question_type: {question['question_type']}")

    points = question["points"]
    if isinstance(points, bool) or not isinstance(points, (int, float)):
        raise TypeError("Question points must be numeric")
    if not math.isfinite(float(points)) or points <= 0:
        raise ValueError("Question points must be a positive finite number")

    if question["question_type"] == "mcq":
        options = question.get("options")
        if not isinstance(options, list) or not options:
            raise ValueError("MCQ question must contain a non-empty options list")
        if question["correct_answer"] not in options:
            raise ValueError("MCQ correct_answer must be one of its options")


def _validate_student_answer(answer: Any) -> None:
    if answer is None:
        return
    if isinstance(answer, bool) or not isinstance(answer, _ALLOWED_ANSWER_TYPES):
        raise TypeError("student_answer must be str, int, float, or None")
    if isinstance(answer, float) and not math.isfinite(answer):
        raise ValueError("student_answer must be finite")


def _normalise_text(value: Any) -> str:
    return " ".join(str(value).strip().split()).casefold()


def _as_decimal(value: Any) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = Decimal(str(value).strip())
    except (InvalidOperation, ValueError, AttributeError):
        return None
    return result if result.is_finite() else None


def _trace_output_type(question: dict) -> str:
    output_type = question.get("output_type")
    if output_type is None:
        # Older records from the same bank may have a string key for a numeric result.
        try:
            original = get_internal_question(question["question_id"])
        except ValueError:
            original = {}
        if (
            original.get("code") == question.get("code")
            and original.get("correct_answer") == question["correct_answer"]
        ):
            output_type = original.get("output_type")
    if output_type is None:
        return "number" if _as_decimal(question["correct_answer"]) is not None else "text"
    if output_type not in ("number", "text"):
        raise ValueError(f"Unsupported code-trace output type: {output_type!r}")
    return output_type


def _compare(question: dict, supplied: Any) -> tuple[bool, str]:
    """Compare a plain answer using the question's marking rule."""
    if supplied is None or (isinstance(supplied, str) and not supplied.strip()):
        return False, "missing"

    question_type = question["question_type"]
    expected = question["correct_answer"]
    if question_type == "mcq":
        correct = _normalise_text(supplied) == _normalise_text(expected)
    elif question_type == "code_trace" and _trace_output_type(question) == "text":
        # Ignore accidental outer whitespace, preserving case and internal spacing.
        correct = isinstance(supplied, str) and (supplied == expected or supplied.strip() == expected)
    else:
        expected_number = _as_decimal(expected)
        supplied_number = _as_decimal(supplied)
        if expected_number is None:
            raise ValueError("Numeric question has an invalid internal correct_answer")
        if supplied_number is None:
            return False, "invalid" if question_type == "numeric" else "incorrect"
        correct = supplied_number == expected_number
    return correct, "correct" if correct else "incorrect"


def score_answer(question: dict, student_answer: str | int | float | None) -> dict:
    """Score one internal question record against a student's plain answer.

    A student-facing question view is rejected because it deliberately omits
    the answer key. Missing or invalid textual/numeric answers earn zero.
    Unsupported Python value types raise TypeError.
    """
    _validate_question(question)
    _validate_student_answer(student_answer)

    correct, answer_status = _compare(question, student_answer)
    max_points = float(question["points"])
    earned_points = max_points if correct else 0.0

    return {
        "schema_version": SCHEMA_VERSION,
        "question_id": question["question_id"],
        "skill_id": question["skill_id"],
        "question_type": question["question_type"],
        "correct": correct,
        "answer_status": answer_status,
        "earned_points": earned_points,
        "max_points": max_points,
        "score": 1.0 if correct else 0.0,
    }


def score_assessment(
    questions: list[dict],
    student_answers: dict[str, str | int | float | None],
) -> dict:
    """Score an assessment, treating unanswered questions as incorrect.

    Returns a normalized overall score and normalized per-skill scores.
    The final assessment's pass threshold is 0.70 (normalized).
    """
    if not isinstance(questions, list):
        raise TypeError("questions must be a list")
    if not questions:
        raise ValueError("Assessment must contain at least one question")
    if not isinstance(student_answers, dict):
        raise TypeError("student_answers must be a dictionary")

    question_ids: set[str] = set()
    skill_totals: dict[str, dict[str, float]] = {}
    question_results: list[dict] = []
    total_earned = 0.0
    total_max = 0.0
    assessment_types: set[str] = set()

    for question in questions:
        _validate_question(question)
        qid = question["question_id"]
        if qid in question_ids:
            raise ValueError(f"Duplicate question_id in assessment: {qid}")
        question_ids.add(qid)
        assessment_types.add(question.get("assessment_type", "unknown"))

        result = score_answer(question, student_answers.get(qid))
        question_results.append(result)
        total_earned += result["earned_points"]
        total_max += result["max_points"]

        skill_id = result["skill_id"]
        bucket = skill_totals.setdefault(skill_id, {"earned_points": 0.0, "max_points": 0.0})
        bucket["earned_points"] += result["earned_points"]
        bucket["max_points"] += result["max_points"]

    unknown_answers = set(student_answers) - question_ids
    if unknown_answers:
        raise ValueError(f"Answers supplied for unknown question IDs: {sorted(unknown_answers)}")

    normalized_score = total_earned / total_max if total_max else 0.0
    percentage = normalized_score * 100.0
    skill_scores = {
        skill: values["earned_points"] / values["max_points"]
        for skill, values in skill_totals.items()
    }
    assessment_type = next(iter(assessment_types)) if len(assessment_types) == 1 else "mixed"
    passed = (normalized_score >= FINAL_PASS_THRESHOLD) if assessment_type == "final" else None

    return {
        "schema_version": SCHEMA_VERSION,
        "assessment_type": assessment_type,
        "total_earned_points": total_earned,
        "total_max_points": total_max,
        "score": normalized_score,
        "normalized_score": normalized_score,
        "percentage": percentage,
        "passed": passed,
        "question_results": question_results,
        "skill_scores": skill_scores,
        "skill_results": {
            skill: {
                "earned_points": values["earned_points"],
                "max_points": values["max_points"],
                "score": skill_scores[skill],
                "percentage": skill_scores[skill] * 100.0,
            }
            for skill, values in skill_totals.items()
        },
    }
