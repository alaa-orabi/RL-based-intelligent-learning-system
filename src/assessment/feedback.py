"""Verified-submission feedback with strict answer-key protection."""
from __future__ import annotations

from src.common.constants import (
    FINAL_ASSESSMENT_ID,
    FINAL_FEEDBACK_MODE,
    FINAL_PASS_THRESHOLD,
    SCHEMA_VERSION,
)
from src.common.schemas import SubmissionNotVerifiedError
from src.assessment.assessment_manager import get_assessment_questions
from src.assessment.scoring import score_answer


def _reject(attempt_id: str):
    # Deliberately generic: never disclose answers, explanations, or correctness.
    raise SubmissionNotVerifiedError(attempt_id)


def _records_from_store(submission_store: dict):
    if not isinstance(submission_store, dict):
        _reject("unknown")
    if "submission_records" in submission_store:
        submissions = submission_store.get("submission_records")
        attempts = submission_store.get("attempt_history")
        persistence = submission_store.get("persistence", {})
    else:
        submissions = submission_store.get("submissions")
        attempts = submission_store.get("attempts")
        persistence = submission_store.get("persistence", {})
    if not isinstance(submissions, list) or not isinstance(attempts, list):
        _reject("unknown")
    if persistence.get("schema_version") != SCHEMA_VERSION or persistence.get("persisted") is not True:
        _reject("unknown")
    return submissions, attempts


def get_feedback(
    learner_id: str,
    assessment_id: str,
    attempt_id: str,
    question_id: str | None = None,
    submission_store: dict | None = None,
) -> dict:
    """Return feedback only for an authoritative, persisted submitted attempt.

    The supplied store must be a state object returned by
    ``load_learner_state`` (or an equivalent trusted persisted store) with a
    persistence marker and matching attempt/submission records.

    For ``FINAL001``, feedback is strictly aggregate-only and ``question_id``
    may be omitted or ``None`` (if provided, it must still be one of the
    submitted final question IDs). Practice question-level feedback requires an
    individual verified ``PRACxxx`` assessment submission; aggregate exercise
    submissions without an ``assessment_id`` do not fabricate per-question
    feedback.
    """
    submissions, attempts = _records_from_store(submission_store)
    matching_attempts = [item for item in attempts if item.get("attempt_id") == attempt_id]
    matching_submissions = [item for item in submissions if item.get("attempt_id") == attempt_id]
    if len(matching_attempts) != 1 or len(matching_submissions) != 1:
        _reject(attempt_id)
    attempt = matching_attempts[0]
    submission = matching_submissions[0]

    # Ten verification checks from integration_contract.md §15.1.
    if not learner_id or not assessment_id or not attempt_id:
        _reject(attempt_id or "unknown")
    if assessment_id != FINAL_ASSESSMENT_ID and not question_id:
        _reject(attempt_id)
    if submission is None:  # 1, 2, 3
        _reject(attempt_id)
    if submission.get("learner_id") != learner_id:  # 1
        _reject(attempt_id)
    if submission.get("assessment_id") != assessment_id:  # 2
        _reject(attempt_id)
    if attempt is None:  # 3
        _reject(attempt_id)
    if attempt.get("learner_id") != learner_id:  # 4
        _reject(attempt_id)
    if attempt.get("assessment_id") != assessment_id:  # 5
        _reject(attempt_id)
    if attempt.get("status") != "submitted" or submission.get("status") != "submitted":  # 6
        _reject(attempt_id)
    answers = submission.get("answers")  # 7
    if not isinstance(answers, dict) or not answers:  # 7
        _reject(attempt_id)
    if attempt.get("submitted_answers") != answers:
        _reject(attempt_id)
    if attempt.get("rejected_duplicate") or submission.get("rejected_duplicate"):  # 9
        _reject(attempt_id)
    if submission.get("persisted") is not True:  # 10
        _reject(attempt_id)

    # Confirm the assessment and (when supplied) question belong to this bank.
    try:
        questions = get_assessment_questions(assessment_id, student_view=False)
    except (TypeError, ValueError):
        _reject(attempt_id)
    valid_qids = {item.get("question_id") for item in questions}
    if assessment_id == FINAL_ASSESSMENT_ID:
        if submission.get("assessment_type") != "final":
            _reject(attempt_id)
        if not set(answers).intersection(valid_qids):
            _reject(attempt_id)
        if question_id is not None:
            if not isinstance(question_id, str) or question_id not in answers or question_id not in valid_qids:  # 8
                _reject(attempt_id)
    else:
        if not isinstance(question_id, str) or question_id not in answers:  # 8
            _reject(attempt_id)
        question = next((item for item in questions if item.get("question_id") == question_id), None)
        if question is None:
            _reject(attempt_id)
        if submission.get("assessment_type") != question.get("assessment_type"):
            _reject(attempt_id)

    result = submission.get("activity_result") or {}
    if assessment_id == FINAL_ASSESSMENT_ID:
        if FINAL_FEEDBACK_MODE != "aggregate_only":
            # v1.2.0 intentionally fixes final feedback to aggregate-only.
            _reject(attempt_id)
        normalized = result.get("normalized_score", result.get("score"))
        if normalized is None:
            _reject(attempt_id)
        skill_scores = result.get("skill_scores", {})
        general_areas = [
            skill
            for skill, score in skill_scores.items()
            if float(score) < FINAL_PASS_THRESHOLD
        ]
        final_record = submission_store.get("final_assessment") or {}
        return {
            "assessment_id": FINAL_ASSESSMENT_ID,
            "score": float(normalized),
            "percentage": float(result.get("percentage", float(normalized) * 100.0)),
            "passed": bool(result.get("passed", float(normalized) >= FINAL_PASS_THRESHOLD)),
            "skill_summary": {key: float(value) for key, value in skill_scores.items()},
            "completion": bool(final_record.get("course_completed", submission_store.get("course_completed", False))),
            "general_areas": general_areas,
            "feedback_mode": "aggregate_only",
        }

    try:
        answer_result = score_answer(question, answers[question_id])
    except (TypeError, ValueError):
        _reject(attempt_id)
    return {
        "question_id": question_id,
        "correct": answer_result["correct"],
        "correct_answer": question["correct_answer"],
        "explanation": question.get("explanation", ""),
    }
