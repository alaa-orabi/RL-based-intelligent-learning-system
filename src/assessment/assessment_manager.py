"""Assessment lookup helpers built on the shared content bank."""

from __future__ import annotations

import re
from functools import lru_cache

from src.content.enrichment import extension_index
from src.assessment.scoring import score_assessment
from src.content.content_bank import get_questions, get_student_questions

_PRACTICE_ASSESSMENT_RE = re.compile(r"^PRAC(\d{3})$")


def get_assessment_questions(
    assessment_id: str, *, student_view: bool = False
) -> list[dict]:
    """Return the question records for a contract assessment ID.

    DIAG001 contains the diagnostic bank; FINAL001 contains the final bank;
    PRAC001..PRAC018 each contain the single mapped PR question.
    Internal records are for trusted scoring code only.
    """
    if not isinstance(assessment_id, str):
        raise TypeError("assessment_id must be a string")

    if assessment_id in extension_index():
        form = extension_index()[assessment_id]
        assessment_type, question_ids = form["activity_type"], set(form["question_ids"])
    elif assessment_id == "DIAG001":
        assessment_type, question_ids = "diagnostic", None
    elif assessment_id == "FINAL001":
        assessment_type, question_ids = "final", None
    else:
        match = _PRACTICE_ASSESSMENT_RE.fullmatch(assessment_id)
        if not match:
            raise ValueError(f"Unknown assessment_id: {assessment_id}")
        number = int(match.group(1))
        if not 1 <= number <= 18:
            raise ValueError(f"Unknown assessment_id: {assessment_id}")
        assessment_type = "practice"
        question_ids = {f"PR{number:03d}"}

    if student_view:
        questions = get_student_questions(assessment_type)
    else:
        questions = get_questions(assessment_type)

    if question_ids is not None:
        questions = [q for q in questions if q["question_id"] in question_ids]
    return questions


@lru_cache(maxsize=64)
def _scoring_questions(assessment_id):
    return get_assessment_questions(assessment_id, student_view=False)


def score_assessment_by_id(assessment_id: str, student_answers: dict) -> dict:
    """Score a known assessment ID using its internal question records."""
    questions = _scoring_questions(assessment_id)
    result = score_assessment(questions, student_answers)
    result["assessment_id"] = assessment_id
    return result
