"""Content bank — Phase 0/2. Read-only access to loaded content.

Implements content access and the student/internal question views.
Does NOT score answers, update learner state, or decide eligibility.
Contract v1.3.0.
"""

from __future__ import annotations

from copy import deepcopy

from src.content.settings import curriculum_settings
from src.content.enrichment import extension_bank
from .loader import load_all_content
from .validator import validate_student_payload

STUDENT_VIEW_FIELDS = (
    "question_id",
    "assessment_type",
    "skill_id",
    "difficulty",
    "question_text",
    "question_type",
    "options",
    "code_snippet",
    "points",
)

_CACHE: dict | None = None


def _content() -> dict:
    global _CACHE
    if _CACHE is None:
        _CACHE = load_all_content()
    return _CACHE


def get_topics() -> list[dict]:
    """Return defensive deep copies of all topics."""
    graph = curriculum_settings()["prerequisites"]
    return [
        {**deepcopy(topic), "prerequisites": list(graph[topic["skill_id"]])}
        for topic in _content()["topics"]
    ]


def get_learning_outcome() -> dict:
    """Return a defensive deep copy of the curriculum learning outcome."""
    cfg = curriculum_settings()
    return {
        **deepcopy(_content()["learning_outcome"]),
        "statement": cfg["objective"],
        "prerequisite_map_status": "confirmed by educator"
        if cfg["confirmed_by_educator"]
        else "awaiting educator confirmation",
    }


def get_lessons(skill_id: str | None = None) -> list[dict]:
    """Return defensive deep copies of lessons, optionally filtered by skill."""
    lessons = _content()["lessons"]
    return deepcopy([le for le in lessons if skill_id is None or le["skill_id"] == skill_id])


def get_exercises(skill_id: str | None = None) -> list[dict]:
    """Return defensive deep copies of exercises, optionally filtered by skill."""
    exercises = _content()["exercises"]
    return deepcopy([e for e in exercises if skill_id is None or e["skill_id"] == skill_id])


def get_questions(assessment_type: str) -> list[dict]:
    """Return defensive deep copies of INTERNAL question records for one assessment type.

    Internal records contain correct_answer and explanation. For the
    scoring system and Person 3's simulator ONLY — never expose to a
    student-facing UI. Unknown type raises ValueError.
    """
    if assessment_type in ("challenge", "checkpoint"):
        return deepcopy(
            [
                q
                for q in extension_bank()["questions"]
                if q["assessment_type"] == assessment_type
            ]
        )
    key = {
        "diagnostic": "diagnostic_questions",
        "practice": "practice_questions",
        "final": "final_questions",
    }.get(assessment_type)
    if key is None:
        raise ValueError(f"Unknown assessment_type: {assessment_type}")
    return deepcopy(_content()[key])


def get_internal_question(question_id: str) -> dict:
    """Return a defensive deep copy of the full internal question record."""
    for bank in ("diagnostic_questions", "practice_questions", "final_questions"):
        for q in _content()[bank]:
            if q["question_id"] == question_id:
                return deepcopy(q)
    for q in extension_bank()["questions"]:
        if q["question_id"] == question_id:
            return deepcopy(q)
    raise ValueError(f"Unknown question_id: {question_id}")


def _student_view(question: dict) -> dict:
    view: dict = {
        "question_id": question["question_id"],
        "assessment_type": question["assessment_type"],
        "skill_id": question["skill_id"],
        "difficulty": question["difficulty"],
        "question_text": question["question_text"],
        "question_type": question["question_type"],
        "points": question["points"],
    }
    if question["question_type"] == "mcq":
        view["options"] = list(question.get("options", []))
    # Code is contextual learning material, not an answer key. Expose it
    # whenever present, regardless of the question type.
    if question.get("code"):
        view["code_snippet"] = question["code"]
    check = validate_student_payload(view)
    if not check["valid"]:
        raise ValueError("Answer key leaked into student-facing question view")
    return view


def get_student_question(question_id: str) -> dict:
    """Return the student-facing view of one question.

    NEVER contains correct_answer or explanation.
    """
    return _student_view(get_internal_question(question_id))


def get_student_questions(assessment_type: str) -> list[dict]:
    """Return student-facing views for one assessment type."""
    return [_student_view(q) for q in get_questions(assessment_type)]
