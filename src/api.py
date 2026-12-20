"""Public interfaces for curriculum, assessment, learner state and privacy (v1.3.0)."""

from __future__ import annotations

from src.content.content_bank import (
    get_exercises,
    get_internal_question,
    get_learning_outcome,
    get_lessons,
    get_questions,
    get_student_question,
    get_student_questions,
    get_topics,
)
from src.content.validator import validate_content, validate_student_payload
from src.assessment.scoring import score_answer, score_assessment
from src.assessment.assessment_manager import (
    get_assessment_questions,
    score_assessment_by_id,
)
from src.assessment.feedback import get_feedback
from src.learner.mastery import initialize_skill_state, estimate_mastery, update_mastery
from src.learner.gaps import identify_gaps
from src.learner.state import (
    generate_attempt_id,
    initialize_learner_state,
    update_learner_state,
)
from src.learner.persistence import save_learner_state, load_learner_state
from src.learner.eligibility import check_eligibility, get_eligible_activities
from src.progress.summary import generate_progress_summary

__all__ = [
    "get_topics",
    "get_learning_outcome",
    "get_lessons",
    "get_exercises",
    "get_questions",
    "get_internal_question",
    "get_student_question",
    "get_student_questions",
    "validate_content",
    "validate_student_payload",
    "score_answer",
    "score_assessment",
    "get_assessment_questions",
    "score_assessment_by_id",
    "initialize_skill_state",
    "estimate_mastery",
    "update_mastery",
    "identify_gaps",
    "get_feedback",
    "generate_attempt_id",
    "initialize_learner_state",
    "update_learner_state",
    "save_learner_state",
    "load_learner_state",
    "check_eligibility",
    "get_eligible_activities",
    "generate_progress_summary",
]


from src.learner.privacy import export_learner_data, delete_learner_data

__all__ += ["export_learner_data","delete_learner_data"]
