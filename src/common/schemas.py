"""Shared data schemas for Person 1 and Person 2.

TypedDict / dataclass definitions used by the implemented scoring,
learner-state, eligibility, persistence, feedback, and progress modules.
Contract version 1.3.0.

Conventions (contract v1.3.0):
- Scores are normalized 0.0-1.0 internally; percentages 0-100 are display only.
- mastery_status is Optional[str]: None when has_evidence is False.
- Every public state/result object carries schema_version "1.3.0".
- Student-facing question views NEVER contain correct_answer or explanation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, TypedDict

SCHEMA_VERSION = "1.3.0"

ActivityType = Literal[
    "lesson", "exercise", "diagnostic", "practice", "final", "challenge", "checkpoint"
]
AssessmentType = Literal["diagnostic", "practice", "final", "challenge", "checkpoint"]
QuestionType = Literal["mcq", "numeric", "code_trace"]
MasteryStatus = Literal["Weak", "Developing", "Proficient", "Mastered"]
FeedbackMode = Literal["aggregate_only", "full"]


class Topic(TypedDict):
    topic_id: str
    name: str
    skill_id: str
    description: str
    difficulty: int
    prerequisites: list[str]
    learning_objectives: list[str]


class LessonExample(TypedDict):
    code: str
    explanation: str


class Lesson(TypedDict):
    lesson_id: str
    topic_id: str
    skill_id: str
    title: str
    difficulty: int
    estimated_minutes: int
    learning_objectives: list[str]
    content: str
    examples: list[LessonExample]
    related_exercises: list[str]


class Exercise(TypedDict):
    exercise_id: str
    topic_id: str
    skill_id: str
    lesson_id: str
    title: str
    description: str
    difficulty: int
    activity_type: Literal["practice"]
    question_ids: list[str]
    estimated_minutes: int
    tags: list[str]
    completion_criteria: dict


class Question(TypedDict, total=False):
    """Internal question record. Contains the answer key. Never send to a student."""
    question_id: str
    assessment_type: AssessmentType
    topic_id: str
    skill_id: str
    difficulty: int
    question_type: QuestionType
    output_type: Literal["text", "number"]  # code-trace answer key only
    question_text: str
    code: str
    options: list[str]
    correct_answer: str
    points: int
    explanation: str
    tags: list[str]


class StudentQuestionView(TypedDict, total=False):
    """Student-facing question view. MUST NOT contain correct_answer or explanation."""
    question_id: str
    assessment_type: AssessmentType
    skill_id: str
    difficulty: int
    question_text: str
    question_type: QuestionType
    options: list[str]  # MCQ only
    code_snippet: str  # present whenever the question includes a code example
    points: int


class Feedback(TypedDict, total=False):
    question_id: str
    correct: bool
    correct_answer: str
    explanation: str
    # Final assessments: aggregate-only feedback, no per-question answers.
    assessment_id: str
    score: float  # normalized 0.0-1.0
    percentage: float  # 0-100 display
    passed: bool
    skill_summary: dict[str, float]
    completion: bool
    general_areas: list[str]
    feedback_mode: str


class SkillState(TypedDict):
    alpha: float
    beta: float
    mastery: float  # prior mean 0.5 when has_evidence is False; NOT demonstrated mastery
    evidence_count: int
    has_evidence: bool
    mastery_status: Optional[MasteryStatus]  # None when has_evidence is False


class LearnerState(TypedDict, total=False):
    schema_version: str
    learner_id: str
    curriculum_id: str
    skills: dict[str, SkillState]
    completed_lessons: list[str]
    completed_activities: list[str]
    activity_history: list[dict]
    attempt_history: list[dict]
    completed_exercises: list[str]
    completed_practice_assessments: list[str]
    assessment_attempts: dict[str, list[str]]
    submission_records: list[dict]
    course_completed: bool
    goals: list[str]
    preferences: dict[str, str]
    onboarding: str
    educator_audit: list[dict]
    quality_flags: list[dict]
    persistence: dict
    learning_attempt_count: int
    learning_status: str  # "active" | "terminated"
    termination_reason: Optional[str]
    terminated_at: Optional[str]
    final_assessment: Optional[dict]
    last_activity_at: Optional[str]


class ActivityResult(TypedDict, total=False):
    """Scored result for one activity. skill_scores are normalized 0.0-1.0 per skill."""
    skill_scores: dict[str, float]
    score: float
    percentage: float
    passed: Optional[bool]
    assessment_id: Optional[str]
    normalized_score: float
    assessment_mode: Optional[str]


class Attempt(TypedDict):
    attempt_id: str  # ATT-{learner_id}-{sequence}, e.g. ATT-learner_001-0001
    activity_id: str  # e.g. LES001, EX001, PRAC007 — NOT the attempt_id
    learner_id: str
    activity_type: ActivityType
    assessment_id: Optional[str]
    status: str  # "submitted" | "rejected_duplicate" (spec only)
    submitted_answers: Optional[dict[str, str | int | float | None]]
    created_at: str


class Submission(TypedDict):
    attempt_id: str
    learner_id: str
    assessment_id: str
    status: str  # "submitted"
    answers: dict[str, str | int | float | None]
    persisted: bool


class Gap(TypedDict):
    skill_id: str
    mastery: float
    has_evidence: bool
    severity: str  # "high" | "medium"
    status: Optional[MasteryStatus]
    reason: str  # e.g. "no evidence" | "below threshold"


class ProgressSummary(TypedDict, total=False):
    schema_version: str
    learner_id: str
    curriculum_id: str
    overall_mastery: Optional[float]
    overall_mastery_percentage: Optional[float]
    overall_mastery_has_evidence: bool
    evidence_based_overall_mastery: Optional[float]
    skill_progress: list[dict]
    knowledge_gaps: list[Gap]
    completed_activities: int
    total_activities: int
    completed_learning_activities: int
    total_learning_activities: int
    completed_lessons: int
    total_lessons: int
    completed_exercises: int
    total_exercises: int
    completed_practice_assessments: int
    all_completed_activity_ids: list[str]
    unlocked_activities: list[str]
    final_unlocked: bool
    eligible_activities: list[dict]
    final_assessment: Optional[dict]
    course_completed: bool
    activity_budget: dict
    learning_status: str
    learning_attempt_count: int


@dataclass
class DuplicateAttemptError(Exception):
    """Raised when the same attempt_id is submitted twice."""
    attempt_id: str = ""

    def __str__(self) -> str:
        return f"Duplicate attempt_id: {self.attempt_id}"


@dataclass
class DuplicateActivityError(Exception):
    """Raised when an activity cannot be attempted again."""
    activity_id: str = ""

    def __str__(self) -> str:
        return f"Activity already completed: {self.activity_id}"


@dataclass
class SubmissionNotVerifiedError(Exception):
    """Raised when a persisted submission cannot be verified.

    The error message deliberately contains no answer, explanation, or correctness.
    """
    attempt_id: str = ""

    def __str__(self) -> str:
        return "Submission is not verified."
