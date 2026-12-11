"""Person 6: Student application flow (UI-free logic).

This module drives one learner through the full guided flow:

    goal selection -> diagnostic -> RL recommendation -> lesson / exercise
    -> (repeat) -> final assessment

It contains no Streamlit code, so the same functions are used by
`app/pages/student_app.py` (the real UI), by the two-student demo script, and
by the tests. Every write goes through Person 1/2's public API and the shared
helpers already used by the Assessment & Scoring Demo page, so attempt storage,
budget accounting, eligibility, and feedback rules are never reimplemented.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

from app.pages.assessment_demo import (
    complete_eligible_lesson,
    get_safe_student_questions,
    submit_assessment_attempt,
)
from src.api import (
    check_eligibility,
    get_eligible_activities,
    get_exercises,
    get_lessons,
    get_topics,
)
from src.simulator.actions import build_eligibility_catalog
from src.common.constants import (
    DIAGNOSTIC_ASSESSMENT_ID,
    FINAL_ASSESSMENT_ID,
    PREREQUISITES,
    SKILL_IDS,
)
from src.rl import QLearningPolicy, load_policy_safely, recommend_next_activity

ROOT = Path(__file__).resolve().parents[1]

# UI label -> canonical skill ID (never pass free text to the policy adapter).
GOAL_OPTIONS: dict[str, str] = {
    "Variables and Data Types": "variables_types",
    "Conditional Statements": "conditionals",
    "Loops": "loops",
}
SKILL_LABELS: dict[str, str] = {skill: label for label, skill in GOAL_OPTIONS.items()}

POLICY_OPTIONS: dict[str, Path] = {
    "Main RL policy": ROOT / "outputs" / "main_policy.json",
    "Alternative RL policy": ROOT / "outputs" / "alternative_policy.json",
}


# --------------------------------------------------------------------------- state queries
def diagnostic_completed(state: dict) -> bool:
    """The diagnostic is single-attempt; it counts once it has been submitted."""
    return DIAGNOSTIC_ASSESSMENT_ID in state.get("completed_activities", []) or bool(
        state.get("assessment_attempts", {}).get(DIAGNOSTIC_ASSESSMENT_ID)
    )


def final_completed(state: dict) -> bool:
    return state.get("final_assessment") is not None


def current_stage(state: dict) -> str:
    """One of: diagnostic, learning, finished."""
    if final_completed(state):
        return "finished"
    if not diagnostic_completed(state):
        return "diagnostic"
    return "learning"


def validate_goals(goal_skill_ids: Sequence[str] | None) -> list[str]:
    goals = list(goal_skill_ids or [])
    unknown = [goal for goal in goals if goal not in SKILL_IDS]
    if unknown:
        raise ValueError(f"Unknown goal skill IDs: {unknown}")
    return goals


def diagnostic_result(state: dict) -> dict | None:
    """Overall and per-skill diagnostic result, read from the stored submission."""
    for record in state.get("submission_records", []):
        if record.get("assessment_id") == DIAGNOSTIC_ASSESSMENT_ID:
            result = record.get("activity_result") or {}
            if "normalized_score" in result:
                return {
                    "score": float(result["normalized_score"]),
                    "skill_scores": dict(result.get("skill_scores", {})),
                }
    return None


def diagnostic_gaps(diagnostic: dict | None, threshold: float = 0.70) -> list[str]:
    """Skills scored below `threshold` on the diagnostic, weakest first.

    One diagnostic event cannot push estimated mastery above 0.70, so the
    mastery-based `identify_gaps` lists every skill right after the
    diagnostic. The per-skill diagnostic score is what distinguishes two
    learners at that point, so it is used to describe their starting gaps.
    """
    if not diagnostic:
        return []
    scores = diagnostic["skill_scores"]
    weak = [skill for skill in SKILL_IDS if float(scores.get(skill, 0.0)) < threshold]
    return sorted(weak, key=lambda skill: (float(scores.get(skill, 0.0)), SKILL_IDS.index(skill)))


# --------------------------------------------------------------------------- policy
def load_policy(label: str) -> tuple[QLearningPolicy | None, str | None]:
    if label not in POLICY_OPTIONS:
        return None, f"Unknown policy option: {label}"
    path = POLICY_OPTIONS[label]
    if not path.exists():
        return None, f"Policy file is missing: {path.name}"
    return load_policy_safely(path)


class _FocusedPolicy:
    """Lets the trained policy choose, but only among `allowed` action IDs."""

    def __init__(self, policy: QLearningPolicy, allowed: Sequence[str]) -> None:
        self._policy = policy
        self._allowed = set(allowed)
        self.action_table = policy.action_table

    def __call__(self, observation: dict) -> str:
        narrowed = [a for a in observation.get("eligible_actions", []) if a in self._allowed]
        if narrowed:
            observation = {**observation, "eligible_actions": narrowed}
        return self._policy(observation)


def new_goal_activities(
    state: dict,
    policy: QLearningPolicy,
    goal_skill_ids: Sequence[str] | None,
) -> list[str]:
    """Eligible goal-skill lessons/exercises the learner has NOT completed yet."""
    goals = set(validate_goals(goal_skill_ids))
    if not goals:
        return []
    action_table = policy.action_table
    eligible = get_eligible_activities(
        build_eligibility_catalog(action_table), state, PREREQUISITES,
        get_lessons(), {}, exercises=get_exercises(),
    )
    done = set(state.get("completed_lessons", [])) | set(state.get("completed_exercises", []))
    result = []
    for item in eligible:
        action_id = item["activity_id"]
        meta = action_table.get(action_id)
        if (item.get("eligibility_mode") != "review" and meta is not None
                and meta["skill_id"] in goals and meta["content_id"] not in done
                and action_id not in result):
            result.append(action_id)
    return result


def next_recommendation(
    state: dict,
    policy: QLearningPolicy,
    goal_skill_ids: Sequence[str] | None = None,
) -> dict | None:
    """Policy recommendation, plus the exit evaluation for a terminated learner.

    Goals are a priority, not a fence. While the goal skills have eligible
    lessons/exercises the learner has not done yet, the policy chooses among
    those. After that the whole curriculum is used again. Otherwise practice
    retakes of the goal skill (always eligible) can keep the learner there
    until the 60-attempt budget runs out, and the final, which needs every
    skill, never unlocks.

    Returns None only when the learner has nothing left to do.
    """
    if final_completed(state):
        return None
    goals = validate_goals(goal_skill_ids)
    if set(goals) == set(SKILL_IDS):
        goals = []  # the whole course: identical to the evaluated policy behaviour
    focus = new_goal_activities(state, policy, goals)
    if focus:
        recommendation = recommend_next_activity(state, _FocusedPolicy(policy, focus), goal_skill_ids=goals)
    else:
        recommendation = recommend_next_activity(state, policy)
    if recommendation is not None:
        recommendation = dict(recommendation)
        recommendation["assessment_mode"] = (
            "exit_evaluation" if state.get("learning_status") == "terminated" else "official_final"
        )
        return recommendation
    if state.get("learning_status") == "terminated":
        return {
            "action_id": FINAL_ASSESSMENT_ID,
            "action_type": "final",
            "content_id": FINAL_ASSESSMENT_ID,
            "skill_id": None,
            "title": "Exit Evaluation",
            "estimated_mastery": None,
            "assessment_mode": "exit_evaluation",
            "explanation": (
                "The 60-attempt learning budget is used up before the final unlocked. "
                "One exit evaluation is allowed; passing it does not grant course completion."
            ),
        }
    return None


# --------------------------------------------------------------------------- content lookups
def get_lesson(lesson_id: str) -> dict:
    lesson = next((item for item in get_lessons() if item["lesson_id"] == lesson_id), None)
    if lesson is None:
        raise ValueError(f"Unknown lesson: {lesson_id}")
    return lesson


def get_exercise(exercise_id: str) -> dict:
    exercise = next((item for item in get_exercises() if item["exercise_id"] == exercise_id), None)
    if exercise is None:
        raise ValueError(f"Unknown exercise: {exercise_id}")
    return exercise


def exercise_assessment_ids(exercise_id: str) -> list[str]:
    """EX001 -> [PRAC001, PRAC002] (contract section 18: one PRAC per PR question)."""
    return [f"PRAC{int(qid[2:]):03d}" for qid in get_exercise(exercise_id)["question_ids"]]


def exercise_questions(exercise_id: str) -> list[dict]:
    """Student-safe question views for every PRAC question of an exercise."""
    items = []
    for assessment_id in exercise_assessment_ids(exercise_id):
        for question in get_safe_student_questions(assessment_id):
            items.append({"assessment_id": assessment_id, **question})
    return items


def topic_title(skill_id: str | None) -> str:
    if skill_id is None:
        return "All skills"
    topic = next((t for t in get_topics() if t["skill_id"] == skill_id), None)
    return topic["name"] if topic else skill_id


# --------------------------------------------------------------------------- actions (persisted)
def submit_diagnostic(state: dict, answers: dict, state_path: str | Path) -> dict:
    if diagnostic_completed(state):
        raise ValueError("The diagnostic has already been submitted (single attempt).")
    return submit_assessment_attempt(state, DIAGNOSTIC_ASSESSMENT_ID, answers, state_path)


def complete_lesson(state: dict, lesson_id: str, state_path: str | Path) -> dict:
    return complete_eligible_lesson(state, lesson_id, state_path)


def submit_exercise(
    state: dict,
    exercise_id: str,
    answers: dict,
    state_path: str | Path,
) -> dict:
    """Submit every PRAC question of an exercise as its own attempt.

    `answers` maps question_id -> answer. Submission stops early if the
    activity budget runs out in the middle of the exercise (same rule as the
    simulator). Returns the persisted state and the per-question outcomes.
    """
    outcomes = []
    current = state
    for assessment_id in exercise_assessment_ids(exercise_id):
        descriptor = {"activity_id": f"ACT-P-{assessment_id}", "activity_type": "practice"}
        if not check_eligibility(descriptor, current, PREREQUISITES, exercises=get_exercises()):
            break
        question_ids = [q["question_id"] for q in get_safe_student_questions(assessment_id)]
        payload = {qid: answers.get(qid) for qid in question_ids}
        outcome = submit_assessment_attempt(current, assessment_id, payload, state_path)
        outcomes.append(outcome)
        current = outcome["state"]
    if not outcomes:
        raise ValueError(f"Exercise {exercise_id} is not currently eligible")
    scores = [o["score_result"]["normalized_score"] for o in outcomes]
    return {
        "state": current,
        "outcomes": outcomes,
        "score": sum(scores) / len(scores),
        "questions_submitted": len(outcomes),
    }


def submit_final(
    state: dict,
    answers: dict,
    state_path: str | Path,
    assessment_mode: str | None = None,
) -> dict:
    if final_completed(state):
        raise ValueError("The final assessment has already been taken (single attempt).")
    mode = assessment_mode or (
        "exit_evaluation" if state.get("learning_status") == "terminated" else "official_final"
    )
    return submit_assessment_attempt(
        state, FINAL_ASSESSMENT_ID, answers, state_path, assessment_mode=mode,
    )


def perform_recommendation(
    state: dict,
    recommendation: dict,
    state_path: str | Path,
    answer_provider: Callable[[str], dict] | None = None,
    answers: dict | None = None,
) -> dict:
    """Execute a recommended activity. Returns {'state', 'kind', 'score', ...}.

    Answers come either from `answers` (UI form) or from `answer_provider`
    (assessment_id -> {question_id: answer}, used by the scripted demo).
    """
    kind = recommendation["action_type"]
    if kind == "lesson":
        new_state = complete_lesson(state, recommendation["content_id"], state_path)
        return {"state": new_state, "kind": kind, "score": None}
    if kind in ("exercise", "practice_question"):
        exercise_id = recommendation["content_id"]
        if answers is None:
            answers = {}
            for assessment_id in exercise_assessment_ids(exercise_id):
                answers.update(answer_provider(assessment_id) if answer_provider else {})
        result = submit_exercise(state, exercise_id, answers, state_path)
        return {"state": result["state"], "kind": "exercise", "score": result["score"],
                "questions_submitted": result["questions_submitted"]}
    if kind == "final":
        if answers is None:
            answers = answer_provider(FINAL_ASSESSMENT_ID) if answer_provider else {}
        outcome = submit_final(state, answers, state_path, recommendation.get("assessment_mode"))
        return {"state": outcome["state"], "kind": kind,
                "score": outcome["score_result"]["normalized_score"], "outcome": outcome}
    raise ValueError(f"Unsupported action type: {kind}")
