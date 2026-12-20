"""Action catalogue for the RL agent (Person 3).

Builds the list of activity descriptors that Person 2's
`get_eligible_activities()` expects, using the RL activity IDs defined in
integration_contract.md section 18 (ACT-L-*, ACT-E-*, optionally ACT-P-*).

The catalogue only describes public content metadata (skill, difficulty,
lesson link). It contains no answer keys and no learner information.

NOTE: `src/api.py` exports no catalogue builder and the existing one lives in
the Streamlit layer (`app/ui/state_manager.py`), so the simulator builds its
own small catalogue from `get_lessons()` / `get_exercises()` instead of
importing UI code.
"""

from __future__ import annotations

from src.content.enrichment import extension_index
from src.api import get_exercises, get_lessons
from src.simulator.config import (
    ACTION_PREFIX_EXERCISE,
    ACTION_PREFIX_LESSON,
    ACTION_PREFIX_PRACTICE,
    FINAL_ACTION_ID,
)


def practice_assessment_id(question_id: str) -> str:
    """PR007 -> PRAC007 (contract section 18: one PRAC per PR question)."""
    return f"PRAC{int(question_id[2:]):03d}"


def build_action_table(include_question_actions: bool = False) -> dict:
    """Return {action_id: metadata}, ordered: lessons, exercises, [questions], final.

    `include_question_actions=True` adds one ACT-P-PRAC* action per practice
    question (finer granularity). Default is lessons + exercises only
    (unresolved team decision D1; see handoff document).
    """
    table: dict = {}
    for lesson in get_lessons():
        action_id = f"{ACTION_PREFIX_LESSON}{lesson['lesson_id']}"
        table[action_id] = {
            "action_id": action_id,
            "action_type": "lesson",
            "title": lesson["title"],
            "content_id": lesson["lesson_id"],
            "skill_id": lesson["skill_id"],
            "topic_id": lesson["topic_id"],
            "difficulty": lesson["difficulty"],
            "lesson_id": lesson["lesson_id"],
            "assessment_ids": [],
        }
    exercises = get_exercises()
    for exercise in exercises:
        action_id = f"{ACTION_PREFIX_EXERCISE}{exercise['exercise_id']}"
        table[action_id] = {
            "action_id": action_id,
            "action_type": "exercise",
            "title": exercise["title"],
            "content_id": exercise["exercise_id"],
            "skill_id": exercise["skill_id"],
            "topic_id": exercise["topic_id"],
            "difficulty": exercise["difficulty"],
            "lesson_id": exercise["lesson_id"],
            "assessment_ids": [
                practice_assessment_id(q) for q in exercise["question_ids"]
            ],
        }
    if include_question_actions:
        for exercise in exercises:
            for question_id in exercise["question_ids"]:
                assessment_id = practice_assessment_id(question_id)
                action_id = f"{ACTION_PREFIX_PRACTICE}{assessment_id}"
                table[action_id] = {
                    "action_id": action_id,
                    "action_type": "practice_question",
                    "content_id": assessment_id,
                    "skill_id": exercise["skill_id"],
                    "topic_id": exercise["topic_id"],
                    "difficulty": exercise["difficulty"],
                    "lesson_id": exercise["lesson_id"],
                    "assessment_ids": [assessment_id],
                    "exercise_id": exercise["exercise_id"],
                }
    for aid, form in extension_index().items():
        table[aid] = dict(
            action_id=aid,
            action_type=form["activity_type"],
            content_id=aid,
            skill_id=form["skill_id"],
            topic_id=form["topic_id"],
            difficulty=form["difficulty"],
            lesson_id=form["lesson_id"],
            assessment_ids=[aid],
            title=form["title"],
        )
    table[FINAL_ACTION_ID] = {
        "action_id": FINAL_ACTION_ID,
        "action_type": "final",
        "content_id": FINAL_ACTION_ID,
        "skill_id": None,
        "topic_id": None,
        "difficulty": None,
        "lesson_id": None,
        "assessment_ids": [FINAL_ACTION_ID],
    }
    return table


def build_eligibility_catalog(action_table: dict) -> list:
    """Descriptors in the format `get_eligible_activities()` accepts.

    Lessons/exercises/questions use the RL activity ID (the eligibility code
    resolves it). The final is listed twice (official + exit evaluation); only
    one of them can be eligible for a given learner state.
    """
    catalog: list = []
    for action_id, meta in action_table.items():
        kind = meta["action_type"]
        if kind == "lesson":
            catalog.append({"activity_id": action_id, "activity_type": "lesson"})
        elif kind in ("challenge", "checkpoint"):
            catalog.append({"activity_id": action_id, "activity_type": kind})
        elif kind in ("exercise", "practice_question"):
            catalog.append({"activity_id": action_id, "activity_type": "practice"})
    catalog.append(
        {
            "activity_id": FINAL_ACTION_ID,
            "assessment_id": FINAL_ACTION_ID,
            "activity_type": "final",
            "assessment_mode": "official_final",
        }
    )
    catalog.append(
        {
            "activity_id": FINAL_ACTION_ID,
            "assessment_id": FINAL_ACTION_ID,
            "activity_type": "final",
            "assessment_mode": "exit_evaluation",
        }
    )
    return catalog
