"""Canonical learner progress summary shared with the final application."""
from __future__ import annotations

from statistics import mean

from src.common.constants import (
    DIAGNOSTIC_ASSESSMENT_ID,
    FINAL_ASSESSMENT_ID,
    FINAL_PASS_THRESHOLD,
    MAX_LEARNING_ACTIVITY_ATTEMPTS,
    NOT_YET_ASSESSED_LABEL,
    SKILL_IDS,
)
from src.content.content_bank import get_learning_outcome
from src.learner.gaps import identify_gaps


def generate_progress_summary(
    learner_state: dict,
    topics: list[dict],
    lessons: list[dict],
    exercises: list[dict],
    eligible_activities: list[dict],
) -> dict:
    """Build the single progress object consumed by Person 6."""
    if not isinstance(learner_state, dict):
        raise TypeError("learner_state must be a dictionary")
    if not all(isinstance(value, list) for value in (topics, lessons, exercises, eligible_activities)):
        raise TypeError("topics, lessons, exercises, and eligible_activities must be lists")

    skills = learner_state.get("skills", {})
    completed_lessons = set(learner_state.get("completed_lessons", []))
    completed_exercises = set(learner_state.get("completed_exercises", []))
    completed_exercises.update(
        item for item in learner_state.get("completed_activities", [])
        if isinstance(item, str) and item.startswith("EX")
    )
    completed_core_activities = completed_lessons | completed_exercises
    completed_activities = set(learner_state.get("completed_activities", []))

    skill_progress = []
    all_masteries = []
    evidenced_masteries = []
    for skill_id in SKILL_IDS:
        if skill_id not in skills:
            raise ValueError(f"Learner state is missing skill: {skill_id}")
        state = skills[skill_id]
        mastery = float(state["mastery"])
        has_evidence = bool(state["has_evidence"])
        all_masteries.append(mastery)
        if has_evidence:
            evidenced_masteries.append(mastery)
        skill_lessons = [x for x in lessons if x.get("skill_id") == skill_id]
        skill_exercises = [x for x in exercises if x.get("skill_id") == skill_id]
        completed_skill_lessons = sum(1 for x in skill_lessons if x["lesson_id"] in completed_lessons)
        completed_skill_exercises = sum(1 for x in skill_exercises if x["exercise_id"] in completed_exercises)
        skill_progress.append({
            "skill_id": skill_id,
            "mastery": mastery,
            "percentage": mastery * 100.0,
            "has_evidence": has_evidence,
            "mastery_status": state.get("mastery_status"),
            "display_status": state.get("mastery_status") if has_evidence else NOT_YET_ASSESSED_LABEL,
            "evidence_count": int(state.get("evidence_count", 0)),
            "completed_lessons": completed_skill_lessons,
            "total_lessons": len(skill_lessons),
            "completed_exercises": completed_skill_exercises,
            "total_exercises": len(skill_exercises),
        })

    # Contract field: mean of the three Beta posterior means. Also expose an
    # evidence-only mean so the prior-only 0.5 is never mistaken for evidence.
    overall_mastery = mean(all_masteries) if all_masteries else None
    evidence_based_mastery = mean(evidenced_masteries) if evidenced_masteries else None

    attempt_count = int(learner_state.get("learning_attempt_count", 0))
    learning_status = learner_state.get("learning_status", "active")

    unlocked: list[str] = []
    official_final_eligible = False
    for activity in eligible_activities:
        act_id = (
            activity.get("rl_activity_id")
            or activity.get("activity_id")
            or activity.get("exercise_id")
            or activity.get("lesson_id")
            or activity.get("assessment_id")
        )
        if act_id:
            unlocked.append(act_id)
        mode = activity.get("assessment_mode", activity.get("mode", "official_final"))
        elig_mode = activity.get("eligibility_mode")
        if (
            act_id == FINAL_ASSESSMENT_ID
            and learning_status != "terminated"
            and elig_mode != "exit_evaluation"
            and mode == "official_final"
        ):
            official_final_eligible = True

    final = learner_state.get("final_assessment")
    if final:
        final_result = {
            "assessment_id": final.get("assessment_id", FINAL_ASSESSMENT_ID),
            "score": final.get("score"),
            "percentage": final.get("percentage"),
            "passed": final.get("passed"),
            "threshold": FINAL_PASS_THRESHOLD,
            "mode": final.get("mode", "official_final"),
            "course_completed": bool(final.get("course_completed", False)),
        }
    else:
        final_result = None

    total_core_activities = len(lessons) + len(exercises)
    course_assessment_count = len((DIAGNOSTIC_ASSESSMENT_ID, FINAL_ASSESSMENT_ID))
    curriculum_title = get_learning_outcome().get("domain", "Python Fundamentals")

    summary = {
        "schema_version": learner_state.get("schema_version"),
        "learner_id": learner_state.get("learner_id"),
        "curriculum_id": learner_state.get("curriculum_id"),
        "curriculum_title": curriculum_title,
        "topic_count": len(topics),
        "overall_mastery": overall_mastery,
        "overall_mastery_percentage": overall_mastery * 100.0 if overall_mastery is not None else None,
        "overall_mastery_has_evidence": bool(evidenced_masteries),
        "evidence_based_overall_mastery": evidence_based_mastery,
        "skill_progress": skill_progress,
        "knowledge_gaps": identify_gaps(learner_state),
        "completed_lessons": len(completed_lessons),
        "total_lessons": len(lessons),
        "completed_exercises": len(completed_exercises),
        "total_exercises": len(exercises),
        "completed_activities": len(completed_activities),
        "total_activities": total_core_activities + course_assessment_count,
        "completed_learning_activities": len(completed_core_activities),
        "total_learning_activities": total_core_activities,
        "all_completed_activity_ids": sorted(completed_activities),
        "completed_practice_assessments": len(set(learner_state.get("completed_practice_assessments", []))),
        "unlocked_activities": unlocked,
        "final_unlocked": official_final_eligible,
        "exit_evaluation_available": bool(
            learning_status == "terminated" and not final
        ),
        "eligible_activities": eligible_activities,
        "final_assessment": final_result,
        "course_completed": bool(learner_state.get("course_completed", False)),
        "learning_status": learning_status,
        "learning_attempt_count": attempt_count,
        "activity_budget": {
            "used": attempt_count,
            "limit": MAX_LEARNING_ACTIVITY_ATTEMPTS,
            "remaining": max(0, MAX_LEARNING_ACTIVITY_ATTEMPTS - attempt_count),
        },
    }
    if learning_status == "terminated":
        summary.update({
            "termination_reason": learner_state.get("termination_reason"),
            "termination_message": "Learning terminated",
            "termination_detail": "Activity budget exhausted",
            "budget_message": f"{attempt_count} / {MAX_LEARNING_ACTIVITY_ATTEMPTS} learning attempts used",
            "course_completion_message": "Course completion: Incomplete",
            "exit_evaluation": "Available" if not final else "Completed",
        })
    return summary
