"""Person 6: end-to-end demo with two students who have the SAME diagnostic score
but DIFFERENT knowledge gaps.

Both students go through the real application flow (`app/student_flow.py`):
diagnostic -> RL recommendation -> lesson/exercise -> ... -> final. The only
difference from a human user is that answers are produced by Person 3's
simulated student (with a fixed hidden mastery), so the run is reproducible.

Their learner states are persisted like any app learner, so after the demo
they can be opened in the Learner Progress Dashboard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from app.student_flow import (
    diagnostic_gaps,
    diagnostic_result,
    next_recommendation,
    perform_recommendation,
    submit_diagnostic,
)
from app.ui.state_manager import get_demo_state_path
from src.api import identify_gaps, initialize_learner_state, save_learner_state
from src.common.constants import CURRICULUM_ID, DIAGNOSTIC_ASSESSMENT_ID, SKILL_IDS
from src.rl import QLearningPolicy
from src.simulator.profiles import get_profile
from src.simulator.student import SimulatedStudent

# Hidden "true" mastery of the two demo students (never shown to the policy).
# Student A: strong on variables, weak on conditionals and loops.
# Student B: weak on variables (the prerequisite skill), strong on the rest.
STUDENT_A_MASTERY = {"variables_types": 0.92, "conditionals": 0.30, "loops": 0.20}
STUDENT_B_MASTERY = {"variables_types": 0.40, "conditionals": 0.80, "loops": 0.70}
DEMO_PROFILE = "intermediate"  # learning rate 1.0; only used for learning dynamics
DEFAULT_SEEDS = (2_200_056, 2_200_200)  # verified to give identical diagnostic scores
MAX_STEPS = 200


def _make_student(mastery: dict, seed: int) -> SimulatedStudent:
    return SimulatedStudent(get_profile(DEMO_PROFILE), seed, true_mastery_override=mastery)


def preview_diagnostic(mastery: dict, seed: int) -> dict:
    """Diagnostic answers and score for a student, without saving anything."""
    from src.api import score_assessment_by_id

    answers = _make_student(mastery, seed).answer_assessment(DIAGNOSTIC_ASSESSMENT_ID)
    result = score_assessment_by_id(DIAGNOSTIC_ASSESSMENT_ID, answers)
    return {"score": result["normalized_score"], "skill_scores": dict(result["skill_scores"])}


def find_matching_seeds(
    seeds_a: Sequence[int] = range(2_200_000, 2_200_200),
    seeds_b: Sequence[int] = range(2_200_200, 2_200_400),
    preferred: tuple[int, int] = DEFAULT_SEEDS,
) -> tuple[int, int]:
    """Seeds for which both students get the same overall diagnostic score
    but different per-skill scores. The verified default pair is tried first."""

    def matches(seed_a: int, seed_b: int) -> bool:
        a = preview_diagnostic(STUDENT_A_MASTERY, seed_a)
        b = preview_diagnostic(STUDENT_B_MASTERY, seed_b)
        return (
            abs(a["score"] - b["score"]) < 1e-9
            and a["skill_scores"] != b["skill_scores"]
        )

    if matches(*preferred):
        return preferred
    previews_b = {s: preview_diagnostic(STUDENT_B_MASTERY, s) for s in seeds_b}
    for seed_a in seeds_a:
        a = preview_diagnostic(STUDENT_A_MASTERY, seed_a)
        for seed_b, b in previews_b.items():
            if (
                abs(a["score"] - b["score"]) < 1e-9
                and a["skill_scores"] != b["skill_scores"]
            ):
                return seed_a, seed_b
    raise RuntimeError("No seed pair with equal diagnostic scores was found.")


def run_student(
    learner_id: str,
    mastery: dict,
    seed: int,
    policy: QLearningPolicy,
    goal_skill_ids: Sequence[str] | None = None,
    base_dir: str | Path | None = None,
) -> dict:
    """Run one student through the full application flow and record the path."""
    student = _make_student(mastery, seed)
    state_path = get_demo_state_path(learner_id, base_dir)
    state = initialize_learner_state(learner_id, CURRICULUM_ID, list(SKILL_IDS))
    save_learner_state(state, state_path)

    outcome = submit_diagnostic(
        state, student.answer_assessment(DIAGNOSTIC_ASSESSMENT_ID), state_path
    )
    state = outcome["state"]
    diagnostic = diagnostic_result(state)
    gaps_after_diagnostic = [gap["skill_id"] for gap in identify_gaps(state)]
    mastery_after_diagnostic = {
        s: float(state["skills"][s]["mastery"]) for s in SKILL_IDS
    }

    path = []
    for step in range(MAX_STEPS):
        recommendation = next_recommendation(state, policy, goal_skill_ids)
        if recommendation is None:
            break
        result = perform_recommendation(
            state,
            recommendation,
            state_path,
            answer_provider=student.answer_assessment,
            on_practice_submitted=student.learn_from_practice,
        )
        state = result["state"]
        # Hidden learning dynamics, exactly as in Person 3's simulator.
        if result["kind"] == "lesson":
            student.learn_from_lesson(recommendation["skill_id"])
        path.append(
            {
                "step": step + 1,
                "action_id": recommendation["action_id"],
                "action_type": result["kind"],
                "skill_id": recommendation["skill_id"],
                "title": recommendation["title"],
                "explanation": recommendation["explanation"],
                "score": result["score"],
                "attempts_used": int(state["learning_attempt_count"]),
                "mastery": {s: float(state["skills"][s]["mastery"]) for s in SKILL_IDS},
            }
        )
        if result["kind"] == "final":
            break

    final = state.get("final_assessment")
    return {
        "learner_id": learner_id,
        "seed": seed,
        "goal_skill_ids": list(goal_skill_ids or []),
        "diagnostic": diagnostic,
        "mastery_after_diagnostic": mastery_after_diagnostic,
        "gaps_after_diagnostic": gaps_after_diagnostic,
        "path": path,
        "activities": sum(1 for p in path if p["action_type"] != "final"),
        "attempts_used": int(state["learning_attempt_count"]),
        "final": (
            {"score": final["score"], "passed": final["passed"], "mode": final["mode"]}
            if final
            else None
        ),
        "course_completed": bool(state.get("course_completed")),
        "state_path": str(state_path),
    }


def first_divergence(path_a: list[dict], path_b: list[dict]) -> int | None:
    """1-based step where the two recommendation sequences first differ."""
    for index, (a, b) in enumerate(zip(path_a, path_b), start=1):
        if a["action_id"] != b["action_id"]:
            return index
    if len(path_a) != len(path_b):
        return min(len(path_a), len(path_b)) + 1
    return None


def run_two_student_demo(
    policy: QLearningPolicy,
    goal_skill_ids: Sequence[str] | None = None,
    base_dir: str | Path | None = None,
    learner_ids: tuple[str, str] = ("DEMO-A", "DEMO-B"),
) -> dict:
    seed_a, seed_b = find_matching_seeds()
    student_a = run_student(
        learner_ids[0], STUDENT_A_MASTERY, seed_a, policy, goal_skill_ids, base_dir
    )
    student_b = run_student(
        learner_ids[1], STUDENT_B_MASTERY, seed_b, policy, goal_skill_ids, base_dir
    )
    same_score = (
        abs(student_a["diagnostic"]["score"] - student_b["diagnostic"]["score"]) < 1e-9
    )
    different_gaps = (
        student_a["diagnostic"]["skill_scores"]
        != student_b["diagnostic"]["skill_scores"]
    )
    return {
        "students": [student_a, student_b],
        "same_diagnostic_score": same_score,
        "different_skill_profiles": different_gaps,
        "different_mastery_gaps": set(student_a["gaps_after_diagnostic"])
        != set(student_b["gaps_after_diagnostic"]),
        "first_divergence_step": first_divergence(student_a["path"], student_b["path"]),
    }
