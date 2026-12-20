"""Agent-visible observation builder and leakage guard (Person 3).

The observation is a WHITELIST projection of the learner state produced by
Person 2's code. The raw `learner_state` is never given to the agent because
it also stores per-question final-assessment results (see handoff notes).

Hidden simulator information (true mastery, answer keys, explanations) is
never an input to this module.
"""

from __future__ import annotations

import json

from src.api import identify_gaps
from src.common.constants import (
    MAX_LEARNING_ACTIVITY_ATTEMPTS,
    SKILL_IDS,
)

# Keys that must never appear anywhere inside an agent-visible payload.
FORBIDDEN_KEYS = frozenset(
    {
        "true_mastery",
        "hidden",
        "hidden_debug",
        "correct_answer",
        "explanation",
        "answer_key",
        "profile",
        "profile_name",
        "base_mastery",
        "learning_rate",
        "question_results",
        "question_correct_final",
    }
)


def build_observation(
    learner_state: dict,
    eligible_action_ids: list,
    step_index: int,
    last_result: dict | None,
    diagnostic_skill_scores: dict | None,
) -> dict:
    """Project learner state into the agent-visible observation (JSON-safe)."""
    from src.rl.adaptive import interaction_features
    from src.content.settings import curriculum_settings

    threshold = curriculum_settings()["mastery_threshold"]
    skills = {}
    for skill_id in SKILL_IDS:
        skill = learner_state["skills"][skill_id]
        skills[skill_id] = {
            "mastery_estimate": float(skill["mastery"]),
            "evidence_count": int(skill["evidence_count"]),
            "has_evidence": bool(skill["has_evidence"]),
            "mastery_status": skill["mastery_status"],
        }
    used = int(learner_state.get("learning_attempt_count", 0))
    final = learner_state.get("final_assessment")
    final_summary = None
    if final:
        final_summary = {
            "score": final["score"],
            "percentage": final["percentage"],
            "passed": final["passed"],
            "mode": final["mode"],
        }
    return {
        "learner_id": learner_state["learner_id"],
        "step_index": int(step_index),
        "mastery_threshold": threshold,
        **interaction_features(learner_state),
        "skills": skills,
        "knowledge_gaps": [
            {
                "skill_id": g["skill_id"],
                "severity": g["severity"],
                "reason": g["reason"],
            }
            for g in identify_gaps(learner_state, threshold)
        ],
        "diagnostic_skill_scores": dict(diagnostic_skill_scores)
        if diagnostic_skill_scores
        else None,
        "completed_lessons": list(learner_state["completed_lessons"]),
        "completed_exercises": list(learner_state.get("completed_exercises", [])),
        "attempts_used": used,
        "attempts_remaining": max(0, MAX_LEARNING_ACTIVITY_ATTEMPTS - used),
        "learning_status": learner_state.get("learning_status", "active"),
        "last_result": last_result,
        "final_assessment": final_summary,
        "eligible_actions": list(eligible_action_ids),
    }


def find_forbidden_keys(payload) -> list:
    """Return every forbidden key found anywhere in a nested payload."""
    found: list = []

    def walk(node, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in FORBIDDEN_KEYS:
                    found.append(f"{path}/{key}")
                walk(value, f"{path}/{key}")
        elif isinstance(node, (list, tuple)):
            for index, value in enumerate(node):
                walk(value, f"{path}[{index}]")

    walk(payload, "")
    return found


def assert_no_hidden_information(payload) -> None:
    """Raise AssertionError if a payload could leak hidden simulator data."""
    leaked = find_forbidden_keys(payload)
    if leaked:
        raise AssertionError(f"Hidden information found in agent-visible payload: {leaked}")
    json.dumps(payload)  # also guarantees the payload is JSON-serializable
