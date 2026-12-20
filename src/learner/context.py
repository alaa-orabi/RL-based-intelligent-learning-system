"""Optional context values from closed, nonidentifying choices."""

from src.common.constants import SKILL_IDS
from src.learner.state import final_completed


def with_context(state, goals, pace="no preference", format_preference="no preference"):
    if not isinstance(goals, (list, tuple)) or any(s not in SKILL_IDS for s in goals):
        raise ValueError("Choose a curriculum goal.")
    if pace not in ("no preference", "quick", "steady") or format_preference not in (
        "no preference",
        "practice",
        "reading",
    ):
        raise ValueError("Unknown learning preference.")
    return {
        **state,
        "goals": list(dict.fromkeys(goals)),
        "preferences": {"pace": pace, "format": format_preference},
    }


def begin_default(state):
    if (
        final_completed(state)
        or state.get("learning_attempt_count")
        or "DIAG001" in state["completed_activities"]
    ):
        raise ValueError("Choose a baseline at the start of the learning path.")
    return {**state, "onboarding": "default"}
