import pytest
from src.learner.context import begin_default, with_context
from src.api import initialize_learner_state, update_learner_state
from src.progress.history import mastery_history
from app.student_flow import current_stage
from src.rl.adaptive import preference_priority


def test_default_starts_without_fabricated_evidence():
    state = begin_default(initialize_learner_state("STU071"))
    assert current_stage(state) == "learning" and not any(
        s["has_evidence"] for s in state["skills"].values()
    )
    assert not mastery_history(state)
    from app.student_flow import next_recommendation
    from src.rl import QLearningPolicy

    rec = next_recommendation(state, QLearningPolicy({}))
    assert rec["estimated_mastery"] is None and "not yet assessed" in rec["explanation"]
    state = update_learner_state(state, "LES001", "ATT-STU071-0001", "lesson")
    state = update_learner_state(
        state,
        "EX001",
        "ATT-STU071-0002",
        "practice",
        {"skill_scores": {"variables_types": 1}},
    )
    assert mastery_history(state) == [
        {"Attempt": 2, "Skill": "variables_types", "Mastery": 2 / 3}
    ]
    with pytest.raises(ValueError):
        begin_default(state)


def test_preferences_are_optional_tie_breaks():
    state = with_context(
        initialize_learner_state("STU071"), ["loops"], "quick", "practice"
    )
    assert state["goals"] == ["loops"]
    options = [{"action_type": "lesson"}, {"action_type": "exercise"}]
    assert preference_priority(state, options[1]) > preference_priority(
        state, options[0]
    )
    assert (
        preference_priority({}, options[0]) == preference_priority({}, options[1]) == 0
    )
    with pytest.raises(ValueError):
        with_context(state, ["algebra"], "quick", "practice")
