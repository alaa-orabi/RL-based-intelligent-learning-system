from copy import deepcopy
import pytest
from app.student_flow import next_recommendation
from src.api import (
    initialize_learner_state,
    save_learner_state,
    load_learner_state,
    check_eligibility,
)
from src.learner.oversight import add_override
from src.rl import QLearningPolicy
from src.content import settings


def test_audit_pin_block_remediation_and_budget(tmp_path):
    state = initialize_learner_state("STU031")
    policy = QLearningPolicy({})

    def guide(s, k, t):
        return add_override(
            s, k, t, "EDU-02", "Observed difficulty", policy.action_table
        )

    pin = guide(state, "pin", "ACT-L-LES002")
    path = tmp_path / "learner.json"
    save_learner_state(pin, path)
    rec = next_recommendation(load_learner_state(path), policy)
    assert rec["action_id"] == "ACT-L-LES002" and rec["recommended_by_educator"]
    assert pin["educator_audit"][0]["timestamp"]
    blocked = guide(pin, "block", "ACT-L-LES002")
    assert next_recommendation(blocked, policy)["action_id"] != "ACT-L-LES002"
    locked = guide(state, "pin", "ACT-L-LES007")
    assert next_recommendation(locked, policy)["action_id"] != "ACT-L-LES007"
    ended = {**pin, "learning_attempt_count": 60, "learning_status": "terminated"}
    assert next_recommendation(ended, policy)["action_id"] == "FINAL001"
    assert not next_recommendation(state, policy)["recommended_by_educator"]
    remedial = guide(state, "remediate", "variables_types")
    assert next_recommendation(remedial, policy)["recommended_by_educator"]


def test_config_is_live_and_cycle_rejected(monkeypatch, tmp_path):
    value = settings.curriculum_settings()
    monkeypatch.setattr(settings, "CONFIG_FILE", tmp_path / "settings.json")
    updated = deepcopy(value)
    updated["prerequisites"]["conditionals"] = []
    updated["confirmed_by_educator"] = True
    settings.save_settings(updated)
    assert check_eligibility(
        {"activity_id": "LES004"}, initialize_learner_state("STU033")
    )
    updated["prerequisites"]["variables_types"] = ["loops"]
    with pytest.raises(ValueError, match="cycle"):
        settings.save_settings(updated)
    assert settings.curriculum_settings()["prerequisites"]["variables_types"] == []
