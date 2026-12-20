import pytest
from src.api import (
    check_eligibility,
    initialize_learner_state,
    get_assessment_questions,
    score_assessment_by_id,
    update_learner_state,
)
from src.content.enrichment import extension_bank, validate_extensions
from src.simulator import LearningEnv


def test_challenge_requires_readiness_and_charges_one_attempt():
    s = initialize_learner_state("STU040")
    form = {"activity_id": "CH001", "activity_type": "challenge"}
    assert not check_eligibility(form, s)
    s["completed_lessons"] = ["LES001"]
    s["completed_activities"] = ["LES001"]
    s["skills"]["variables_types"].update(
        mastery=0.8, evidence_count=6, has_evidence=True
    )
    assert check_eligibility(form, s)
    questions = get_assessment_questions("CH001", student_view=True)
    assert len(questions) == 2 and all(
        "correct_answer" not in q and "explanation" not in q for q in questions
    )
    result = score_assessment_by_id("CH001", {})
    after = update_learner_state(
        s, "CH001", "ATT-STU040-0001", "challenge", result, "CH001", {}
    )
    assert (
        after["learning_attempt_count"] == 1
        and after["skills"]["variables_types"]["evidence_count"] == 8
    )
    assert not check_eligibility(form, after)
    assert not check_eligibility(form, {**s, "learning_attempt_count": 60})


def test_checkpoint_new_items_and_evidence():
    env = LearningEnv()
    obs, _ = env.reset(seed=33)
    env.step("ACT-L-LES001")
    obs, *_ = env.step("ACT-E-EX001")
    assert "CP001" in obs["eligible_actions"]
    new, _, _, _, info = env.step("CP001")
    assert info["signals"]["budget_cost"] == 1
    assert (
        new["skills"]["variables_types"]["evidence_count"]
        == obs["skills"]["variables_types"]["evidence_count"] + 2
    )
    assert "CP001" not in new["eligible_actions"]
    with pytest.raises(ValueError):
        validate_extensions(extension_bank(), {"CPQ001"})
