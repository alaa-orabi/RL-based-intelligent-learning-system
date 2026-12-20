"""Shared schema and constant compatibility tests."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import constants as C  # noqa: E402
from src.common import schemas  # noqa: E402


def test_schema_version_is_1_3_0():
    assert C.SCHEMA_VERSION == "1.3.0"
    assert schemas.SCHEMA_VERSION == "1.3.0"


def test_constants():
    assert C.MASTERY_PRIOR_ALPHA == 1.0
    assert C.MASTERY_PRIOR_BETA == 1.0
    assert C.MASTERY_EVIDENCE_WEIGHT == 1.0
    assert C.PREREQUISITE_MASTERY_THRESHOLD == 0.70
    assert C.MASTERY_THRESHOLD_WEAK == 0.40
    assert C.MASTERY_THRESHOLD_DEVELOPING == 0.70
    assert C.MASTERY_THRESHOLD_PROFICIENT == 0.85
    assert C.FINAL_PASS_THRESHOLD == 0.70
    assert C.FINAL_ASSESSMENT_UNLOCK_MODE == "completion_based"
    assert C.MINIMUM_PRACTICE_PER_SKILL == {
        "variables_types": 2, "conditionals": 2, "loops": 2}
    assert C.MAX_LEARNING_ACTIVITY_ATTEMPTS == 60
    assert C.ALLOW_LESSON_REVIEWS is True
    assert C.ALLOW_PRACTICE_RETAKES is True
    assert C.ALLOW_DIAGNOSTIC_RETAKE is False
    assert C.ALLOW_FINAL_RETAKE is False
    assert C.FINAL_FEEDBACK_MODE == "aggregate_only"
    assert C.PREREQUISITES == {
        "variables_types": [],
        "conditionals": ["variables_types"],
        "loops": ["variables_types", "conditionals"],
    }


def test_mastery_status_labels_exact():
    assert C.MASTERY_STATUSES == ("Weak", "Developing", "Proficient", "Mastered")
    assert C.NOT_YET_ASSESSED_LABEL == "Not yet assessed"


def test_sample_learner_zero_evidence():
    data = json.loads((ROOT / "data/learners/sample_learner.json").read_text())
    assert data["learners"][0]["learner_id"] == "STU001"
    for skill, state in data["learners"][0]["skills"].items():
        assert state == {
            "alpha": 1.0,
            "beta": 1.0,
            "mastery": 0.5,
            "evidence_count": 0,
            "has_evidence": False,
            "mastery_status": None,
        }, skill
    assert data["learners"][0]["schema_version"] == "1.3.0"
    assert data["learners"][0]["learning_attempt_count"] == 0


def test_weak_sample_learner_mastery_is_beta_consistent():
    """Weak learner mastery must equal alpha/(alpha+beta); status from thresholds."""
    data = json.loads((ROOT / "data/learners/sample_learner.json").read_text())
    weak = data["learners"][1]
    assert weak["learner_id"] == "STU002"
    for skill, state in weak["skills"].items():
        expected = state["alpha"] / (state["alpha"] + state["beta"])
        assert abs(state["mastery"] - round(expected, 4)) < 1e-9, skill
        assert state["has_evidence"] is True
        assert state["evidence_count"] == int(state["alpha"] + state["beta"] - 2)
        if state["mastery"] < 0.40:
            assert state["mastery_status"] == "Weak"
        elif state["mastery"] < 0.70:
            assert state["mastery_status"] == "Developing"
    # v1.2.0 weak-learner scenario: 30% / 20% / 10% mastery
    assert weak["skills"]["variables_types"]["mastery"] == 0.3
    assert weak["skills"]["conditionals"]["mastery"] == 0.2
    assert weak["skills"]["loops"]["mastery"] == 0.1
    assert all(s["alpha"] >= C.MASTERY_PRIOR_ALPHA and s["beta"] >= C.MASTERY_PRIOR_BETA for s in weak["skills"].values())
    assert all(s["mastery_status"] == "Weak" for s in weak["skills"].values())

    from src.learner.persistence import _validate_state
    for sample in data["learners"]:
        _validate_state(sample)


def test_all_public_api_functions_are_implemented_and_importable():
    import src.api as api
    expected = [
        "get_topics", "get_learning_outcome", "get_lessons", "get_exercises",
        "score_answer", "score_assessment", "initialize_skill_state",
        "estimate_mastery", "update_mastery", "identify_gaps",
        "initialize_learner_state", "update_learner_state", "save_learner_state",
        "load_learner_state", "get_feedback", "check_eligibility",
        "get_eligible_activities", "generate_progress_summary",
    ]
    for name in expected:
        assert callable(getattr(api, name))


def test_stateful_modules_no_longer_contain_phase_placeholders():
    for rel in (
        "src/learner/state.py", "src/learner/eligibility.py",
        "src/learner/persistence.py", "src/progress/summary.py",
        "src/assessment/feedback.py", "app/pages/progress_dashboard.py",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "Not implemented" not in text
        assert "_not_implemented" not in text
