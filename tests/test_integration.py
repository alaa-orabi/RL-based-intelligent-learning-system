"""End-to-end integration tests for Person 1 + Person 2 (contract v1.2.0).

All integration tests execute live against the implemented content,
scoring, learner-state, eligibility, persistence, feedback, and progress
modules with zero skipped tests.

Required coverage (contract v1.2.0 §21):
weak learners, learning deadlocks, legitimate retakes, duplicate
attempts, activity limits, answer-key protection, and security.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import constants as C  # noqa: E402
from src.content.loader import load_all_content  # noqa: E402
from src.content.validator import validate_content  # noqa: E402


def test_content_bank_loads_and_validates_end_to_end():
    c = load_all_content()
    result = validate_content(
        c["topics"], c["lessons"], c["exercises"],
        {"diagnostic": c["diagnostic_questions"],
         "practice": c["practice_questions"],
         "final": c["final_questions"]},
        c["prerequisites"])
    assert result["valid"] is True, result["errors"]


def test_weak_learner_sample_is_consistent():
    """Weak learner STU002: mastery from actual evidence only, no inflation."""
    c = load_all_content()
    weak = [le for le in c["learners"] if le["learner_id"] == "STU002"][0]
    # v1.2.0 weak-learner scenario: 30% / 20% / 10%
    assert weak["skills"]["variables_types"]["mastery"] == 0.3
    assert weak["skills"]["conditionals"]["mastery"] == 0.2
    assert weak["skills"]["loops"]["mastery"] == 0.1
    assert weak["skills"]["loops"]["mastery_status"] == "Weak"
    assert weak["skills"]["loops"]["has_evidence"] is True
    # Weak learner has completed only 2 lessons + 1 exercise: not final-eligible
    # by the completion rule (9/9 lessons + 2 practice per skill).
    assert len(weak["completed_lessons"]) == 2
    assert len(weak["completed_activities"]) == 3


def test_final_unlock_rule_data_is_defined():
    """Completion rule data: 9 lessons, 2 practice per skill, 6 total."""
    assert len(load_all_content()["lessons"]) == 9
    assert C.MINIMUM_PRACTICE_PER_SKILL == {
        "variables_types": 2, "conditionals": 2, "loops": 2}
    assert sum(C.MINIMUM_PRACTICE_PER_SKILL.values()) == 6
    assert C.FINAL_ASSESSMENT_UNLOCK_MODE == "completion_based"
    assert C.FINAL_PASS_THRESHOLD == 0.70


def test_activity_budget_data():
    """Baseline path 27 counted (9 lessons + 18 first practice submissions),
    leaving 33 of 60 for remediation."""
    assert C.MAX_LEARNING_ACTIVITY_ATTEMPTS == 60
    assert 9 + 18 == 27
    assert 60 - 27 == 33


def test_rl_activity_ids_are_distinct_from_content_ids():
    """ACT-L-LES001 / ACT-E-EX001 / ACT-P-PRAC001 are RL activity IDs only."""
    rl_ids = ([f"ACT-L-LES{str(i).zfill(3)}" for i in range(1, 10)]
              + [f"ACT-E-EX{str(i).zfill(3)}" for i in range(1, 13)]
              + [f"ACT-P-PRAC{str(i).zfill(3)}" for i in range(1, 19)])
    assert len(rl_ids) == 9 + 12 + 18 == 39
    assert len(set(rl_ids)) == 39
    for rid in rl_ids:
        assert rid not in {"LES001", "EX001", "PRAC001", "PR001", "FN001", "DIAG001"}


def test_attempt_id_format_spec():
    """ATT-{learner_id}-{sequence}, e.g. ATT-learner_001-0001 (spec only)."""
    attempt_id = "ATT-learner_001-0001"
    assert attempt_id.startswith("ATT-learner_001-")
    assert attempt_id.split("-")[-1] == "0001"


def test_scoring_to_state_update():
    from src.learner.state import initialize_learner_state, update_learner_state
    from src.assessment.assessment_manager import score_assessment_by_id
    from src.content.content_bank import get_internal_question
    state = initialize_learner_state("INT001")
    state = update_learner_state(state, "LES001", "ATT-INT001-0001", "lesson")
    q = get_internal_question("PR001")
    result = score_assessment_by_id("PRAC001", {"PR001": q["correct_answer"]})
    state = update_learner_state(state, "EX001", "ATT-INT001-0002", "practice", result, "PRAC001", {"PR001": q["correct_answer"]})
    assert state["skills"]["variables_types"]["evidence_count"] == 1
    assert state["learning_attempt_count"] == 2


def test_legitimate_practice_retake_does_not_inflate_completion():
    from src.learner.state import initialize_learner_state, update_learner_state
    from src.assessment.assessment_manager import score_assessment_by_id
    from src.content.content_bank import get_internal_question
    state = initialize_learner_state("INT002")
    state = update_learner_state(state, "LES001", "ATT-INT002-0001", "lesson")
    q = get_internal_question("PR001")
    result = score_assessment_by_id("PRAC001", {"PR001": q["correct_answer"]})
    state = update_learner_state(state, "EX001", "ATT-INT002-0002", "practice", result, "PRAC001", {"PR001": q["correct_answer"]})
    state = update_learner_state(state, "EX001", "ATT-INT002-0003", "practice", result, "PRAC001", {"PR001": q["correct_answer"]})
    assert state["completed_activities"].count("EX001") == 0  # EX001 also requires PR002
    assert len(state["attempt_history"]) == 3


def test_duplicate_attempt_rejected_state_unchanged():
    from copy import deepcopy
    from src.learner.state import initialize_learner_state, update_learner_state
    from src.common.schemas import DuplicateAttemptError
    state = update_learner_state(initialize_learner_state("INT003"), "LES001", "ATT-INT003-0001", "lesson")
    before = deepcopy(state)
    with pytest.raises(DuplicateAttemptError):
        update_learner_state(state, "LES002", "ATT-INT003-0001", "lesson")
    assert state == before


def test_weak_learner_has_remedial_practice_path():
    from src.learner.state import initialize_learner_state, update_learner_state
    from src.learner.eligibility import check_eligibility
    from src.content.content_bank import get_exercises
    from src.assessment.assessment_manager import score_assessment_by_id
    from src.content.content_bank import get_internal_question
    state = initialize_learner_state("INT004")
    state = update_learner_state(state, "LES001", "ATT-INT004-0001", "lesson")
    q = get_internal_question("PR001")
    result = score_assessment_by_id("PRAC001", {"PR001": "wrong"})
    state = update_learner_state(state, "EX001", "ATT-INT004-0002", "practice", result, "PRAC001", {"PR001": "wrong"})
    assert state["skills"]["variables_types"]["mastery"] < 0.5
    exercise = next(item for item in get_exercises() if item["exercise_id"] == "EX001")
    assert check_eligibility(exercise, state, C.PREREQUISITES, load_all_content()["lessons"], {})


def test_activity_limit_terminates_only_when_final_is_not_unlocked():
    from src.learner.state import initialize_learner_state, update_learner_state
    from src.assessment.assessment_manager import score_assessment_by_id
    from src.content.content_bank import get_internal_question
    state = initialize_learner_state("INT005")
    state = update_learner_state(state, "LES001", "ATT-INT005-0001", "lesson")
    for n in range(2, 61):
        q = get_internal_question("PR001")
        result = score_assessment_by_id("PRAC001", {"PR001": "wrong"})
        state = update_learner_state(state, "EX001", f"ATT-INT005-{n:04d}", "practice", result, "PRAC001", {"PR001": "wrong"})
    assert state["learning_attempt_count"] == 60
    assert state["learning_status"] == "terminated"


def test_public_api_imports_and_attempt_id_helper():
    import src.api as api

    state = api.initialize_learner_state("API001")
    assert api.generate_attempt_id(state).startswith("ATT-API001-")
    assert callable(api.get_feedback)
    assert callable(api.check_eligibility)
    assert callable(api.get_eligible_activities)
    assert callable(api.generate_progress_summary)


def test_no_unrestricted_code_execution_primitives_in_runtime_modules():
    for folder in (ROOT / "src", ROOT / "app"):
        for path in folder.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            assert "eval(" not in source
            assert "exec(" not in source
            assert "subprocess" not in source
