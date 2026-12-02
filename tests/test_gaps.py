"""Unit tests for knowledge-gap identification."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.constants import SKILL_IDS  # noqa: E402
from src.learner.gaps import identify_gaps  # noqa: E402
from src.learner.mastery import initialize_skill_state, update_mastery  # noqa: E402


def _learner_state():
    return {
        "learner_id": "STU-TEST",
        "skills": {skill: initialize_skill_state() for skill in SKILL_IDS},
    }


def test_zero_evidence_skills_are_gaps_even_with_prior_mean_half():
    gaps = identify_gaps(_learner_state())
    assert len(gaps) == 3
    assert all(g["reason"] == "no evidence" for g in gaps)
    assert all(g["mastery"] == 0.5 and g["status"] is None for g in gaps)


def test_evidenced_mastery_at_or_above_threshold_is_not_a_gap():
    state = _learner_state()
    state["skills"]["variables_types"] = update_mastery(
        state["skills"]["variables_types"], 1.0, weight=10.0
    )
    gaps = identify_gaps(state)
    assert "variables_types" not in {g["skill_id"] for g in gaps}


def test_gaps_sorted_weakest_first_with_severity_and_reason():
    state = _learner_state()
    state["skills"]["variables_types"] = update_mastery(
        state["skills"]["variables_types"], 0.0, weight=4.0
    )
    state["skills"]["conditionals"] = update_mastery(
        state["skills"]["conditionals"], 0.5
    )
    gaps = identify_gaps(state)
    assert [g["skill_id"] for g in gaps] == [
        "variables_types", "conditionals", "loops"
    ]
    assert gaps[0]["severity"] == "high"
    assert gaps[0]["reason"] == "below threshold"
    assert gaps[1]["reason"] == "below threshold"
    assert gaps[2]["reason"] == "no evidence"


def test_missing_skill_is_explicit_error():
    state = _learner_state()
    del state["skills"]["loops"]
    with pytest.raises(ValueError, match="missing skill: loops"):
        identify_gaps(state)


def test_invalid_threshold_rejected():
    with pytest.raises(ValueError):
        identify_gaps(_learner_state(), threshold=1.5)


def test_gap_threshold_floating_point_consistency():
    import math
    from src.learner.mastery import mastery_status

    cases = [
        (0.3999, "high"),
        (math.nextafter(0.40, 0.0), "medium"),
        (0.40, "medium"),
        (0.6999, "medium"),
        (math.nextafter(0.70, 0.0), None),
        (0.70, None),
    ]

    for mastery, expected_severity in cases:

        state = _learner_state()

        state["skills"]["variables_types"].update({
            "alpha": mastery * 100,
            "beta": (1 - mastery) * 100,
            "mastery": mastery,
            "has_evidence": True,
            "evidence_count": 98,
            "mastery_status": mastery_status(mastery),
        })

        gap = next(
            (
                item for item in identify_gaps(state)
                if item["skill_id"] == "variables_types"
            ),
            None,
        )

        if expected_severity is None:
            assert gap is None
        else:
            assert gap is not None
            assert gap["severity"] == expected_severity
