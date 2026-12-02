"""Unit tests for Beta-inspired mastery estimation."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.learner.mastery import (  # noqa: E402
    estimate_mastery, initialize_skill_state, mastery_status, update_mastery,
)


def test_initial_skill_state_is_prior_only_not_assessed():
    state = initialize_skill_state()
    assert state == {
        "alpha": 1.0, "beta": 1.0, "mastery": 0.5,
        "evidence_count": 0, "has_evidence": False, "mastery_status": None,
    }


def test_estimate_mastery_beta_mean():
    assert estimate_mastery(1, 1) == 0.5
    assert estimate_mastery(3, 7) == 0.3
    assert estimate_mastery(7, 3) == 0.7


@pytest.mark.parametrize("alpha,beta", [(0, 1), (1, 0), (-1, 2), (1, float("inf"))])
def test_estimate_mastery_rejects_invalid_parameters(alpha, beta):
    with pytest.raises(ValueError):
        estimate_mastery(alpha, beta)


def test_estimate_mastery_rejects_non_numeric_parameters():
    with pytest.raises(TypeError):
        estimate_mastery("1", 1)


def test_update_mastery_adds_weighted_evidence_without_mutating_input():
    initial = initialize_skill_state()
    updated = update_mastery(initial, 1.0)
    assert initial["evidence_count"] == 0
    assert updated["alpha"] == 2.0
    assert updated["beta"] == 1.0
    assert updated["mastery"] == pytest.approx(2 / 3)
    assert updated["evidence_count"] == 1
    assert updated["has_evidence"] is True
    assert updated["mastery_status"] == "Developing"


def test_update_mastery_handles_zero_and_partial_scores():
    state = initialize_skill_state()
    state = update_mastery(state, 0.0)
    assert state["alpha"] == 1.0
    assert state["beta"] == 2.0
    assert state["mastery"] == pytest.approx(1 / 3)
    assert state["mastery_status"] == "Weak"

    state = update_mastery(state, 0.5, weight=2.0)
    assert state["alpha"] == 2.0
    assert state["beta"] == 3.0
    assert state["evidence_count"] == 2


@pytest.mark.parametrize("score", [-0.01, 1.01, float("nan"), float("inf")])
def test_update_mastery_rejects_out_of_range_scores(score):
    with pytest.raises(ValueError):
        update_mastery(initialize_skill_state(), score)


def test_update_mastery_rejects_invalid_weight():
    with pytest.raises(ValueError):
        update_mastery(initialize_skill_state(), 0.5, weight=0)


def test_mastery_status_boundaries():
    assert mastery_status(0.0) == "Weak"
    assert mastery_status(0.3999) == "Weak"
    assert mastery_status(0.40) == "Developing"
    assert mastery_status(0.6999) == "Developing"
    assert mastery_status(0.70) == "Proficient"
    assert mastery_status(0.8499) == "Proficient"
    assert mastery_status(0.85) == "Mastered"
    assert mastery_status(1.0) == "Mastered"


def test_mastery_status_handles_floating_point_precision():
    import math

    boundaries = [
        (0.40, "Developing"),
        (0.70, "Proficient"),
        (0.85, "Mastered"),
    ]

    for threshold, expected_status in boundaries:
        slightly_below = math.nextafter(threshold, 0.0)

        assert mastery_status(slightly_below) == expected_status

    state = initialize_skill_state()

    state["alpha"] = 40.0
    state["beta"] = 60.0
    state["mastery"] = 0.40
    state["evidence_count"] = 98
    state["has_evidence"] = True
    state["mastery_status"] = "Developing"

    updated = update_mastery(state, 0.40)

    assert updated["mastery"] == pytest.approx(0.40)
    assert updated["mastery_status"] == "Developing"
