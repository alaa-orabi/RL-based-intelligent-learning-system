"""Tests for the Person 5 baselines and evaluation script."""
import importlib.util
from pathlib import Path

import pytest

from src.baselines import FixedSequencePolicy, RuleBasedPolicy
from src.simulator import PROFILE_NAMES, LearningEnv, run_episode

_SPEC = importlib.util.spec_from_file_location(
    "evaluate_policies", Path(__file__).resolve().parents[1] / "scripts" / "evaluate_policies.py")
evaluate_policies = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(evaluate_policies)


@pytest.mark.parametrize("policy_class", [FixedSequencePolicy, RuleBasedPolicy])
@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_baselines_finish_episodes_with_only_eligible_actions(policy_class, profile):
    # The environment raises InvalidActionError for any non-eligible action.
    trajectory = run_episode(LearningEnv(), policy_class(), profile=profile, seed=1_000_000)
    assert trajectory["outcome"]["termination_reason"] in evaluate_policies.REASONS


@pytest.mark.parametrize("policy_class", [FixedSequencePolicy, RuleBasedPolicy])
def test_baselines_are_reproducible(policy_class):
    first = run_episode(LearningEnv(), policy_class(), profile="beginner", seed=1_000_001)
    second = run_episode(LearningEnv(), policy_class(), profile="beginner", seed=1_000_001)
    assert first["steps"] == second["steps"]


def test_evaluation_runs_all_policies_on_same_learners():
    policies = {"fixed_sequence": FixedSequencePolicy, "rule_based": RuleBasedPolicy}
    summary, episodes = evaluate_policies.evaluate(policies, episodes=2, start_seed=1_000_000)
    assert len(episodes) == 2 * 2 * len(PROFILE_NAMES)
    seeds_by_policy = {
        name: sorted((r["profile"], r["seed"]) for r in episodes if r["policy"] == name)
        for name in policies
    }
    assert seeds_by_policy["fixed_sequence"] == seeds_by_policy["rule_based"]
    assert {r["profile"] for r in summary} == set(PROFILE_NAMES) | {"all"}
    for row in summary:
        assert 0.0 <= row["pass_rate"] <= 1.0
        assert row["pass_rate_ci_low"] <= row["pass_rate"] <= row["pass_rate_ci_high"]


def test_evaluation_rejects_seeds_that_overlap_training():
    with pytest.raises(ValueError, match="Evaluation seeds"):
        evaluate_policies.evaluate({"fixed_sequence": FixedSequencePolicy}, episodes=1, start_seed=0)


def test_wilson_interval_bounds():
    low, high = evaluate_policies.wilson_interval(50, 100)
    assert 0.40 < low < 0.50 < high < 0.60
    assert evaluate_policies.wilson_interval(0, 0) == (0.0, 0.0)
