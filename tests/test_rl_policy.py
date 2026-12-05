"""Focused tests for the Person 4 Q-learning policy and training workflow."""
import json

import pytest

from src.rl.config import RewardConfig
from src.rl.policy import (
    QLearningPolicy,
    calculate_reward,
    observation_state_key,
    recommend_next_activity,
)
from src.rl.training import train_q_learning
from src.simulator import FINAL_ACTION_ID, LearningEnv


def test_policy_selects_only_an_eligible_action():
    env = LearningEnv(seed=1)
    observation, _ = env.reset()
    state_key = observation_state_key(observation, env.action_table)
    q_values = {state_key: {action: 1.0 for action in observation["eligible_actions"]}}
    q_values[state_key]["ACT-L-LES009"] = 100.0
    policy = QLearningPolicy(q_values, env.action_table)

    assert policy(observation) in observation["eligible_actions"]


def test_reward_uses_configurable_observable_signals():
    signals = {
        "mastery_delta": {"skill": 0.1},
        "score": 0.8,
        "newly_completed": True,
        "budget_cost": 2,
    }
    config = RewardConfig(mastery_gain=2, score=0.5, newly_completed=1, budget_cost=0.25)
    reward = calculate_reward(signals, {"final_assessment": None}, config)
    assert reward == pytest.approx(0.2 + 0.4 + 1 - 0.5)


def test_short_training_saves_and_reloads_a_usable_policy(tmp_path):
    policy, metrics = train_q_learning(episodes=3, seed=4)
    path = policy.save(tmp_path / "policy.json")
    loaded = QLearningPolicy.load(path)
    observation, _ = LearningEnv(seed=3).reset()

    assert metrics["episodes"] == 3
    assert metrics["states"] > 0
    assert loaded(observation) in observation["eligible_actions"]
    assert json.loads(path.read_text(encoding="utf-8"))["algorithm"] == "tabular_q_learning"


def test_application_recommendation_is_eligible_for_current_learner():
    env = LearningEnv(seed=2)
    env.reset()
    recommendation = recommend_next_activity(env._state, QLearningPolicy({}))

    assert recommendation is not None
    assert recommendation["action_id"] in env._observation["eligible_actions"]
    assert recommendation["title"]


def test_application_recommendation_handles_unlocked_final_assessment():
    env = LearningEnv(profile="advanced", seed=0)
    observation, _ = env.reset()
    while FINAL_ACTION_ID not in observation["eligible_actions"]:
        non_final = [action for action in observation["eligible_actions"] if action != FINAL_ACTION_ID]
        observation, _, terminated, truncated, _ = env.step(non_final[0])
        assert not terminated and not truncated
    state_key = observation_state_key(observation, env.action_table)
    policy = QLearningPolicy(
        {state_key: {FINAL_ACTION_ID: 1.0}},
        env.action_table,
    )
    recommendation = recommend_next_activity(env._state, policy)

    assert recommendation is not None
    assert recommendation["action_id"] in env._observation["eligible_actions"]
    assert recommendation["action_type"] == "final"
    assert recommendation["title"] == "Final Assessment"


def test_training_rejects_invalid_episode_count():
    with pytest.raises(ValueError, match="episodes"):
        train_q_learning(episodes=0)
