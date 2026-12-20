from src.rl import RewardConfig
from src.rl.policy import calculate_reward
from src.rl.training import train_q_learning
from src.baselines.click_through import click_through
from src.simulator import LearningEnv


def test_prior_exposures_have_diminishing_reward():
    s = dict(
        mastery_delta={"loops": 0.0},
        score=1,
        newly_completed=True,
        budget_cost=1,
        prior_visits=0,
    )
    base = calculate_reward(s, {}, RewardConfig())
    assert base <= 0
    assert calculate_reward({**s, "prior_visits": 3}, {}, RewardConfig()) < base


def test_click_through_cannot_beat_trained_policy_on_fixed_learners():
    policy, _ = train_q_learning(episodes=8, seed=1300)

    def finishes(agent):
        env = LearningEnv(record_trajectory=False)
        result = 0
        for seed in range(1_950_000, 1_950_008):
            obs, _ = env.reset("intermediate", seed)
            while True:
                obs, _, done, truncated, info = env.step(agent(obs))
                if done or truncated:
                    result += int(info["termination_reason"] == "course_completed")
                    break
        return result

    assert finishes(policy) > finishes(click_through)
