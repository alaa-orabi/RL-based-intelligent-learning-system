"""Shared Q-learning training loop using the Person 3 learner simulator."""

from __future__ import annotations

import math
import random

from src.rl.adaptive import candidate_actions
from src.rl.config import DEFAULT_REWARD_CONFIG, RewardConfig
from src.rl.policy import QLearningPolicy, calculate_reward, observation_state_key
from src.simulator import PROFILE_NAMES, LearningEnv


def train_q_learning(
    episodes: int = 3000,
    seed: int = 0,
    reward_config: RewardConfig = DEFAULT_REWARD_CONFIG,
    learning_rate: float = 0.15,
    discount_factor: float = 0.98,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay: float = 0.9988,
    feature_mode: str = "full",
) -> tuple[QLearningPolicy, dict]:
    """Train tabular Q-learning over reproducible simulated learner episodes."""
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    for name, value in (
        ("learning_rate", learning_rate),
        ("discount_factor", discount_factor),
        ("epsilon_start", epsilon_start),
        ("epsilon_end", epsilon_end),
        ("epsilon_decay", epsilon_decay),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number")
    if not 0 < learning_rate <= 1:
        raise ValueError("learning_rate must be in (0, 1]")
    if not 0 <= discount_factor <= 1:
        raise ValueError("discount_factor must be in [0, 1]")
    if not 0 <= epsilon_end <= epsilon_start <= 1:
        raise ValueError(
            "epsilon values must satisfy 0 <= epsilon_end <= epsilon_start <= 1"
        )
    if not 0 < epsilon_decay <= 1:
        raise ValueError("epsilon_decay must be in (0, 1]")

    if seed < 0 or seed + episodes > 100_000:
        raise ValueError("Training seeds must lie in [0, 100000).")
    env = LearningEnv(seed=seed, record_trajectory=False)
    action_table = env.action_table
    q_values: dict[str, dict[str, float]] = {}
    rng = random.Random(seed)
    epsilon = epsilon_start
    episode_returns = []
    completed_episodes = 0

    for episode_index in range(episodes):
        profile = PROFILE_NAMES[episode_index % len(PROFILE_NAMES)]
        observation, _ = env.reset(profile=profile, seed=seed + episode_index)
        done = False
        total_reward = 0.0
        while not done:
            state_key = observation_state_key(observation, action_table, feature_mode)
            eligible = candidate_actions(observation, action_table, feature_mode)
            state_values = q_values.setdefault(state_key, {})
            if rng.random() < epsilon:
                action = rng.choice(eligible)
            else:
                max_q = max(state_values.get(candidate, 0.0) for candidate in eligible)
                best_actions = [
                    candidate
                    for candidate in eligible
                    if state_values.get(candidate, 0.0) == max_q
                ]
                action = rng.choice(best_actions)

            next_observation, _, terminated, truncated, info = env.step(action)
            reward = calculate_reward(info["signals"], next_observation, reward_config)
            total_reward += reward
            done = terminated or truncated

            old_value = state_values.get(action, 0.0)
            if done:
                target = reward
            else:
                next_key = observation_state_key(
                    next_observation, action_table, feature_mode
                )
                next_values = q_values.get(next_key, {})
                target = reward + discount_factor * max(
                    next_values.get(candidate, 0.0)
                    for candidate in candidate_actions(
                        next_observation, action_table, feature_mode
                    )
                )
            state_values[action] = old_value + learning_rate * (target - old_value)
            observation = next_observation

        episode_returns.append(total_reward)
        completed_episodes += 1
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

    policy = QLearningPolicy(
        q_values, action_table, reward_config, feature_mode=feature_mode
    )
    metrics = {
        "episodes": completed_episodes,
        "states": len(q_values),
        "mean_return": sum(episode_returns) / len(episode_returns),
        "final_epsilon": epsilon,
    }
    policy.set_training_metadata(
        {
            "algorithm": "tabular_q_learning",
            "seed": seed,
            "episodes": episodes,
            "profiles": list(PROFILE_NAMES),
            "learning_rate": learning_rate,
            "discount_factor": discount_factor,
            "epsilon_start": epsilon_start,
            "epsilon_end": epsilon_end,
            "epsilon_decay": epsilon_decay,
            "reward_config": reward_config.to_dict(),
            "metrics": metrics,
        }
    )
    return policy, metrics
