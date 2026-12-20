"""Train and save the main tabular Q-learning policy.

Usage:
    python scripts/train_rl_policy.py --episodes 3000 --seed 0
    python scripts/train_rl_policy.py --episodes 1000 --reward-mastery-gain 12 --output outputs/experimental_policy.json
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rl.config import DEFAULT_REWARD_CONFIG, RewardConfig  # noqa: E402
from src.rl.policy import DEFAULT_POLICY_PATH  # noqa: E402
from src.rl.training import train_q_learning  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DEFAULT_POLICY_PATH)
    parser.add_argument("--learning-rate", type=float, default=0.15)
    parser.add_argument("--discount-factor", type=float, default=0.98)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=float, default=0.9988)
    for name, default in DEFAULT_REWARD_CONFIG.to_dict().items():
        parser.add_argument(f"--reward-{name.replace('_', '-')}", type=float, default=default)
    args = parser.parse_args()

    reward_config = RewardConfig(
        mastery_gain=args.reward_mastery_gain,
        score=args.reward_score,
        newly_completed=args.reward_newly_completed,
        budget_cost=args.reward_budget_cost,
        final_pass=args.reward_final_pass,
        final_fail=args.reward_final_fail,
    )
    policy, metrics = train_q_learning(
        episodes=args.episodes,
        seed=args.seed,
        reward_config=reward_config,
        learning_rate=args.learning_rate,
        discount_factor=args.discount_factor,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay=args.epsilon_decay,
    )
    output = policy.save(args.output)
    print(f"Algorithm: tabular Q-learning")
    print(f"Training: {metrics['episodes']} episodes; {metrics['states']} states")
    print(f"Mean episode return: {metrics['mean_return']:.3f}")
    print(f"Final epsilon: {metrics['final_epsilon']:.3f}")
    print(f"Training metadata saved: seed={args.seed}, episodes={args.episodes}")
    print(f"Reward configuration: {reward_config.to_dict()}")
    print(f"Saved policy: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
