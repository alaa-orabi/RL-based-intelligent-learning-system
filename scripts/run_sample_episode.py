"""Run one complete simulated episode and print a readable summary (Person 3).

Usage (from the project root):
    python scripts/run_sample_episode.py --profile beginner --seed 0 --policy heuristic
    python scripts/run_sample_episode.py --profile advanced --policy random --out outputs/episode.json

Policies are demonstration policies only (see src/simulator/demo_policies.py).
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.simulator import (  # noqa: E402
    PROFILE_NAMES, FirstEligiblePolicy, GapTargetingDemoPolicy, LearningEnv, RandomPolicy,
    run_episode, validate_trajectory, write_trajectory,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", choices=PROFILE_NAMES, default="beginner")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--policy", choices=("heuristic", "random", "first"), default="heuristic")
    parser.add_argument("--out", help="optional path to write the trajectory JSON")
    args = parser.parse_args()

    env = LearningEnv(profile=args.profile, seed=args.seed)
    if args.policy == "heuristic":
        policy = GapTargetingDemoPolicy(env.action_table)
    elif args.policy == "random":
        policy = RandomPolicy(seed=args.seed)
    else:
        policy = FirstEligiblePolicy()

    trajectory = run_episode(env, policy, profile=args.profile, seed=args.seed)
    validate_trajectory(trajectory)

    meta, outcome = trajectory["metadata"], trajectory["outcome"]
    print(f"Episode {meta['episode_id']}  profile={meta['profile_name']}  seed={meta['seed']}  policy={args.policy}")
    diag = trajectory["diagnostic"]
    print(f"Diagnostic score: {diag['score']:.2f}  per-skill: "
          + ", ".join(f"{k}={v:.2f}" for k, v in diag["skill_scores"].items()))
    print("-" * 78)
    for step in trajectory["steps"]:
        score = step["result"]["score"]
        shown = "  -  " if score is None else f"{score:.2f}"
        mastery = " ".join(f"{k[:4]}={v:.2f}" for k, v in step["signals"]["mastery_after"].items())
        print(f"{step['step_index']:>3}  {step['action_id']:<14} score={shown}  "
              f"cost={step['signals']['budget_cost']}  est[{mastery}]")
    print("-" * 78)
    print(f"Outcome: {outcome['termination_reason']}  steps={outcome['num_steps']}  "
          f"attempts_used={outcome['attempts_used']}/60  course_completed={outcome['course_completed']}")
    if outcome["final_assessment"]:
        final = outcome["final_assessment"]
        print(f"Final: {final['percentage']:.1f}%  passed={final['passed']}  mode={final['mode']}")
    print("Trajectory validation: OK")
    if args.out:
        print(f"Written: {write_trajectory(trajectory, args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
