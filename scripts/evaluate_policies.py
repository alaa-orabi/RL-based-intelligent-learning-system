"""Evaluate the two RL policies and the two baselines on the SAME learners (Person 5).

Usage (from the project root):
    python scripts/evaluate_policies.py
    python scripts/evaluate_policies.py --episodes 100 --output-dir outputs/evaluation

Fairness rules enforced here:
  * every policy is run on exactly the same (profile, seed) learners;
  * evaluation seeds start at 1,000,000, far from the training seeds (0..2999);
  * policies only see the agent-visible observation.

Outputs (in --output-dir):
  summary.csv / summary.json   one row per (policy, profile) + an "all" row per policy
  episodes.csv                 one row per episode (full detail, for checking)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.final_eval.metrics import measure_episode, extra_summary
from src.baselines import FixedSequencePolicy, RuleBasedPolicy  # noqa: E402
from src.rl import QLearningPolicy  # noqa: E402
from src.simulator import PROFILE_NAMES, LearningEnv  # noqa: E402

DEFAULT_EVAL_SEED = 1_000_000
MIN_EVAL_SEED = 1_000_000  # training uses seeds 0..99999 at most (handoff proposal D5)
REASONS = (
    "course_completed",
    "final_failed",
    "exit_evaluation_completed",
    "no_eligible_actions",
    "max_steps_reached",
)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a pass rate."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def build_policies(main_path: Path, alternative_path: Path) -> dict:
    """Name -> factory (a fresh policy object per episode keeps runs independent)."""
    main = QLearningPolicy.load(main_path)
    alternative = QLearningPolicy.load(alternative_path)
    return {
        "main_rl": lambda: main,
        "alternative_rl": lambda: alternative,
        "fixed_sequence": FixedSequencePolicy,
        "rule_based": RuleBasedPolicy,
    }


def run_one(env: LearningEnv, policy, profile: str, seed: int) -> dict:
    return measure_episode(env, policy, profile, seed)


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    passed = sum(r["course_completed"] for r in rows)
    low, high = wilson_interval(passed, n)
    scores = [r["final_score"] for r in rows if r["final_score"] is not None]
    reasons = Counter(r["termination_reason"] for r in rows)
    summary = {
        "episodes": n,
        **extra_summary(rows),
        "pass_rate": passed / n,
        "pass_rate_ci_low": low,
        "pass_rate_ci_high": high,
        "mean_final_score": sum(scores) / len(scores) if scores else None,
        "mean_attempts_used": sum(r["attempts_used"] for r in rows) / n,
        "mean_steps": sum(r["num_steps"] for r in rows) / n,
    }
    for reason in REASONS:
        summary[f"n_{reason}"] = reasons.get(reason, 0)
    return summary


def evaluate(
    policies: dict, episodes: int, start_seed: int, profiles=PROFILE_NAMES
) -> tuple[list, list]:
    if episodes < 1:
        raise ValueError("episodes must be a positive integer")
    if start_seed < MIN_EVAL_SEED:
        raise ValueError(
            f"Evaluation seeds must start at {MIN_EVAL_SEED} or more so they never overlap "
            f"with the training seeds (got {start_seed})."
        )
    env = LearningEnv(record_trajectory=False)
    episode_rows: list = []
    for name, factory in policies.items():
        for profile in profiles:
            for offset in range(episodes):
                row = run_one(env, factory(), profile, start_seed + offset)
                row["policy"] = name
                episode_rows.append(row)
    summary_rows: list = []
    for name in policies:
        mine = [r for r in episode_rows if r["policy"] == name]
        for profile in list(profiles) + ["all"]:
            subset = (
                mine
                if profile == "all"
                else [r for r in mine if r["profile"] == profile]
            )
            summary_rows.append(
                {"policy": name, "profile": profile, **summarise(subset)}
            )
    return summary_rows, episode_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def format_table(summary_rows: list[dict]) -> str:
    header = (f"{'policy':<16}{'profile':<14}{'pass rate':>10}{'95% CI':>16}"
              f"{'final score':>13}{'attempts':>10}{'exit evals':>12}")
    lines = [header, "-" * len(header)]
    for r in summary_rows:
        score = "n/a" if r["mean_final_score"] is None else f"{r['mean_final_score']:.3f}"
        ci = f"[{r['pass_rate_ci_low']:.2f}, {r['pass_rate_ci_high']:.2f}]"
        lines.append(f"{r['policy']:<16}{r['profile']:<14}{r['pass_rate']:>10.1%}{ci:>16}"
                     f"{score:>13}{r['mean_attempts_used']:>10.1f}{r['n_exit_evaluation_completed']:>12}")
        if r["profile"] == "all":
            lines.append("")
    return "\n".join(lines)


def _segment(job):
    name, profile, start, n, main, alt = job
    if name in ("main_rl", "alternative_rl"):
        policy = QLearningPolicy.load(main if name == "main_rl" else alt)
    else:
        policy = (
            FixedSequencePolicy if name == "fixed_sequence" else RuleBasedPolicy
        )()
    env = LearningEnv(record_trajectory=False)
    return [
        dict(policy=name, **run_one(env, policy, profile, start + i)) for i in range(n)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--episodes", type=int, default=300, help="learners per profile and policy"
    )
    parser.add_argument("--start-seed", type=int, default=DEFAULT_EVAL_SEED)
    parser.add_argument(
        "--main-policy", type=Path, default=ROOT / "outputs" / "main_policy.json"
    )
    parser.add_argument(
        "--alternative-policy",
        type=Path,
        default=ROOT / "outputs" / "alternative_policy.json",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs" / "evaluation"
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    for path in (args.main_policy, args.alternative_policy):
        if not path.exists():
            parser.error(f"Policy file not found: {path}")

    policies = build_policies(args.main_policy, args.alternative_policy)
    if args.start_seed < MIN_EVAL_SEED or args.episodes < 1:
        parser.error("Choose evaluation seeds >= 1,000,000 and at least one learner.")
    if args.workers == 1:
        summary_rows, episode_rows = evaluate(policies, args.episodes, args.start_seed)
    else:
        from concurrent.futures import ProcessPoolExecutor

        jobs = [
            (
                n,
                p,
                args.start_seed + i,
                min(50, args.episodes - i),
                args.main_policy,
                args.alternative_policy,
            )
            for n in policies
            for p in PROFILE_NAMES
            for i in range(0, args.episodes, 50)
        ]
        with ProcessPoolExecutor(args.workers) as pool:
            episode_rows = [r for part in pool.map(_segment, jobs) for r in part]
        summary_rows = []
        for name in policies:
            for profile in (*PROFILE_NAMES, "all"):
                subset = [
                    r
                    for r in episode_rows
                    if r["policy"] == name
                    and (r["profile"] == profile or profile == "all")
                ]
                summary_rows.append(
                    {"policy": name, "profile": profile, **summarise(subset)}
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "summary.csv", summary_rows)
    write_csv(args.output_dir / "episodes.csv", episode_rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(
            {
                "episodes_per_profile": args.episodes,
                "start_seed": args.start_seed,
                "results": summary_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"Learners per profile and policy: {args.episodes} "
        f"(seeds {args.start_seed}..{args.start_seed + args.episodes - 1})\n"
    )
    print(format_table(summary_rows))
    print(f"\nSaved to: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
