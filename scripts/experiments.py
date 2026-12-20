"""Repeatable training, held-out reward selection, ablation and simulator stress tests."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from shutil import copyfile
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.simulator import LearningEnv, PROFILE_NAMES
from src.simulator.config import DynamicsConfig
from src.rl import QLearningPolicy, RewardConfig
from src.rl.training import train_q_learning
from src.final_eval.metrics import measure_episode
from src.baselines import RuleBasedPolicy, FixedSequencePolicy
from src.baselines.click_through import click_through

OUT = ROOT / "outputs" / "experiments"
SEEDS = (1200, 21200, 41200)
REWARDS = {
    "balanced": RewardConfig(repetition=0.25),
    "diverse": RewardConfig(repetition=0.8),
    "efficient": RewardConfig(repetition=0.45, budget_cost=0.40),
    "ablated": RewardConfig(repetition=0),
}
VALIDATION = 1_200_000
SENSITIVITY = 1_400_000
STRESS = 1_600_000
STRESS_DYNAMICS = DynamicsConfig(
    lesson_gain=0.19, practice_gain=0.035, slip=0.10, guess_scale=0.80
)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_cases(agent, env, profiles, start, n):
    return [
        measure_episode(env, agent, p, start + i) for p in profiles for i in range(n)
    ]


def compact(rows):
    return dict(
        completion=mean(r["course_completed"] for r in rows),
        attempts=mean(r["attempts_used"] for r in rows),
        repeats=mean(r["repeats"] for r in rows),
        hidden_gain=mean(r["hidden_gain"] for r in rows),
        difficulty_match=sum(r["difficulty_matches"] for r in rows)
        / max(1, sum(r["exercises"] for r in rows)),
        premature_rate=sum(r["premature"] for r in rows)
        / max(1, sum(r["official"] for r in rows)),
    )


def train_job(job):
    name, seed, episodes, validation_n = job
    mode = "ablated" if name == "ablated" else "full"
    policy, metrics = train_q_learning(
        episodes, seed, REWARDS[name], epsilon_decay=0.992, feature_mode=mode
    )
    path = OUT / f"{name}_{seed}.json"
    policy.save(path)
    rows = run_cases(
        policy,
        LearningEnv(record_trajectory=False),
        PROFILE_NAMES,
        VALIDATION,
        validation_n,
    )
    return dict(
        setting=name,
        training_seed=seed,
        episodes=episodes,
        states=metrics["states"],
        **compact(rows),
    )


def train(args):
    jobs = [
        (name, seed, args.train_episodes, args.validation_n)
        for name in REWARDS
        for seed in (SEEDS[:1] if name == "ablated" else SEEDS)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(train_job, jobs))
    write_csv(OUT / "validation.csv", results)
    pareto = []
    for name in REWARDS:
        mine = [r for r in results if r["setting"] == name]
        pareto.append(
            dict(
                setting=name,
                **{
                    k: mean(r[k] for r in mine)
                    for k in ("completion", "attempts", "repeats")
                },
            )
        )
    for a in pareto:
        a["non_dominated"] = not any(
            b["completion"] >= a["completion"]
            and b["attempts"] <= a["attempts"]
            and b["repeats"] <= a["repeats"]
            and (
                b["completion"] > a["completion"]
                or b["attempts"] < a["attempts"]
                or b["repeats"] < a["repeats"]
            )
            for b in pareto
        )
    write_csv(OUT / "reward_pareto.csv", pareto)
    best = max(
        (r for r in pareto if r["setting"] in ("balanced", "diverse")),
        key=lambda r: (r["completion"], -r["repeats"], -r["attempts"]),
    )
    selection = dict(
        main=best["setting"],
        alternative="efficient",
        representative_seed=SEEDS[0],
        training_seeds=SEEDS,
        training_episodes=args.train_episodes,
        validation_start=VALIDATION,
        validation_per_profile=args.validation_n,
        rule="Highest mean validation completion, then fewer repeats, then fewer attempts. Seed 1200 is fixed before selection.",
    )
    for role in ("main", "alternative"):
        copyfile(
            OUT / f"{selection[role]}_{SEEDS[0]}.json",
            ROOT / "outputs" / f"{role}_policy.json",
        )
    (OUT / "selection.json").write_text(json.dumps(selection, indent=2))
    print(json.dumps(selection), flush=True)


def analysis_job(job):
    label, path, seed, group, n = job
    dynamics = STRESS_DYNAMICS if group == "robustness" else DynamicsConfig()
    env = LearningEnv(record_trajectory=False, dynamics=dynamics)
    if path:
        agent = QLearningPolicy.load(path)
        if label == "main_without_difficulty":
            agent.feature_mode = "no_difficulty"
    else:
        agent = {
            "fixed_sequence": FixedSequencePolicy,
            "rule_based": RuleBasedPolicy,
            "click_through": lambda: click_through,
        }[label]()
    profiles = (*PROFILE_NAMES, "uneven") if group == "robustness" else PROFILE_NAMES
    start = STRESS if group == "robustness" else SENSITIVITY
    rows = run_cases(agent, env, profiles, start, n)
    reports = [
        dict(
            analysis=group,
            policy=label,
            training_seed=seed,
            profile=p,
            learners=(len(rows) if p == "all" else n),
            start_seed=start,
            **compact(rows if p == "all" else [r for r in rows if r["profile"] == p]),
        )
        for p in (*profiles, "all")
    ]
    return reports


def analyze(args):
    chosen = json.loads((OUT / "selection.json").read_text())
    jobs = []
    for label in ("main", "alternative"):
        for seed in SEEDS:
            jobs.append(
                (
                    label,
                    OUT / f"{chosen[label]}_{seed}.json",
                    seed,
                    "training_seed",
                    args.analysis_n,
                )
            )
        jobs.append(
            (
                label,
                ROOT / "outputs" / f"{label}_policy.json",
                SEEDS[0],
                "robustness",
                args.analysis_n,
            )
        )
    jobs.extend(
        [
            (p, None, None, "robustness", args.analysis_n)
            for p in ("fixed_sequence", "rule_based")
        ]
    )
    jobs.extend(
        [
            (
                "ablated",
                OUT / f"ablated_{SEEDS[0]}.json",
                SEEDS[0],
                "feature_ablation",
                args.analysis_n,
            ),
            (
                "main",
                ROOT / "outputs/main_policy.json",
                SEEDS[0],
                "feature_ablation",
                args.analysis_n,
            ),
            (
                "main_without_difficulty",
                ROOT / "outputs/main_policy.json",
                SEEDS[0],
                "feature_ablation",
                args.analysis_n,
            ),
            ("click_through", None, None, "feature_ablation", args.analysis_n),
        ]
    )
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for block in pool.map(analysis_job, jobs) for r in block]
    write_csv(OUT / "sensitivity.csv", rows)
    spread = []
    for label in ("main", "alternative"):
        for profile in (*PROFILE_NAMES, "all"):
            values = [
                r["completion"]
                for r in rows
                if (r["analysis"], r["policy"], r["profile"])
                == ("training_seed", label, profile)
            ]
            spread.append(
                dict(
                    policy=label,
                    profile=profile,
                    seeds=len(values),
                    mean=mean(values),
                    sd=stdev(values),
                    minimum=min(values),
                    maximum=max(values),
                )
            )
    write_csv(OUT / "training_spread.csv", spread)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "analyze", "all"])
    parser.add_argument("--train-episodes", type=int, default=600)
    parser.add_argument("--validation-n", type=int, default=24)
    parser.add_argument("--analysis-n", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("train", "all"):
        train(args)
    if args.stage in ("analyze", "all"):
        analyze(args)
