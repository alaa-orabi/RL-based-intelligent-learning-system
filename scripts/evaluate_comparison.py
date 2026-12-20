"""Person 5: evaluation and technique comparison for the two-agent (Assessor + Tutor) system.

One command runs everything and writes it to outputs/phase2/person5/:

    python scripts/evaluate_comparison.py                       # full evaluation (300 episodes per profile)
    python scripts/evaluate_comparison.py --episodes 20 --workers 1 --output-dir outputs/phase2/person5_quick

Stages
  A  Outcome metrics on identical cases for every policy: success rate (Wilson 95% interval), average episode
     length (joint steps), average cumulative reward (Assessor, Tutor and their sum), execution time.
     Policies: rule-based baselines, plus Q-learning, SARSA and DQN from Person 4 (default policies on every
     training seed found in outputs/phase2/person4/policies; validation-tuned policies kept separate).
  B  Convergence analysis from Person 4's per-episode learning curves.
  C  Several training seeds: per-seed results and t-based 95% intervals across training seeds.
  D  Multi-agent versus the existing single-agent policy (Phase 1) on the same (profile, seed) cases.
  E  Tables (CSV + Markdown), graphs (PNG), reproduction checks against Person 3/4 files and results.md.

Everything it reuses lives in earlier work: run_cases and the curve helpers (scripts/evaluate_multiagent.py, Person 3),
the statistics (src/multiagent/metrics.py, Person 3), the policy loaders (src/multiagent/joint_training.py, Person 4),
and the single-agent evaluation (scripts/evaluate_policies.py, Phase 1). No file of another person is modified.
All results come from a simulator, not real students.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import evaluate_multiagent as p3          # Person 3: run_cases, assessor/tutor factories, curve analysis and plot
import evaluate_policies as p1            # Phase 1: single-agent policies and measurement
from src.agents.assessor import AssessorRewardConfig
from src.agents.tutor import TutorRewardConfig
from src.multiagent import metrics
from src.multiagent.env import SPLITS
from src.multiagent.joint_training import load_saved_pair
from src.simulator import PROFILE_NAMES, LearningEnv

SENTENCE = "All results come from a simulator, not real students."
CONFIG_PATH = ROOT / "configs/joint_training_config.json"
POLICY_DIR = ROOT / "outputs/phase2/person4/policies"
CURVES_LONG = ROOT / "outputs/phase2/person4/learning_curves_long.csv"
DEFAULT_OUT = "outputs/phase2/person5"
COLORS = p3.COLORS
PRETTY = {"q_learning": "Q-learning", "sarsa": "SARSA", "dqn": "DQN (extra)"}

# name, Assessor spec, Tutor spec (the specs are the ones understood by scripts/evaluate_multiagent.py)
BASELINES = [
    ("rule_baseline", "rule", "rule"),
    ("first_eligible", "rule", "first"),
    ("random_tutor", "rule", "random"),
    ("always_final", "always_final", "rule"),
    ("single_policy_as_tutor", "rule", "main"),
]
BASELINE_NOTES = {
    "rule_baseline": "rule Assessor + rule Tutor",
    "first_eligible": "rule Assessor + first-eligible Tutor",
    "random_tutor": "rule Assessor + random Tutor",
    "always_final": "Assessor always takes the final at once + rule Tutor (lower bound)",
    "single_policy_as_tutor": "rule Assessor + the Phase 1 single-agent policy acting as Tutor",
}
POLICY_FILE = re.compile(r"^(assessor|tutor)_(q_learning|sarsa|dqn)_(default|tuned_.+?)_(\d+)\.json$")

SUMMARY_METRICS = ["pass_rate", "mean_steps", "mean_attempts", "mean_assessor_return", "mean_tutor_return",
                   "mean_joint_return", "mean_seconds_per_episode", "exit_rate", "chosen_too_early_rate",
                   "forced_at_budget_rate", "repetition_rate"]

# two-sided 95% Student t critical values, df 1..30 (no scipy dependency)
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
       2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


# ---------------------------------------------------------------- statistics helpers
def t_critical(df: int) -> float:
    """Two-sided 95% t value; 1.96 for df above 30."""
    if df < 1:
        raise ValueError("degrees of freedom must be at least 1")
    return T95[df - 1] if df <= 30 else 1.96


def mean_ci(values, lower=None, upper=None) -> dict:
    """Mean with a t-based 95% interval. One value gives no interval (None).

    `lower`/`upper` clip the interval (a rate cannot leave [0, 1]; with only 3 seeds the raw t interval can).
    """
    vals = [float(v) for v in values if v is not None]
    n = len(vals)
    if n == 0:
        return dict(n=0, mean=None, sd=None, ci_low=None, ci_high=None)
    m = mean(vals)
    if n == 1:
        return dict(n=1, mean=m, sd=None, ci_low=None, ci_high=None)
    sd = stdev(vals)
    half = t_critical(n - 1) * sd / math.sqrt(n)
    low, high = m - half, m + half
    if lower is not None:
        low = max(lower, low)
    if upper is not None:
        high = min(upper, high)
    return dict(n=n, mean=m, sd=sd, ci_low=low, ci_high=high)


def err_bars(values, lows, highs):
    """Non-negative error-bar lengths. Wilson bounds can miss the rate by ~1e-16 (see Person 4's plot bug)."""
    lo = [max(0.0, v - l) if (v is not None and l is not None) else 0.0 for v, l in zip(values, lows)]
    hi = [max(0.0, h - v) if (v is not None and h is not None) else 0.0 for v, h in zip(values, highs)]
    return [lo, hi]


# ---------------------------------------------------------------- config and policy catalogue
def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _rel(path: Path) -> str:
    try:
        return str(Path(path).relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def discover_learned(policy_dir: Path, algorithms) -> list:
    """Every (algorithm, config, training seed) that has BOTH an Assessor and a Tutor file in `policy_dir`."""
    found = defaultdict(dict)
    for path in sorted(Path(policy_dir).glob("*.json")):
        match = POLICY_FILE.match(path.name)
        if match and match.group(2) in algorithms:
            role, alg, config, seed = match.groups()
            found[(alg, config, int(seed))][role] = path
    items = []
    for (alg, config, seed), files in sorted(found.items()):
        if {"assessor", "tutor"} <= set(files):
            items.append(dict(name=f"{alg}_{config}_{seed}", algorithm=alg, config=config, train_seed=seed,
                              variant="default" if config == "default" else "tuned",
                              assessor=_rel(files["assessor"]), tutor=_rel(files["tutor"])))
    return items


def build_jobs(algorithms, profiles, seeds, carry_streak: bool, policy_dir: Path = POLICY_DIR) -> list:
    base = dict(profiles=list(profiles), seeds=list(seeds), carry_streak=carry_streak)
    jobs = [dict(base, name=n, family="baseline", algorithm="-", config="-", variant="baseline", train_seed=None,
                 assessor=a, tutor=t) for n, a, t in BASELINES]
    for item in discover_learned(policy_dir, algorithms):
        jobs.append(dict(base, family=item["algorithm"], learned=dict(
            algorithm=item["algorithm"], assessor=item["assessor"], tutor=item["tutor"]),
            **{k: item[k] for k in ("name", "algorithm", "config", "variant", "train_seed")}))
    return jobs


def make_agents(job: dict):
    """Callables returning an Assessor and a Tutor (fresh each call for stateful ones such as RandomTutor)."""
    if "learned" in job:
        info = job["learned"]
        assessor, tutor = load_saved_pair(info["algorithm"], ROOT / info["assessor"], ROOT / info["tutor"])
        return (lambda: assessor), (lambda: tutor)
    return p3.assessor_factory(job["assessor"]), p3.tutor_factory(job["tutor"])


def _eval_job(job: dict) -> tuple:
    make_assessor, make_tutor = make_agents(job)
    rows = p3.run_cases([(job["name"], make_assessor, make_tutor, "")], job["profiles"], job["seeds"],
                        job["carry_streak"])
    tags = {k: job[k] for k in ("family", "algorithm", "config", "variant", "train_seed")}
    return job["name"], [dict(r, **tags) for r in rows]


def evaluate_multiagent(jobs: list, workers: int) -> list:
    """Stage A engine: run every job (one policy on all cases); jobs are independent, so they can run in parallel."""
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            results = list(pool.map(_eval_job, jobs))
    else:
        results = [_eval_job(j) for j in jobs]
    return [row for _, rows in results for row in rows]


# ---------------------------------------------------------------- aggregation
def summarise_group(rows: list) -> dict:
    """One row of metrics for a group of episodes (success, length, reward, time, plus Person 3's premature-final split)."""
    base = metrics.summarise(rows)
    steps = mean_ci(float(r["steps"]) for r in rows)
    a_ret = mean_ci(float(r["assessor_return"]) for r in rows)
    t_ret = mean_ci(float(r["tutor_return"]) for r in rows)
    joint = mean_ci(float(r["assessor_return"]) + float(r["tutor_return"]) for r in rows)
    return dict(
        episodes=base["episodes"], passed=base["passed"], pass_rate=base["pass_rate"],
        pass_ci_low=base["pass_ci_low"], pass_ci_high=base["pass_ci_high"],
        mean_steps=steps["mean"], steps_ci_low=steps["ci_low"], steps_ci_high=steps["ci_high"],
        mean_attempts=base["mean_attempts"],
        mean_assessor_return=a_ret["mean"], assessor_return_ci_low=a_ret["ci_low"], assessor_return_ci_high=a_ret["ci_high"],
        mean_tutor_return=t_ret["mean"], tutor_return_ci_low=t_ret["ci_low"], tutor_return_ci_high=t_ret["ci_high"],
        mean_joint_return=joint["mean"],
        mean_seconds_per_episode=base["mean_seconds_per_episode"], exit_rate=base["exit_rate"],
        chosen_too_early_rate=base["chosen_too_early_rate"], forced_at_budget_rate=base["forced_at_budget_rate"],
        repetition_rate=base["repetition_rate"])


def policy_summaries(rows: list, profiles) -> list:
    """One row per (policy, profile) plus an 'all' row per policy."""
    by_policy = defaultdict(list)
    meta = {}
    for r in rows:
        by_policy[r["policy"]].append(r)
        meta[r["policy"]] = {k: r.get(k) for k in ("family", "algorithm", "config", "variant", "train_seed")}
    out = []
    for name, group in by_policy.items():
        for profile in [*profiles, "all"]:
            part = group if profile == "all" else [r for r in group if r["profile"] == profile]
            if part:
                out.append(dict(policy=name, **meta[name], profile=profile, **summarise_group(part)))
    return out


def group_label(algorithm: str, config: str) -> str:
    return f"{PRETTY[algorithm]} default" if config == "default" else f"{PRETTY[algorithm]} tuned ({config[6:]})"


def seed_table(summaries: list) -> list:
    """Per training seed rows ('all' profile) for the learned policies."""
    return [dict(label=group_label(s["algorithm"], s["config"]), **{k: s[k] for k in (
        "policy", "algorithm", "config", "variant", "train_seed", "episodes", "pass_rate", "pass_ci_low", "pass_ci_high",
        "mean_steps", "mean_attempts", "mean_assessor_return", "mean_tutor_return", "mean_joint_return",
        "mean_seconds_per_episode")}) for s in summaries if s["profile"] == "all" and s["variant"] != "baseline"]


def multi_seed_summary(seed_rows: list) -> list:
    """Across training seeds: mean, sd and t-based 95% interval per algorithm/config. One seed gives no interval."""
    groups = defaultdict(list)
    for r in seed_rows:
        groups[(r["algorithm"], r["config"])].append(r)
    out = []
    for (alg, config), rows in groups.items():
        row = dict(label=group_label(alg, config), algorithm=alg, config=config, variant=rows[0]["variant"],
                   n_training_seeds=len(rows), training_seeds=" ".join(str(r["train_seed"]) for r in sorted(
                       rows, key=lambda r: r["train_seed"])),
                   interval_note="t interval across training seeds" if len(rows) > 1 else
                   "single training seed: no seed interval (only the per-case Wilson interval applies)")
        for metric in ("pass_rate", "mean_steps", "mean_attempts", "mean_assessor_return", "mean_tutor_return",
                       "mean_joint_return", "mean_seconds_per_episode"):
            bounds = dict(lower=0.0, upper=1.0) if metric == "pass_rate" else {}
            stat = mean_ci((r[metric] for r in rows), **bounds)
            row.update({f"{metric}": stat["mean"], f"{metric}_sd": stat["sd"], f"{metric}_ci_low": stat["ci_low"],
                        f"{metric}_ci_high": stat["ci_high"]})
        out.append(row)
    order = {"default": 0, "tuned": 1}
    alg_order = {a: i for i, a in enumerate(PRETTY)}
    return sorted(out, key=lambda r: (order[r["variant"]], alg_order[r["algorithm"]]))


def comparison_table(summaries: list, multi_seed: list) -> list:
    """Main table: baselines, then default and tuned groups (seed means with seed intervals when >1 seed)."""
    all_rows = {s["policy"]: s for s in summaries if s["profile"] == "all"}
    out = []
    keys = ("mean_steps", "mean_attempts", "mean_assessor_return", "mean_tutor_return", "mean_joint_return",
            "mean_seconds_per_episode", "exit_rate", "chosen_too_early_rate", "forced_at_budget_rate", "repetition_rate")
    for name, _, _ in BASELINES:
        if name in all_rows:
            s = all_rows[name]
            out.append(dict(group=name, kind="baseline", algorithm="-", note=BASELINE_NOTES[name], n_training_seeds=0,
                            episodes_per_policy=s["episodes"], pass_rate=s["pass_rate"], pass_ci_low=s["pass_ci_low"],
                            pass_ci_high=s["pass_ci_high"], ci_method="Wilson over cases", **{k: s[k] for k in keys}))
    for ms in multi_seed:
        members = [s for n, s in all_rows.items() if s["algorithm"] == ms["algorithm"] and s["config"] == ms["config"]]
        agg = {k: mean(m[k] for m in members if m[k] is not None) if any(m[k] is not None for m in members) else None
               for k in keys}
        if ms["n_training_seeds"] > 1:
            low, high, method = ms["pass_rate_ci_low"], ms["pass_rate_ci_high"], "t interval across training seeds"
        else:
            low, high, method = members[0]["pass_ci_low"], members[0]["pass_ci_high"], "Wilson over cases (one seed)"
        out.append(dict(group=ms["label"], kind=ms["variant"], algorithm=ms["algorithm"],
                        note=f"training seeds: {ms['training_seeds']}", n_training_seeds=ms["n_training_seeds"],
                        episodes_per_policy=members[0]["episodes"], pass_rate=ms["pass_rate"], pass_ci_low=low,
                        pass_ci_high=high, ci_method=method, **agg))
    return out


def paired_table(rows: list, pairs: list, profiles, resamples: int, seed: int) -> list:
    passed = defaultdict(dict)
    for r in rows:
        passed[r["policy"]][(r["profile"], int(r["seed"]))] = int(r["passed"])
    out = []
    for label, a, b in pairs:
        if a not in passed or b not in passed:
            continue
        for profile in [*profiles, "all"]:
            pick = lambda d: {k: v for k, v in d.items() if profile == "all" or k[0] == profile}   # noqa: E731
            out.append(dict(comparison=label, policy_a=a, policy_b=b, profile=profile,
                            **metrics.paired_comparison(pick(passed[a]), pick(passed[b]), resamples, seed)))
    return out


def build_pairs(summaries: list, single_names: list) -> list:
    """Representative-seed comparisons: Q-learning vs SARSA, learners vs baseline, tuned vs default, per-seed Q vs SARSA."""
    names = {s["policy"]: s for s in summaries if s["profile"] == "all"}
    seeds_of = defaultdict(set)
    for s in names.values():
        if s["variant"] == "default":
            seeds_of[s["algorithm"]].add(s["train_seed"])

    def default(alg, seed=None):
        pool = seeds_of.get(alg)
        if not pool:
            return None
        return f"{alg}_default_{seed if seed in pool else min(pool)}"

    q, sa, dq = default("q_learning"), default("sarsa"), default("dqn")
    pairs = []
    if q and sa:
        pairs.append(("Q-learning vs SARSA (default, representative seed)", q, sa))
        for seed in sorted(seeds_of["q_learning"] & seeds_of["sarsa"]):
            pairs.append((f"Q-learning vs SARSA (default, training seed {seed})", f"q_learning_default_{seed}",
                          f"sarsa_default_{seed}"))
    for label, name in (("Q-learning default vs rule baseline", q), ("SARSA default vs rule baseline", sa),
                        ("DQN default vs rule baseline", dq)):
        if name:
            pairs.append((label, name, "rule_baseline"))
    for s in names.values():
        if s["variant"] == "tuned":
            d = default(s["algorithm"], s["train_seed"])
            if d:
                pairs.append((f"{PRETTY[s['algorithm']]} tuned vs default (training seed {s['train_seed']})",
                              s["policy"], f"{s['algorithm']}_default_{s['train_seed']}"))
    for alg, name in (("Q-learning", q), ("SARSA", sa), ("DQN", dq)):
        if name and "single_main_rl" in single_names:
            pairs.append((f"{alg} default (two agents) vs single-agent main_rl", name, "single_main_rl"))
    if "single_main_rl" in single_names:
        pairs.append(("rule baseline (two agents) vs single-agent main_rl", "rule_baseline", "single_main_rl"))
    return pairs


# ---------------------------------------------------------------- stage B: convergence
def load_curves_grouped(path: Path) -> dict:
    """{(agent, 'algorithm_config'): {training seed: {episode: mean return}}} from Person 4's learning_curves_long.csv.

    Person 3's loader would split every training seed into its own label; here runs of one algorithm are grouped,
    so the seed spread and the band in the plot are real.
    """
    sums = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            sums[(r["agent"], f"{r['algorithm']}_{r['config_name']}")][str(r["seed"])][int(r["episode"])].append(
                float(r["return"]))
    return {k: {s: {e: sum(v) / len(v) for e, v in eps.items()} for s, eps in by_seed.items()}
            for k, by_seed in sums.items()}


def learning_gain(logs: dict, window: int) -> list:
    """First-window vs last-window mean return of every run, and the seed mean with a t interval."""
    out = []
    for (agent, label), by_seed in sorted(logs.items()):
        gains, per_seed = [], []
        for seed, eps in sorted(by_seed.items()):
            values = [eps[e] for e in sorted(eps)]
            w = min(window if window > 0 else max(1, len(values) // 10), len(values))
            first, last = mean(values[:w]), mean(values[-w:])
            gains.append(last - first)
            per_seed.append(dict(agent=agent, label=label, training_seed=seed, window=w, first_window_mean=first,
                                 last_window_mean=last, gain=last - first))
        stat = mean_ci(gains)
        out.append(dict(agent=agent, label=label, training_seeds=len(gains), gain_mean=stat["mean"],
                        gain_ci_low=stat["ci_low"], gain_ci_high=stat["ci_high"],
                        runs_that_improved=sum(g > 0 for g in gains), per_seed=per_seed))
    return out


def tolerance_sensitivity(logs: dict, window: int, tolerances=(0.05, 0.10, 0.20)) -> list:
    out = []
    for (agent, label), by_seed in sorted(logs.items()):
        row = dict(agent=agent, label=label, runs=len(by_seed))
        for tol in tolerances:
            settled = 0
            for eps in by_seed.values():
                episodes = sorted(eps)
                settled += int(metrics.analyse_curve(episodes, [eps[e] for e in episodes], window, tol)["settled"])
            row[f"settled_at_{int(tol * 100)}pct"] = settled
        out.append(row)
    return out


def run_convergence(path: Path, window: int, tolerance: float) -> dict:
    logs = load_curves_grouped(path)
    per_seed, summary, series = p3.analyse_logs(logs, window, tolerance)
    gains = learning_gain(logs, window)
    return dict(logs=logs, per_seed=per_seed, summary=summary, series=series, gains=gains,
                gain_rows=[{k: v for k, v in g.items() if k != "per_seed"} for g in gains],
                gain_per_seed=[r for g in gains for r in g["per_seed"]],
                sensitivity=tolerance_sensitivity(logs, window))


# ---------------------------------------------------------------- stage D: single agent
def run_single_agent(episodes: int, start_seed: int, profiles) -> list:
    """Phase 1 single-agent policies (and its baselines) on the same (profile, seed) cases, with timing."""
    policies = p1.build_policies(ROOT / "outputs/main_policy.json", ROOT / "outputs/alternative_policy.json")
    env = LearningEnv(record_trajectory=False)
    rows = []
    for name, factory in policies.items():
        for profile in profiles:
            for offset in range(episodes):
                seed = start_seed + offset
                t0 = time.perf_counter()
                r = p1.run_one(env, factory(), profile, seed)
                elapsed = time.perf_counter() - t0
                rows.append(dict(policy=f"single_{name}", family="single_agent", algorithm="-", config="-",
                                 variant="single_agent", train_seed=None, profile=profile, seed=seed,
                                 passed=int(bool(r["course_completed"])), steps=r["num_steps"],
                                 attempts=r["attempts_used"], exit=int(r["termination_reason"] == "exit_evaluation_completed"),
                                 termination_reason=r["termination_reason"], seconds=elapsed))
    return rows


def single_summaries(rows: list, profiles) -> list:
    out = []
    names = list(dict.fromkeys(r["policy"] for r in rows))
    for name in names:
        group = [r for r in rows if r["policy"] == name]
        for profile in [*profiles, "all"]:
            part = group if profile == "all" else [r for r in group if r["profile"] == profile]
            n, passed = len(part), sum(r["passed"] for r in part)
            low, high = metrics.wilson_interval(passed, n)
            steps = mean_ci(r["steps"] for r in part)
            out.append(dict(policy=name, profile=profile, episodes=n, passed=passed, pass_rate=passed / n,
                            pass_ci_low=low, pass_ci_high=high, mean_steps=steps["mean"], steps_ci_low=steps["ci_low"],
                            steps_ci_high=steps["ci_high"], mean_attempts=mean(r["attempts"] for r in part),
                            mean_seconds_per_episode=mean(r["seconds"] for r in part),
                            exit_rate=sum(r["exit"] for r in part) / n))
    return out


def single_vs_multi(single_sum: list, comparison: list) -> list:
    rows = []
    for s in single_sum:
        if s["profile"] == "all":
            rows.append(dict(system="single agent (Phase 1)", policy=s["policy"], n_training_seeds="1 (fixed file)",
                             pass_rate=s["pass_rate"], pass_ci_low=s["pass_ci_low"], pass_ci_high=s["pass_ci_high"],
                             ci_method="Wilson over cases", mean_steps=s["mean_steps"], mean_attempts=s["mean_attempts"],
                             mean_seconds_per_episode=s["mean_seconds_per_episode"], exit_rate=s["exit_rate"]))
    for c in comparison:
        if c["group"] == "rule_baseline" or c["kind"] == "default":
            rows.append(dict(system="two agents (Phase 2)", policy=c["group"], n_training_seeds=c["n_training_seeds"],
                             pass_rate=c["pass_rate"], pass_ci_low=c["pass_ci_low"], pass_ci_high=c["pass_ci_high"],
                             ci_method=c["ci_method"], mean_steps=c["mean_steps"], mean_attempts=c["mean_attempts"],
                             mean_seconds_per_episode=c["mean_seconds_per_episode"], exit_rate=c["exit_rate"]))
    return rows


# ---------------------------------------------------------------- optional: training time
def time_training(episodes: int, cfg: dict) -> list:
    """Wall-clock cost of `episodes` training episodes per algorithm (Person 4's trainers, seed 1200, shared config)."""
    from src.multiagent.joint_training import train_joint_dqn, train_joint_tabular
    acfg, tcfg = AssessorRewardConfig(**cfg["assessor_reward_config"]), TutorRewardConfig(**cfg["tutor_reward_config"])
    seed, out = int(cfg["representative_seed"]), []
    for alg in PRETTY:
        kw = dict(episodes=episodes, seed=seed, assessor_config=acfg, tutor_config=tcfg,
                  representation=cfg["tutor_representation"], carry_streak=bool(cfg["carry_streak"]),
                  profiles=cfg["profiles"])
        t0 = time.perf_counter()
        if alg == "dqn":
            train_joint_dqn(hyperparameters=dict(cfg["dqn_defaults"]), **kw)
        else:
            train_joint_tabular(alg, hyperparameters=dict(cfg["tabular_defaults"]), **kw)
        seconds = time.perf_counter() - t0
        out.append(dict(algorithm=alg, episodes=episodes, seconds=seconds, seconds_per_episode=seconds / episodes))
    return out


# ---------------------------------------------------------------- reproduction checks
def reproduction_checks(args, summaries: list, single_sum: list) -> list:
    """Compare this run with numbers other people already published (only when the same cases were used)."""
    out = []
    same_cases = args.episodes == 300 and args.start_seed == 1_000_000 and list(args.profiles) == list(PROFILE_NAMES)
    ref4 = ROOT / "outputs/phase2/person4/test_summary.csv"
    if same_cases and ref4.exists():
        mine = {s["policy"]: s for s in summaries if s["profile"] == "all"}
        rep = int(load_config()["representative_seed"])
        wanted = {"rule_baseline": "rule_baseline"}
        for alg in PRETTY:
            wanted[f"{alg}_default"] = f"{alg}_default_{rep}"
            tuned = [n for n, s in mine.items() if s["algorithm"] == alg and s["variant"] == "tuned" and s["train_seed"] == rep]
            if tuned:
                wanted[f"{alg}_tuned"] = tuned[0]
        with ref4.open(encoding="utf-8", newline="") as handle:
            for r in csv.DictReader(handle):
                if r["profile"] == "all" and r["policy"] in wanted and wanted[r["policy"]] in mine:
                    for metric, col in (("pass_rate", "pass_rate"), ("mean_attempts", "mean_attempts")):
                        got, ref = mine[wanted[r["policy"]]][metric], float(r[col])
                        out.append(dict(source="Person 4 test_summary.csv", policy=wanted[r["policy"]], metric=metric,
                                        reproduced=got, reference=ref, match=abs(got - ref) < 1e-9))
    ref1 = ROOT / "outputs/evaluation/summary.csv"
    if same_cases and ref1.exists():
        mine = {s["policy"]: s for s in single_sum if s["profile"] == "all"}
        with ref1.open(encoding="utf-8", newline="") as handle:
            for r in csv.DictReader(handle):
                if r["profile"] == "all" and f"single_{r['policy']}" in mine:
                    got = mine[f"single_{r['policy']}"]
                    for metric, col in (("pass_rate", "pass_rate"), ("mean_attempts", "mean_attempts_used"),
                                        ("mean_steps", "mean_steps")):
                        out.append(dict(source="Phase 1 outputs/evaluation/summary.csv", policy=got["policy"],
                                        metric=metric, reproduced=got[metric], reference=float(r[col]),
                                        match=abs(got[metric] - float(r[col])) < 1e-9))
    return out


# ---------------------------------------------------------------- output helpers
def write_csv(path: Path, rows: list, fields=None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r)) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def fmt(v, kind="num") -> str:
    if v is None:
        return "n/a"
    if kind == "pct":
        return f"{v:.1%}"
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def ci_text(value, low, high, kind="num") -> str:
    return f"{fmt(value, kind)} [{fmt(low, kind)}, {fmt(high, kind)}]" if low is not None else f"{fmt(value, kind)} [n/a]"


def md_table(headers: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
                      *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


def save_fig(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- graphs
def plot_pass_rates(comparison: list, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.8))
    labels = [c["group"] for c in comparison]
    x = list(range(len(labels)))
    rates = [c["pass_rate"] for c in comparison]
    colors = []
    for c in comparison:
        colors.append("#8a949b" if c["kind"] == "baseline" else
                      {"q_learning": COLORS[0], "sarsa": COLORS[1], "dqn": COLORS[3]}[c["algorithm"]])
    bars = ax.bar(x, rates, yerr=err_bars(rates, [c["pass_ci_low"] for c in comparison],
                                          [c["pass_ci_high"] for c in comparison]), capsize=3, color=colors)
    for bar, c in zip(bars, comparison):
        if c["kind"] == "tuned":
            bar.set_hatch("//")
            bar.set_edgecolor("white")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n({'1 seed' if c['n_training_seeds'] in (0, 1) else str(c['n_training_seeds']) + ' seeds'})"
                        for l, c in zip(labels, comparison)], rotation=30, ha="right", fontsize=7.5)
    ax.set(ylim=(0, 1.04), ylabel="Official pass rate",
           title="Success rate (simulator). Hatched = tuned. Bars: 95% interval (Wilson for baselines/1 seed, t across seeds)")
    ax.title.set_fontsize(9)
    save_fig(fig, path)


def plot_metric_panels(comparison: list, path: Path) -> None:
    specs = [("mean_steps", "Average episode length (joint steps)"), ("mean_attempts", "Average learning attempts used"),
             ("mean_assessor_return", "Average cumulative Assessor reward"),
             ("mean_tutor_return", "Average cumulative Tutor reward"),
             ("mean_seconds_per_episode", "Evaluation time per episode (s)")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    labels = [c["group"] for c in comparison]
    colors = ["#8a949b" if c["kind"] == "baseline" else {"q_learning": COLORS[0], "sarsa": COLORS[1],
                                                           "dqn": COLORS[3]}[c["algorithm"]] for c in comparison]
    for ax, (key, title) in zip(axes.flat, specs):
        ax.bar(range(len(labels)), [c[key] for c in comparison], color=colors)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=6.5)
        ax.set_title(title, fontsize=9)
    axes.flat[-1].axis("off")
    save_fig(fig, path)


def plot_multi_seed(seed_rows: list, multi: list, path: Path) -> None:
    groups = [m for m in multi if m["n_training_seeds"] > 1 and m["variant"] == "default"]
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for i, m in enumerate(groups):
        pts = sorted((r["train_seed"], r["pass_rate"]) for r in seed_rows
                     if r["algorithm"] == m["algorithm"] and r["config"] == m["config"])
        color = {"q_learning": COLORS[0], "sarsa": COLORS[1], "dqn": COLORS[3]}[m["algorithm"]]
        ax.scatter([i + (j - (len(pts) - 1) / 2) * 0.08 for j in range(len(pts))], [p for _, p in pts], color=color,
                   alpha=0.8, zorder=3, label=None)
        ax.errorbar([i + 0.28], [m["pass_rate"]], yerr=err_bars([m["pass_rate"]], [m["pass_rate_ci_low"]],
                                                                 [m["pass_rate_ci_high"]]), fmt="D", color="black",
                    capsize=4, zorder=4)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([m["label"] for m in groups])
    ax.set(ylabel="Official pass rate", title="Per training seed (dots) and mean with 95% t interval across seeds (diamond)")
    ax.title.set_fontsize(9)
    ax.grid(axis="y", alpha=0.3)
    save_fig(fig, path)


def plot_profiles(summaries: list, comparison: list, profiles, path: Path) -> None:
    """Pass rate per learner profile for the baselines and the default seed-1 learners."""
    want = [c["group"] for c in comparison if c["kind"] in ("baseline", "default")][:8]
    by_label = {}
    for s in summaries:
        label = s["policy"] if s["variant"] == "baseline" else group_label(s["algorithm"], s["config"])
        by_label.setdefault((label, s["profile"]), []).append(s["pass_rate"])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / len(profiles)
    for i, profile in enumerate(profiles):
        vals = [mean(by_label[(g, profile)]) if (g, profile) in by_label else 0 for g in want]
        ax.bar([j + (i - (len(profiles) - 1) / 2) * width for j in range(len(want))], vals, width, label=profile,
               color=COLORS[i % len(COLORS)])
    ax.set_xticks(range(len(want)))
    ax.set_xticklabels(want, rotation=30, ha="right", fontsize=7.5)
    ax.set(ylim=(0, 1.04), ylabel="Official pass rate", title="Pass rate by learner profile (seed means for learners)")
    ax.title.set_fontsize(9)
    ax.legend(fontsize=8)
    save_fig(fig, path)


def plot_single_vs_multi(rows: list, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    labels = [f"{r['policy']}\n[{'1 agent' if r['system'].startswith('single') else '2 agents'}]" for r in rows]
    rates = [r["pass_rate"] for r in rows]
    colors = [COLORS[2] if r["system"].startswith("single") else COLORS[0] for r in rows]
    axes[0].bar(range(len(rows)), rates, yerr=err_bars(rates, [r["pass_ci_low"] for r in rows],
                                                        [r["pass_ci_high"] for r in rows]), capsize=3, color=colors)
    axes[0].set(ylim=(0, 1.04), ylabel="Official pass rate", title="Success rate")
    axes[1].bar(range(len(rows)), [r["mean_steps"] for r in rows], color=colors)
    axes[1].set(ylabel="Joint steps (activities + final)", title="Average episode length")
    for ax in axes:
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    fig.suptitle("Two-agent systems (blue) vs single-agent Phase 1 policies (orange), same learners", fontsize=10)
    save_fig(fig, path)


def plot_gain(gains: list, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, agent in zip(axes, ("assessor", "tutor")):
        rows = [g for g in gains if g["agent"] == agent]
        ax.bar(range(len(rows)), [g["gain_mean"] for g in rows],
               yerr=err_bars([g["gain_mean"] for g in rows], [g["gain_ci_low"] for g in rows],
                             [g["gain_ci_high"] for g in rows]), capsize=3, color=COLORS[: len(rows)])
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([g["label"] for g in rows], fontsize=8)
        ax.set(title=f"{agent}: last-window minus first-window mean return", ylabel="Return gain")
        ax.title.set_fontsize(9)
    save_fig(fig, path)


# ---------------------------------------------------------------- report
def write_results_md(path: Path, ctx: dict) -> None:
    a = ctx["args"]
    L = ["# Person 5: evaluation and technique comparison", "", f"**{SENTENCE}**", "",
         f"Command: `python scripts/evaluate_comparison.py {' '.join(ctx['argv'])}`", "",
         f"Cases: {a.episodes} per profile x {len(a.profiles)} profiles = {a.episodes * len(a.profiles)} per policy, test seeds "
         f"{a.start_seed} to {a.start_seed + a.episodes - 1}; every policy plays the same (profile, seed) cases.", ""]
    L += ["## 1. Technique comparison (all profiles)", "",
          "Success = official final passed. Length = joint steps (each step is one Assessor decision; a Tutor action "
          "happens in every step except the final one). Rewards are the cumulative rewards of each agent over one episode "
          "(different scales, so they are not added in the main table). Time = wall-clock seconds to play one episode on "
          "the machine that ran this script. Intervals: Wilson over cases for baselines and single-seed rows, t interval "
          "across training seeds for multi-seed rows.", "",
          md_table(["group", "kind", "seeds", "success [95% CI]", "length", "attempts", "Assessor reward", "Tutor reward",
                    "s/episode", "exit evals", "too early", "forced at budget"],
                   [[c["group"], c["kind"], c["n_training_seeds"], ci_text(c["pass_rate"], c["pass_ci_low"], c["pass_ci_high"], "pct"),
                     fmt(c["mean_steps"]), fmt(c["mean_attempts"]), fmt(c["mean_assessor_return"]), fmt(c["mean_tutor_return"]),
                     fmt(c["mean_seconds_per_episode"]), fmt(c["exit_rate"], "pct"), fmt(c["chosen_too_early_rate"], "pct"),
                     fmt(c["forced_at_budget_rate"], "pct")] for c in ctx["comparison"]]), "",
          "![Success rate](pass_rate_comparison.png)", "", "![Other metrics](metrics_panel.png)", "",
          "![By profile](pass_rate_by_profile.png)", ""]
    L += ["## 2. Several training seeds", "",
          f"Learners were trained on several seeds (Person 4). Each seed's policy was evaluated on the same {a.episodes * len(a.profiles)} cases. "
          "Interval = t interval across the training seeds (few seeds make it wide). Tuned policies exist only for the "
          "seeds listed; a row with one seed has no seed interval.", "",
          md_table(["group", "seeds", "success mean [95% t CI]", "sd", "length mean [CI]", "Assessor reward [CI]", "Tutor reward [CI]"],
                   [[m["label"], m["training_seeds"], ci_text(m["pass_rate"], m["pass_rate_ci_low"], m["pass_rate_ci_high"], "pct"),
                     fmt(m["pass_rate_sd"]), ci_text(m["mean_steps"], m["mean_steps_ci_low"], m["mean_steps_ci_high"]),
                     ci_text(m["mean_assessor_return"], m["mean_assessor_return_ci_low"], m["mean_assessor_return_ci_high"]),
                     ci_text(m["mean_tutor_return"], m["mean_tutor_return_ci_low"], m["mean_tutor_return_ci_high"])]
                    for m in ctx["multi_seed"]]), "", "![Seeds](multi_seed_pass_rate.png)", ""]
    if ctx["paired"]:
        L += ["## 3. Paired comparisons (success rate, A minus B, all profiles)", "",
              f"Same cases for A and B; percentile bootstrap ({a.bootstrap_resamples} resamples) and exact McNemar test.", "",
              md_table(["comparison", "cases", "A", "B", "difference [95% CI]", "only A", "only B", "McNemar p"],
                       [[r["comparison"], r["cases"], fmt(r["pass_rate_a"], "pct"), fmt(r["pass_rate_b"], "pct"),
                         ci_text(r["diff"], r["diff_ci_low"], r["diff_ci_high"]), r["only_a_passed"], r["only_b_passed"],
                         fmt(r["mcnemar_p"])] for r in ctx["paired"] if r["profile"] == "all"]), ""]
    if ctx.get("conv"):
        c = ctx["conv"]
        L += ["## 4. Convergence from the learning curves", "",
              f"Window {a.window or '10% of each run'}, band {a.tolerance:.0%} (Person 3's definition: a run is *settled* only if its "
              "moving average stays within the band for at least one full window). Spread is across training seeds.", "",
              md_table(["agent", "run", "seeds", "settled", "final MA mean", "final MA sd", "convergence episode mean"],
                       [[r["agent"], r["label"], r["training_seeds"], r["settled_seeds"], fmt(r["final_ma_mean"]),
                         fmt(r["final_ma_sd"]), fmt(r["convergence_mean"])] for r in c["summary"]]), "",
              "Learning gain = mean return of the last window minus the first window of each run:", "",
              md_table(["agent", "run", "gain mean [95% CI]", "runs improved"],
                       [[g["agent"], g["label"], ci_text(g["gain_mean"], g["gain_ci_low"], g["gain_ci_high"]),
                         f"{g['runs_that_improved']}/{g['training_seeds']}"] for g in c["gain_rows"]]), "",
              "Number of settled runs at looser bands:", "",
              md_table(["agent", "run", "runs", "5%", "10%", "20%"],
                       [[r["agent"], r["label"], r["runs"], r["settled_at_5pct"], r["settled_at_10pct"], r["settled_at_20pct"]]
                        for r in c["sensitivity"]]), "",
              "![Learning curves](learning_curves.png)", "", "![Learning gain](learning_gain.png)", ""]
    if ctx.get("single_vs_multi"):
        L += ["## 5. Two agents versus the single-agent policy", "",
              "The Phase 1 single-agent policy picks every action itself (including when to take the final). Success means the "
              "same thing in both systems: the official final was passed (`course_completed` / `passed`). Rewards are not compared: the "
              "single agent and the two agents were trained on different reward definitions. Single-agent time includes its "
              "offline measurement code, so time is indicative only across the two families.", "",
              md_table(["system", "policy", "seeds", "success [95% CI]", "length", "attempts", "s/episode", "exit evals"],
                       [[r["system"], r["policy"], r["n_training_seeds"], ci_text(r["pass_rate"], r["pass_ci_low"], r["pass_ci_high"], "pct"),
                         fmt(r["mean_steps"]), fmt(r["mean_attempts"]), fmt(r["mean_seconds_per_episode"]), fmt(r["exit_rate"], "pct")]
                        for r in ctx["single_vs_multi"]]), "", "![Single vs multi](single_vs_multi.png)", ""]
    if ctx.get("training_time"):
        L += ["## 6. Training cost (measured here)", "",
              md_table(["algorithm", "episodes", "seconds", "seconds/episode"],
                       [[r["algorithm"], r["episodes"], fmt(r["seconds"]), fmt(r["seconds_per_episode"])] for r in ctx["training_time"]]), ""]
    if ctx["checks"]:
        ok = sum(bool(c["match"]) for c in ctx["checks"])
        L += ["## 7. Reproduction checks", "",
              f"{ok} of {len(ctx['checks'])} numbers equal the ones published by Person 4 (`test_summary.csv`) and in Phase 1 "
              "(`outputs/evaluation/summary.csv`). Details: `reproduction_check.csv`.", ""]
    L += ["## Limits", "",
          "- Intervals describe sampling variation over simulated learners (and, for multi-seed rows, over training seeds), not real learners.",
          "- Only a few training seeds exist, so t intervals across seeds are wide. Tuned policies were trained on one seed only.",
          "- Tuned policies were chosen on validation cases (seeds from 2,000,000); test cases start at 1,000,000 and never overlap.",
          "- DQN is an extra technique from Person 4 and was trained for fewer episodes than Q-learning and SARSA (see `configs/joint_training_config.json`).",
          f"- {SENTENCE}", ""]
    path.write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=int(cfg["test_episodes_per_profile"]), help="episodes per profile")
    ap.add_argument("--start-seed", type=int, default=SPLITS["test"][0], help="first evaluation seed (test split)")
    ap.add_argument("--profiles", nargs="+", choices=PROFILE_NAMES, default=list(PROFILE_NAMES))
    ap.add_argument("--algorithms", nargs="+", choices=list(PRETTY), default=list(PRETTY))
    ap.add_argument("--workers", type=int, default=2, help="parallel processes (1 = no multiprocessing)")
    ap.add_argument("--carry-streak", dest="carry_streak", action="store_true", default=bool(cfg["carry_streak"]))
    ap.add_argument("--no-carry-streak", dest="carry_streak", action="store_false")
    ap.add_argument("--bootstrap-resamples", type=int, default=2000)
    ap.add_argument("--bootstrap-seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=0, help="moving-average window; 0 = 10%% of each run")
    ap.add_argument("--tolerance", type=float, default=0.05)
    ap.add_argument("--curves", default=str(CURVES_LONG.relative_to(ROOT)), help="Person 4 learning_curves_long.csv")
    ap.add_argument("--skip-single-agent", action="store_true")
    ap.add_argument("--skip-convergence", action="store_true")
    ap.add_argument("--time-training", type=int, default=0, metavar="EPISODES",
                    help="also time this many training episodes per algorithm (0 = skip)")
    ap.add_argument("--output-dir", default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    if args.episodes < 1:
        ap.error("--episodes must be positive")
    if args.workers < 1:
        ap.error("--workers must be at least 1")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    argv_text = [a if " " not in a else f'"{a}"' for a in (sys.argv[1:] if argv is None else argv)]
    out = Path(args.output_dir)
    out = out if out.is_absolute() else ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    seeds = range(args.start_seed, args.start_seed + args.episodes)
    cfg = load_config()
    ctx = dict(args=args, argv=argv_text)

    # Stage A + C
    jobs = build_jobs(args.algorithms, args.profiles, seeds, args.carry_streak)
    print(f"[A] evaluating {len(jobs)} policies on {args.episodes * len(args.profiles)} cases each ...", flush=True)
    rows = evaluate_multiagent(jobs, args.workers)
    fields = p3.EPISODE_FIELDS + ["family", "algorithm", "config", "variant", "train_seed"]
    write_csv(out / "episodes_multiagent.csv", rows, fields)
    summaries = policy_summaries(rows, args.profiles)
    write_csv(out / "summary_by_policy.csv", summaries)
    seed_rows = seed_table(summaries)
    write_csv(out / "per_seed_results.csv", seed_rows)
    multi = multi_seed_summary(seed_rows)
    write_csv(out / "multi_seed_summary.csv", multi)
    comparison = comparison_table(summaries, multi)
    write_csv(out / "comparison_table.csv", comparison)
    ctx.update(comparison=comparison, multi_seed=multi)

    # Stage D
    single_rows, single_sum = [], []
    if not args.skip_single_agent:
        print("[D] evaluating the single-agent policies ...", flush=True)
        single_rows = run_single_agent(args.episodes, args.start_seed, args.profiles)
        single_sum = single_summaries(single_rows, args.profiles)
        write_csv(out / "single_agent_episodes.csv", single_rows)
        write_csv(out / "single_agent_summary.csv", single_sum)
        svm = single_vs_multi(single_sum, comparison)
        write_csv(out / "single_vs_multi.csv", svm)
        ctx["single_vs_multi"] = svm
        plot_single_vs_multi(svm, out / "single_vs_multi.png")

    pair_rows = rows + [dict(r, profile=r["profile"], seed=r["seed"]) for r in single_rows]
    pairs = build_pairs(summaries, {r["policy"] for r in single_rows})
    paired = paired_table(pair_rows, pairs, args.profiles, args.bootstrap_resamples, args.bootstrap_seed)
    write_csv(out / "paired_comparisons.csv", paired)
    ctx["paired"] = paired

    # Stage B
    if not args.skip_convergence:
        print("[B] convergence analysis ...", flush=True)
        curves = Path(args.curves)
        conv = run_convergence(curves if curves.is_absolute() else ROOT / curves, args.window, args.tolerance)
        write_csv(out / "convergence_by_seed.csv", conv["per_seed"])
        write_csv(out / "convergence_summary.csv", conv["summary"])
        write_csv(out / "learning_gain.csv", conv["gain_rows"])
        write_csv(out / "learning_gain_per_seed.csv", conv["gain_per_seed"])
        write_csv(out / "convergence_tolerance_sensitivity.csv", conv["sensitivity"])
        p3.plot_curves(conv["series"], out / "learning_curves.png")
        plot_gain(conv["gains"], out / "learning_gain.png")
        ctx["conv"] = conv

    if args.time_training:
        print("[time] timing training ...", flush=True)
        ctx["training_time"] = time_training(args.time_training, cfg)
        write_csv(out / "training_time.csv", ctx["training_time"])

    checks = reproduction_checks(args, summaries, single_sum)
    write_csv(out / "reproduction_check.csv", checks)
    ctx["checks"] = checks

    # Stage E: graphs and report
    plot_pass_rates(comparison, out / "pass_rate_comparison.png")
    plot_metric_panels(comparison, out / "metrics_panel.png")
    plot_multi_seed(seed_rows, multi, out / "multi_seed_pass_rate.png")
    plot_profiles(summaries, comparison, args.profiles, out / "pass_rate_by_profile.png")
    write_results_md(out / "results.md", ctx)
    (out / "run_manifest.json").write_text(json.dumps(dict(
        note=SENTENCE, command=argv_text, episodes_per_profile=args.episodes, profiles=args.profiles,
        start_seed=args.start_seed, carry_streak=args.carry_streak, policies_evaluated=[j["name"] for j in jobs],
        single_agent_policies=sorted({r["policy"] for r in single_rows}), curves=args.curves,
        reproduction_checks=dict(total=len(checks), matching=sum(bool(c["match"]) for c in checks))), indent=2),
        encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
