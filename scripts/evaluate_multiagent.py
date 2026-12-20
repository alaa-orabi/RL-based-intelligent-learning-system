"""Evaluate joint (Assessor + Tutor) policies on identical (profile, seed) cases of MultiAgentEnv.

Method A: outcome metrics per policy and profile (pass rate with Wilson 95% interval, attempts, premature finals,
          exit evaluations, repetition, mean returns, seconds per episode) plus paired comparisons.
Method B: learning-curve and convergence analysis from training-log CSVs.
All results come from a simulator, not real students.

Policy spec:  --policy NAME=ASSESSOR,TUTOR
  ASSESSOR: rule | always_final | selected (assessor_v2/selection.json) | file:PATH (AssessorPolicy JSON)
  TUTOR:    rule | first | random | main | learned (tutor/policies/baseline_1200.json) | file:PATH (TutorPolicy JSON)
Training log: --training-log [AGENT=]PATH   (CSV with episode and a return column; see load_training_log)
Example:  python scripts/evaluate_multiagent.py --episodes 300 --policy rule=rule,rule --policy learned=selected,learned
          --compare rule learned --training-log tutor=outputs/phase2/tutor/training_curves.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.agents.assessor import AlwaysFinalAssessor, AssessorPolicy, RuleAssessor
from src.agents.tutor import FirstEligibleTutor, RandomTutor, RuleTutor
from src.agents.tutor_training import build_tutor
from src.multiagent import metrics
from src.multiagent.env import ASSESSOR, SPLITS, MultiAgentEnv
from src.multiagent.loop import run_joint_episode
from src.simulator import PROFILE_NAMES

COLORS = ["#1656a1", "#07957d", "#d88918", "#8259a6", "#b5412f", "#5f6b73"]   # palette of scripts/research_outputs.py
DEFAULT_TUTOR = "outputs/phase2/tutor/policies/baseline_1200.json"
EPISODE_FIELDS = ["policy", "profile", "seed", "official", "passed", "exit", "truncated", "steps", "assessor_decisions",
                  "tutor_decisions", "voluntary", "forced", "repeats", "attempts", "mastery_gain", "tutor_return",
                  "assessor_return", "chosen_too_early", "forced_at_budget", "forced_other", "seconds"]
SENTENCE = "All results come from a simulator, not real students."


# ---------------------------------------------------------------- policy specs
def _path(text: str) -> Path:
    path = Path(text)
    return path if path.is_absolute() else ROOT / path


def assessor_factory(spec: str):
    """Spec -> function returning an Assessor callable (loaded once; the Assessors are stateless)."""
    if spec == "rule":
        return RuleAssessor
    if spec == "always_final":
        return AlwaysFinalAssessor
    if spec == "selected":
        sel = json.loads((ROOT / "outputs/phase2/assessor_v2/selection.json").read_text(encoding="utf-8"))
        spec = f"file:outputs/phase2/assessor_v2/policies/{sel['selected']}_{sel['representative_seed']}.json"
    if spec.startswith("file:"):
        policy = AssessorPolicy.load(_path(spec[5:]))
        return lambda: policy
    raise ValueError(f"Unknown Assessor spec {spec!r}")


def tutor_factory(spec: str):
    """Spec -> function returning a fresh-or-cached Tutor. RandomTutor is rebuilt per episode, as in run_cases."""
    if spec == "random":
        return lambda: RandomTutor(seed=0)
    if spec in ("rule", "first", "main"):
        return lambda: build_tutor(spec)
    if spec == "learned":
        spec = "file:" + DEFAULT_TUTOR
    if spec.startswith("file:"):
        path = _path(spec[5:])
        return lambda: build_tutor("learned", path)
    raise ValueError(f"Unknown Tutor spec {spec!r}")


def parse_policy(text: str) -> tuple:
    name, _, rest = text.partition("=")
    parts = rest.split(",")
    if not name or len(parts) != 2:
        raise argparse.ArgumentTypeError(f"--policy must look like NAME=ASSESSOR,TUTOR, got {text!r}")
    return name, assessor_factory(parts[0]), tutor_factory(parts[1]), rest


# ---------------------------------------------------------------- Method A
def run_cases(policies: list, profiles, seeds, carry_streak: bool) -> list:
    """Every policy plays every (profile, seed) case; one MultiAgentEnv per policy."""
    envs = {name: MultiAgentEnv(carry_streak=carry_streak) for name, *_ in policies}
    rows = []
    for profile in profiles:
        for seed in seeds:
            for name, make_assessor, make_tutor, _ in policies:
                events, last = [], {}

                def on_step(views, result):
                    out = result.outcomes[ASSESSOR]
                    if out.action == "TAKE_FINAL":
                        last.update(state=views[ASSESSOR].observation, forced=out.forced)

                start = time.perf_counter()
                row = run_joint_episode(envs[name], make_assessor(), make_tutor(), profile=profile, seed=seed,
                                        trace=events.append, on_step=on_step)
                seconds = time.perf_counter() - start
                flags = metrics.premature_flags(last.get("state"), last.get("forced", False), bool(row["official"]))
                assessor_return = sum(e["reward"] for e in events if e["agent"] == ASSESSOR)
                rows.append(dict(row, policy=name, assessor_return=assessor_return, seconds=seconds, **flags))
    return rows


def summaries(rows: list, policy_names: list, profiles: list) -> list:
    out = []
    for name in policy_names:
        for profile in [*profiles, "all"]:
            group = [r for r in rows if r["policy"] == name and (profile == "all" or r["profile"] == profile)]
            out.append(dict(policy=name, profile=profile, **metrics.summarise(group)))
    return out


def comparisons(rows: list, pairs: list, profiles: list, resamples: int, seed: int) -> list:
    passed = defaultdict(dict)
    for r in rows:
        passed[r["policy"]][(r["profile"], r["seed"])] = int(r["passed"])
    out = []
    for a, b in pairs:
        for profile in [*profiles, "all"]:
            pick = lambda d: {k: v for k, v in d.items() if profile == "all" or k[0] == profile}   # noqa: E731
            out.append(dict(policy_a=a, policy_b=b, profile=profile,
                            **metrics.paired_comparison(pick(passed[a]), pick(passed[b]), resamples, seed)))
    return out


# ---------------------------------------------------------------- Method B
RETURN_COLUMNS = ("return", "return_", "reward", "native_return")
LABEL_COLUMNS = ("label", "policy", "fit", "config", "run")


def load_training_log(path: Path, default_agent: str) -> dict:
    """{(agent, label): {seed: {episode: mean return}}} from a CSV with `episode` and one return column.

    Optional columns: agent, label|policy|fit|config|run, seed|training_seed, steps. Without a seed column a trailing
    `_<digits>` of the label is taken as the training seed (for example fit `baseline_1200`).
    """
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} is empty")
    keys = rows[0].keys()
    ret = next((c for c in RETURN_COLUMNS if c in keys), None)
    if "episode" not in keys or ret is None:
        raise ValueError(f"{path} needs an 'episode' column and one of {RETURN_COLUMNS}")
    label_col = next((c for c in LABEL_COLUMNS if c in keys), None)
    seed_col = next((c for c in ("seed", "training_seed") if c in keys), None)
    sums = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        label, seed = (r[label_col] if label_col else ""), (r[seed_col] if seed_col else None)
        match = re.fullmatch(r"(.*)_(\d+)", label)
        if seed is None and match:
            label, seed = match.group(1), match.group(2)
        sums[(r.get("agent") or default_agent, label)][seed if seed is not None else "0"][int(r["episode"])].append(float(r[ret]))
    return {k: {s: {e: sum(v) / len(v) for e, v in eps.items()} for s, eps in by_seed.items()} for k, by_seed in sums.items()}


def analyse_logs(logs: dict, window: int, tolerance: float) -> tuple:
    per_seed, summary, series = [], [], {}
    for (agent, label), by_seed in sorted(logs.items()):
        finals, settles = [], []
        for seed, eps in sorted(by_seed.items()):
            episodes = sorted(eps)
            res = metrics.analyse_curve(episodes, [eps[e] for e in episodes], window, tolerance)
            series[(agent, label, seed)] = res
            per_seed.append(dict(agent=agent, label=label, training_seed=seed, **{k: res[k] for k in (
                "n_episodes", "window", "final_ma", "convergence_episode", "settled")}))
            finals.append(res["final_ma"])
            settles.append(res["convergence_episode"] if res["settled"] else None)
        f, c = metrics.spread(finals), metrics.spread(settles)
        summary.append(dict(agent=agent, label=label, training_seeds=len(by_seed), settled_seeds=c["n"],
                            final_ma_mean=f["mean"], final_ma_sd=f["sd"], final_ma_min=f["min"], final_ma_max=f["max"],
                            convergence_mean=c["mean"], convergence_sd=c["sd"], convergence_min=c["min"],
                            convergence_max=c["max"]))
    return per_seed, summary, series


# ---------------------------------------------------------------- output
def write_csv(path: Path, rows: list, fields=None) -> None:
    fields = fields or list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(v, kind="num"):
    if v is None:
        return "n/a"
    return f"{v:.1%}" if kind == "pct" else (f"{v:.4g}" if isinstance(v, float) else str(v))


def table(headers: list, rows: list) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
                      *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


def plot_pass_rates(summary: list, names: list, profiles: list, path: Path) -> None:
    groups = [*profiles, "all"]
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, name in enumerate(names):
        rows = [next(r for r in summary if r["policy"] == name and r["profile"] == g) for g in groups]
        x = [j + (i - (len(names) - 1) / 2) * width for j in range(len(groups))]
        rate = [r["pass_rate"] for r in rows]
        err = [[max(0.0, r["pass_rate"] - r["pass_ci_low"]) for r in rows],       # clamp: a Wilson bound can miss the
               [max(0.0, r["pass_ci_high"] - r["pass_rate"]) for r in rows]]      # rate by ~1e-16 when it is 0 or 1
        ax.bar(x, rate, width, yerr=err, capsize=3, label=name, color=COLORS[i % len(COLORS)])
    ax.set(xticks=range(len(groups)), xticklabels=groups, ylim=(0, 1.04), ylabel="Official pass rate",
           title="Official pass rate with Wilson 95% intervals (simulator)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_curves(series: dict, path: Path) -> None:
    agents = sorted({k[0] for k in series})
    fig, axes = plt.subplots(1, len(agents), figsize=(5.6 * len(agents), 4.2), squeeze=False)
    for ax, agent in zip(axes[0], agents):
        labels = sorted({k[1] for k in series if k[0] == agent})
        for i, label in enumerate(labels):
            runs = [v for k, v in series.items() if k[:2] == (agent, label)]
            color, length = COLORS[i % len(COLORS)], min(len(r["ma"]) for r in runs)
            xs = runs[0]["ma_episodes"][:length]
            stack = [r["ma"][:length] for r in runs]
            ax.plot(xs, [sum(col) / len(col) for col in zip(*stack)], color=color, linewidth=1.5,
                    linestyle=("-", "--", ":")[i % 3],
                    label=f"{label or agent} ({len(runs)} seed{'s' * (len(runs) > 1)})")
            if len(runs) > 1:
                ax.fill_between(xs, [min(c) for c in zip(*stack)], [max(c) for c in zip(*stack)], color=color, alpha=0.18)
        ax.set(xlabel="Training episode", ylabel="Moving-average return", title=f"{agent}: training curves")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_report(path: Path, ctx: dict) -> None:
    a = ctx["args"]
    lines = ["# Multi-agent evaluation", "", f"**{SENTENCE}**", "",
             f"Command: `python scripts/evaluate_multiagent.py {' '.join(ctx['argv'])}`", ""]
    if ctx["summary"]:
        lines += ["## Method A: outcomes on identical cases", "",
                  f"{a.episodes} episodes per profile and policy, split `{a.split}`, seeds {a.start_seed} to "
                  f"{a.start_seed + a.episodes - 1}, Assessor streak carried: {a.carry_streak}. Every policy plays the same "
                  "(profile, seed) cases. Pass rate = official finals that were passed, over all episodes, with a Wilson 95% "
                  "interval. Premature finals follow `scripts/assessor_harness.py`: an official final taken while the Assessor "
                  "state was not confident; `chosen too early` = voluntary, `forced at budget` = no attempts left; both are "
                  "shares of official finals. Repetition = repeated Tutor actions over Tutor actions. Seconds are wall-clock "
                  "on the machine that ran the script.", ""]
        for profile in [*ctx["profiles"], "all"]:
            rows = [r for r in ctx["summary"] if r["profile"] == profile]
            lines += [f"### {profile}", "", table(
                ["policy", "n", "pass rate [95% CI]", "mean attempts", "too early", "forced at budget", "exit evals",
                 "repetition", "Assessor return", "Tutor return", "s/episode"],
                [[r["policy"], r["episodes"], f"{fmt(r['pass_rate'], 'pct')} [{fmt(r['pass_ci_low'], 'pct')}, "
                  f"{fmt(r['pass_ci_high'], 'pct')}]", fmt(r["mean_attempts"]), f"{r['chosen_too_early']} "
                  f"({fmt(r['chosen_too_early_rate'], 'pct')})", f"{r['forced_at_budget']} "
                  f"({fmt(r['forced_at_budget_rate'], 'pct')})", r["exit_evaluations"], fmt(r["repetition_rate"], "pct"),
                  fmt(r["mean_assessor_return"]), fmt(r["mean_tutor_return"]), fmt(r["mean_seconds_per_episode"])]
                 for r in rows]), ""]
        lines += ["![Pass rate](pass_rate.png)", ""]
    if ctx["pairs"]:
        lines += ["## Paired comparison (pass rate, A minus B)", "",
                  f"Paired percentile bootstrap of the per-case difference ({a.bootstrap_resamples} resamples, seed "
                  f"{a.bootstrap_seed}) and an exact two-sided McNemar test on the discordant cases.", "",
                  table(["A", "B", "profile", "cases", "A pass", "B pass", "difference [95% CI]", "only A", "only B",
                         "McNemar p"],
                        [[r["policy_a"], r["policy_b"], r["profile"], r["cases"], fmt(r["pass_rate_a"], "pct"),
                          fmt(r["pass_rate_b"], "pct"), f"{fmt(r['diff'])} [{fmt(r['diff_ci_low'])}, {fmt(r['diff_ci_high'])}]",
                          r["only_a_passed"], r["only_b_passed"], fmt(r["mcnemar_p"])] for r in ctx["pairs"]]), ""]
    if ctx["curve_summary"]:
        lines += ["## Method B: learning curves and convergence", "",
                  f"Trailing moving average over full windows (window: {a.window or '10% of the length of each run'} episodes). "
                  f"Convergence = first episode from which the moving average stays within {a.tolerance:.0%} of its final "
                  "value. A run counts as *settled* only if it stayed in that band for at least one full window; the "
                  "convergence statistics use settled runs only (the per-seed table has the literal episode and the flag in "
                  "`convergence_by_seed.csv`). Spread is across training seeds (sample standard deviation; n/a for one "
                  "seed).", "",
                  table(["agent", "label", "seeds", "settled", "final MA mean", "final MA sd", "final MA min..max",
                         "convergence mean", "sd", "min..max"],
                        [[r["agent"], r["label"] or "-", r["training_seeds"], r["settled_seeds"], fmt(r["final_ma_mean"]),
                          fmt(r["final_ma_sd"]), f"{fmt(r['final_ma_min'])}..{fmt(r['final_ma_max'])}",
                          fmt(r["convergence_mean"]), fmt(r["convergence_sd"]),
                          f"{fmt(r['convergence_min'])}..{fmt(r['convergence_max'])}"] for r in ctx["curve_summary"]]), "",
                  "![Learning curves](learning_curves.png)", ""]
    lines += ["## Limits", "",
              "- Existing Assessor and Tutor policies were each trained against a fixed partner; unless a policy came from "
              "joint training, its result here is not a joint-training result.",
              "- Intervals describe sampling variation over simulated learners, not uncertainty about real learners.",
              f"- {SENTENCE}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", action="append", type=parse_policy, default=[], metavar="NAME=ASSESSOR,TUTOR")
    ap.add_argument("--episodes", type=int, default=300, help="episodes per profile (default 300)")
    ap.add_argument("--split", choices=sorted(SPLITS), default="test")
    ap.add_argument("--start-seed", type=int, default=None, help="default: first seed of the split")
    ap.add_argument("--profiles", nargs="+", choices=PROFILE_NAMES, default=list(PROFILE_NAMES))
    ap.add_argument("--carry-streak", action="store_true", help="carry the Assessor streak (default: like run_episode)")
    ap.add_argument("--compare", nargs=2, action="append", default=[], metavar=("A", "B"),
                    help="paired comparison of two policy names (default: every pair)")
    ap.add_argument("--bootstrap-resamples", type=int, default=10000)
    ap.add_argument("--bootstrap-seed", type=int, default=0)
    ap.add_argument("--training-log", action="append", default=[], metavar="[AGENT=]PATH")
    ap.add_argument("--window", type=int, default=0, help="moving-average window; 0 = 10%% of each run")
    ap.add_argument("--tolerance", type=float, default=0.05, help="relative band for convergence (default 5%%)")
    ap.add_argument("--output-dir", default="outputs/phase2/multiagent_eval")
    args = ap.parse_args()
    if not args.policy and not args.training_log:
        ap.error("give at least one --policy or --training-log")
    if args.episodes < 1:
        ap.error("--episodes must be positive")
    args.start_seed = SPLITS[args.split][0] if args.start_seed is None else args.start_seed
    out = _path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    argv = [a if " " not in a else f'"{a}"' for a in sys.argv[1:]]
    ctx = dict(args=args, argv=argv, profiles=args.profiles, summary=[], pairs=[], curve_summary=[])
    names = [p[0] for p in args.policy]
    if len(set(names)) != len(names):
        ap.error("policy names must be unique")
    if args.policy:
        rows = run_cases(args.policy, args.profiles, range(args.start_seed, args.start_seed + args.episodes), args.carry_streak)
        ctx["summary"] = summaries(rows, names, args.profiles)
        pairs = [tuple(p) for p in args.compare] or [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
        unknown = {n for p in pairs for n in p} - set(names)
        if unknown:
            ap.error(f"--compare names not in --policy: {sorted(unknown)}")
        ctx["pairs"] = comparisons(rows, pairs, args.profiles, args.bootstrap_resamples, args.bootstrap_seed)
        write_csv(out / "episodes.csv", rows, EPISODE_FIELDS)
        write_csv(out / "summary.csv", ctx["summary"])
        if ctx["pairs"]:
            write_csv(out / "paired_comparisons.csv", ctx["pairs"])
        plot_pass_rates(ctx["summary"], names, args.profiles, out / "pass_rate.png")
    series = {}
    if args.training_log:
        logs = {}
        for item in args.training_log:
            agent, sep, rest = item.partition("=")
            agent, path = (agent, rest) if sep else ("", item)
            logs.update(load_training_log(_path(path), agent or Path(path).stem))
        per_seed, ctx["curve_summary"], series = analyse_logs(logs, args.window, args.tolerance)
        write_csv(out / "convergence_by_seed.csv", per_seed)
        write_csv(out / "convergence_summary.csv", ctx["curve_summary"])
        plot_curves(series, out / "learning_curves.png")
    (out / "summary.json").write_text(json.dumps(dict(
        note=SENTENCE, command=argv, episodes_per_profile=args.episodes, split=args.split, start_seed=args.start_seed,
        carry_streak=args.carry_streak, policies={p[0]: p[3] for p in args.policy}, summary=ctx["summary"],
        paired_comparisons=ctx["pairs"], convergence=ctx["curve_summary"]), indent=2), encoding="utf-8")
    write_report(out / "results.md", ctx)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
