"""Person 6: final results table for both RL policies and both baselines.

Input is the per-episode file written by Person 5's `scripts/evaluate_policies.py`
(every policy is run on exactly the same held-out simulated learners, with the
same 60-attempt activity limit and the same success criterion).

Metrics per (policy, profile):
  * goal completion rate  = share of learners who passed the official final
                            (>= 0.70) -> `course_completed`; 95% Wilson interval
  * mean final score      = mean final-assessment score over every learner who
                            took the final (official or exit evaluation)
  * activities to goal    = mean number of recommended learning activities
                            (lessons + exercises, i.e. steps minus the final)
                            among learners who REACHED the goal
  * attempts to goal      = mean counted learning attempts (budget units, limit
                            60) among learners who reached the goal
  * exit evaluations      = learners who used up the budget before the final
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import mean, median

POLICY_ORDER = ("main_rl", "alternative_rl", "rule_based", "fixed_sequence")
POLICY_LABELS = {
    "main_rl": "Main RL (Q-learning)",
    "alternative_rl": "Alternative RL (efficiency reward)",
    "rule_based": "Rule-based baseline",
    "fixed_sequence": "Fixed-sequence baseline",
}
PROFILE_ORDER = ("beginner", "intermediate", "advanced", "all")
ACTIVITY_LIMIT = 60


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _to_bool(value) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes")


def _to_float(value) -> float | None:
    if value is None or str(value).strip() in ("", "None", "nan"):
        return None
    return float(value)


def load_episodes(path: str | Path) -> list[dict]:
    """Read episodes.csv into typed rows."""
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row = {
                "policy": raw["policy"],
                "profile": raw["profile"],
                "seed": int(raw["seed"]),
                "termination_reason": raw["termination_reason"],
                "course_completed": _to_bool(raw["course_completed"]),
                "final_score": _to_float(raw["final_score"]),
                "final_mode": raw.get("final_mode") or None,
                "attempts_used": int(raw["attempts_used"]),
                "num_steps": int(raw["num_steps"]),
            }
            if "exercises" in raw:
                for key in (
                    "exercises",
                    "repeats",
                    "repeats_after_mastery",
                    "max_same_exercise",
                    "difficulty_matches",
                    "premature",
                    "premature_at_budget",
                    "sparse_official",
                    "official",
                ):
                    row[key] = int(raw.get(key, 0))
                for key, value in raw.items():
                    if key.startswith(
                        ("pre_", "post_", "gain_", "mastery_", "hidden_gain")
                    ):
                        row[key] = _to_float(value)
                row["exercise_curve"] = raw["exercise_curve"]
            rows.append(row)
    if not rows:
        raise ValueError(f"No episodes found in {path}")
    return rows


def check_same_cases(rows: list[dict]) -> dict:
    """Verify that every policy saw exactly the same (profile, seed) learners
    and that nobody exceeded the activity limit. Raises on violation."""
    cases: dict[str, set] = {}
    for row in rows:
        keys = cases.setdefault(row["policy"], set())
        key = (row["profile"], row["seed"])
        if key in keys:
            raise ValueError("Duplicate policy/profile/seed case")
        keys.add(key)
        if row["attempts_used"] > ACTIVITY_LIMIT:
            raise ValueError(
                f"{row['policy']} exceeded the {ACTIVITY_LIMIT}-attempt limit"
            )
    reference = next(iter(cases.values()))
    for policy, policy_cases in cases.items():
        if policy_cases != reference:
            raise ValueError(f"Policy {policy} was not evaluated on the same learners")
    seeds = sorted({seed for _, seed in reference})
    profiles = sorted({profile for profile, _ in reference})
    return {
        "policies": sorted(cases),
        "learners_per_policy": len(reference),
        "profiles": profiles,
        "learners_per_profile": len(reference) // len(profiles),
        "seed_min": seeds[0],
        "seed_max": seeds[-1],
    }


def _activities(row: dict) -> int:
    """Learning activities = steps that were not the final assessment."""
    took_final = row["final_score"] is not None
    return row["num_steps"] - (1 if took_final else 0)


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    reached = [r for r in rows if r["course_completed"]]
    low, high = wilson_interval(len(reached), n)
    scores = [r["final_score"] for r in rows if r["final_score"] is not None]
    from src.final_eval.metrics import extra_summary

    return {
        **(extra_summary(rows) if rows and "exercises" in rows[0] else {}),
        "learners": n,
        "goal_completion_rate": len(reached) / n if n else 0.0,
        "ci_low": low,
        "ci_high": high,
        "mean_final_score": mean(scores) if scores else None,
        "mean_activities_to_goal": mean(_activities(r) for r in reached)
        if reached
        else None,
        "median_activities_to_goal": median(_activities(r) for r in reached)
        if reached
        else None,
        "mean_attempts_to_goal": mean(r["attempts_used"] for r in reached)
        if reached
        else None,
        "mean_attempts_all": mean(r["attempts_used"] for r in rows) if rows else None,
        "final_failed": sum(r["termination_reason"] == "final_failed" for r in rows),
        "exit_evaluations": sum(
            r["termination_reason"] == "exit_evaluation_completed" for r in rows
        ),
    }


def build_results_table(rows: list[dict]) -> list[dict]:
    policies = [p for p in POLICY_ORDER if any(r["policy"] == p for r in rows)]
    policies += sorted({r["policy"] for r in rows} - set(policies))
    table = []
    for policy in policies:
        mine = [r for r in rows if r["policy"] == policy]
        for profile in PROFILE_ORDER:
            subset = mine if profile == "all" else [r for r in mine if r["profile"] == profile]
            if subset:
                table.append({"policy": policy, "profile": profile, **summarise(subset)})
    return table


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _num(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def format_markdown(table: list[dict], profiles: tuple[str, ...] = PROFILE_ORDER) -> str:
    lines = [
        "| Policy | Profile | Goal completion | 95% CI | Mean final score | "
        "Activities to goal | Attempts to goal (/60) | Exit evals |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in table:
        if row["profile"] not in profiles:
            continue
        bold = "**" if row["profile"] == "all" else ""
        lines.append(
            f"| {POLICY_LABELS.get(row['policy'], row['policy'])} | {row['profile']} | "
            f"{bold}{_pct(row['goal_completion_rate'])}{bold} | "
            f"[{_pct(row['ci_low'])}, {_pct(row['ci_high'])}] | "
            f"{_pct(row['mean_final_score'])} | {_num(row['mean_activities_to_goal'])} | "
            f"{_num(row['mean_attempts_to_goal'])} | {row['exit_evaluations']} |"
        )
    return "\n".join(lines)


def format_console(table: list[dict]) -> str:
    header = (f"{'policy':<16}{'profile':<14}{'goal rate':>10}{'95% CI':>17}"
              f"{'final score':>13}{'activities':>12}{'attempts':>10}{'exit evals':>12}")
    lines = [header, "-" * len(header)]
    previous = None
    for row in table:
        if previous and row["policy"] != previous:
            lines.append("")
        previous = row["policy"]
        ci = f"[{row['ci_low']:.2f}, {row['ci_high']:.2f}]"
        lines.append(
            f"{row['policy']:<16}{row['profile']:<14}{_pct(row['goal_completion_rate']):>10}{ci:>17}"
            f"{_pct(row['mean_final_score']):>13}{_num(row['mean_activities_to_goal']):>12}"
            f"{_num(row['mean_attempts_to_goal']):>10}{row['exit_evaluations']:>12}"
        )
    return "\n".join(lines)


def write_table(
    table: list[dict], output_dir: str | Path, meta: dict
) -> dict[str, Path]:
    import json

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "results_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    json_path = out / "results_table.json"
    json_path.write_text(
        json.dumps({"meta": meta, "rows": table}, indent=2), encoding="utf-8"
    )
    md_path = out / "results_table.md"
    md_path.write_text(
        "# Final comparison: RL policies vs baselines\n\n"
        f"Same {meta['learners_per_profile']} held-out simulated learners per profile "
        f"({meta['learners_per_policy']} in total) for every policy "
        f"(seeds {meta['seed_min']:,}-{meta['seed_max']:,}, never used in training), "
        f"activity limit {ACTIVITY_LIMIT} attempts, success = official final passed (>= 70%).\n\n"
        "## Overall\n\n" + format_markdown(table, ("all",)) + "\n\n"
        "## By learner profile\n\n"
        + format_markdown(table, PROFILE_ORDER[:-1])
        + "\n\n"
        "*Activities to goal* and *attempts to goal* are averaged over learners who reached the "
        "goal only. *Activities* include lessons, exercises, challenges and checkpoints. *Attempts* are budget units "
        "(one per lesson, ordinary practice item, checkpoint form or challenge form).\n",
        encoding="utf-8",
    )
    return {"csv": csv_path, "json": json_path, "md": md_path}
