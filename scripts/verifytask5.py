"""Check Person 5's deliverables against the task description (Person 5).

Usage (project root, .venv active):
    python scripts/verifytask5.py            # fast checks (about 1 minute)
    python scripts/verifytask5.py --retrain  # also retrain the alternative policy
                                                # (about 5 minutes) and compare it
Exit code 0 = every check passed.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines import FixedSequencePolicy, RuleBasedPolicy  # noqa: E402
from src.rl import QLearningPolicy, RewardConfig  # noqa: E402
from src.simulator import PROFILE_NAMES, LearningEnv, run_episode  # noqa: E402
from src.simulator.observation import FORBIDDEN_KEYS  # noqa: E402

RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    out = ROOT / "outputs"

    # 1. Alternative policy: only the reward differs from the main policy.
    main_p, alt_p = (
        load(out / "main_policy.json"),
        load(out / "alternative_policy.json"),
    )
    mm, am = main_p["training_metadata"], alt_p["training_metadata"]
    same_keys = [k for k in mm if k not in ("reward_config", "metrics")]
    different = [k for k in same_keys if mm[k] != am[k]]
    check(
        "Alternative policy: algorithm, episodes, seed and all hyperparameters equal the main policy",
        not different,
        f"differences: {different}"
        if different
        else f"{len(same_keys)} settings compared",
    )
    changed = sorted(
        k
        for k in mm["reward_config"]
        if mm["reward_config"][k] != am["reward_config"][k]
    )
    check(
        "Alternative policy: reward weights differ",
        bool(changed),
        f"changed: {changed}",
    )
    check(
        "Alternative policy: reward stored in the file equals the reward used in training metadata",
        alt_p["reward_config"] == am["reward_config"],
    )
    check(
        "Alternative policy: same action space as the main policy",
        main_p["action_table"] == alt_p["action_table"],
    )
    check(
        "Alternative policy: reward config is valid",
        RewardConfig.from_dict(alt_p["reward_config"]) is not None,
    )

    # 2. Baselines never read hidden simulator information.
    banned = set(FORBIDDEN_KEYS) | {
        "_true_mastery",
        "debug_true_mastery",
        "_student",
        "_state",
        "learner_state",
    }
    for name in ("fixed_sequence", "rule_based"):
        text = (ROOT / "src" / "baselines" / f"{name}.py").read_text(encoding="utf-8")
        code = re.sub(r'""".*?"""', "", text, flags=re.S)
        used = sorted(w for w in banned if re.search(rf"\b{re.escape(w)}\b", code))
        check(
            f"Baseline {name}: no hidden-information names in its code",
            not used,
            f"found: {used}" if used else "",
        )

    # 3. Smoke test: every policy finishes episodes using only eligible actions.
    policies = {
        "main_rl": lambda: QLearningPolicy.load(out / "main_policy.json"),
        "alternative_rl": lambda: QLearningPolicy.load(out / "alternative_policy.json"),
        "fixed_sequence": FixedSequencePolicy,
        "rule_based": RuleBasedPolicy,
    }
    env = LearningEnv()
    for name, factory in policies.items():
        try:
            for profile in PROFILE_NAMES:
                for seed in (1_000_000, 1_000_001, 1_000_002):
                    run_episode(env, factory(), profile=profile, seed=seed)
            check(
                f"Policy {name}: 9 episodes finished, only eligible actions chosen",
                True,
            )
        except Exception as exc:  # noqa: BLE001
            check(
                f"Policy {name}: 9 episodes finished, only eligible actions chosen",
                False,
                repr(exc),
            )

    # 4. Saved evaluation: same learners for every policy, evaluation seeds far from training seeds.
    with (out / "evaluation" / "episodes.csv").open(encoding="utf-8") as handle:
        episodes = list(csv.DictReader(handle))
    by_policy: dict = {}
    for row in episodes:
        by_policy.setdefault(row["policy"], []).append(
            (row["profile"], int(row["seed"]))
        )
    check(
        "Evaluation: the 4 expected policies are present",
        set(by_policy) == set(policies),
        str(sorted(by_policy)),
    )
    sets = {name: sorted(rows) for name, rows in by_policy.items()}
    check(
        "Evaluation: every policy ran on exactly the same (profile, seed) learners",
        len({tuple(v) for v in sets.values()}) == 1,
    )
    check(
        "Evaluation: every evaluation seed is >= 1,000,000 (training seeds below 100,000)",
        min(seed for rows in by_policy.values() for _, seed in rows) >= 1_000_000,
    )
    counts = {len(v) for v in by_policy.values()}
    check(
        "Evaluation: same number of episodes for every policy",
        len(counts) == 1,
        f"episodes per policy: {counts}",
    )

    # 5. Saved summary equals a recomputation from the per-episode rows; handoff quotes the same numbers.
    with (out / "evaluation" / "summary.csv").open(encoding="utf-8") as handle:
        summary = list(csv.DictReader(handle))
    mismatches = []
    for row in summary:
        mine = [
            r
            for r in episodes
            if r["policy"] == row["policy"]
            and (row["profile"] == "all" or r["profile"] == row["profile"])
        ]
        rate = sum(r["course_completed"] == "True" for r in mine) / len(mine)
        attempts = sum(int(r["attempts_used"]) for r in mine) / len(mine)
        if (
            abs(rate - float(row["pass_rate"])) > 1e-9
            or abs(attempts - float(row["mean_attempts_used"])) > 1e-9
        ):
            mismatches.append((row["policy"], row["profile"]))
    check(
        "summary.csv equals a recomputation from episodes.csv",
        not mismatches,
        str(mismatches) if mismatches else "",
    )
    handoff = (out / "final_results/results_table.md").read_text(encoding="utf-8")
    missing = [
        f"{r['policy']}/{r['profile']}"
        for r in summary
        if f"{float(r['pass_rate']):.1%}" not in handoff
    ]
    check(
        "Generated results table reports every pass rate from summary.csv",
        not missing,
        f"missing: {missing}" if missing else "",
    )

    # 6. Optional: the saved alternative policy is exactly what the documented command produces.
    if args.retrain:
        from src.rl.training import train_q_learning

        policy, _ = train_q_learning(
            **{
                k: am[k]
                for k in (
                    "episodes",
                    "seed",
                    "learning_rate",
                    "discount_factor",
                    "epsilon_start",
                    "epsilon_end",
                    "epsilon_decay",
                )
            },
            reward_config=RewardConfig.from_dict(alt_p["reward_config"]),
        )
        check(
            "Retraining with the documented settings reproduces the saved alternative policy exactly",
            policy.q_values == {s: dict(v) for s, v in alt_p["q_values"].items()},
        )

    failed = RESULTS.count(False)
    print(f"\n{len(RESULTS) - failed} of {len(RESULTS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
