"""Person 6: build the final results table (both RL policies + both baselines).

Usage (from the project root, .venv active):
    python scripts/final_results_table.py                  # use saved outputs/evaluation/episodes.csv
    python scripts/final_results_table.py --rerun 300      # rerun Person 5's evaluation first (~4 min)

Writes outputs/final_results/results_table.{md,csv,json}.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.final_eval.results_table import (  # noqa: E402
    build_results_table,
    check_same_cases,
    format_console,
    load_episodes,
    write_table,
)


def _rerun_evaluation(episodes: int, output_dir: Path) -> None:
    spec = importlib.util.spec_from_file_location("evaluate_policies", ROOT / "scripts" / "evaluate_policies.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    policies = module.build_policies(ROOT / "outputs" / "main_policy.json",
                                     ROOT / "outputs" / "alternative_policy.json")
    summary, episode_rows = module.evaluate(policies, episodes, module.DEFAULT_EVAL_SEED)
    output_dir.mkdir(parents=True, exist_ok=True)
    module.write_csv(output_dir / "summary.csv", summary)
    module.write_csv(output_dir / "episodes.csv", episode_rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--episodes-csv",
        type=Path,
        default=ROOT / "outputs" / "evaluation" / "episodes.csv",
    )
    parser.add_argument(
        "--rerun",
        type=int,
        default=None,
        metavar="N",
        help="rerun the held-out evaluation with N learners per profile first",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs" / "final_results"
    )
    args = parser.parse_args()

    if args.rerun is not None:
        print(f"Re-running held-out evaluation: {args.rerun} learners per profile ...")
        _rerun_evaluation(args.rerun, args.episodes_csv.parent)

    rows = load_episodes(args.episodes_csv)
    meta = check_same_cases(rows)
    meta["source"] = (
        str(args.episodes_csv.relative_to(ROOT))
        if args.episodes_csv.is_relative_to(ROOT)
        else str(args.episodes_csv)
    )
    table = build_results_table(rows)
    paths = write_table(table, args.output_dir, meta)
    if "exercises" in rows[0]:
        from scripts.research_outputs import build

        build(rows, table, args.output_dir, ROOT)

    print(f"Policies: {', '.join(meta['policies'])}")
    print(
        f"Same held-out learners for every policy: {meta['learners_per_profile']} per profile "
        f"x {len(meta['profiles'])} profiles = {meta['learners_per_policy']} "
        f"(seeds {meta['seed_min']}-{meta['seed_max']}), activity limit 60, success = final passed\n"
    )
    print(format_console(table))
    print(
        "\nActivities/attempts to goal are averaged over learners who reached the goal only."
    )
    print(
        f"\nSaved: {paths['md'].relative_to(ROOT)}, {paths['csv'].name}, {paths['json'].name}"
    )


if __name__ == "__main__":
    main()
