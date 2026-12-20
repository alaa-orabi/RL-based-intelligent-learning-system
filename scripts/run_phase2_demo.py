"""Person 6 (Phase 2): command-line demo of the two agents, the RL techniques and both XAI methods.

Plays one held-out test learner with Person 4's saved agent pair, explains every decision (counterfactuals for
the Assessor, feature importance for the Tutor), plays the same learner with every technique, and measures how
often each kind of explanation applies over a sample of test learners.

Writes to outputs/phase2/person6/:
  demo_episode.json / demo_episode.md   the explained episode (evidence of interaction and XAI)
  technique_on_same_learner.csv         the same learner played by Q-learning, SARSA and DQN
  xai_coverage.csv                      share of decisions each explanation covers, per technique and profile

Run (from the project folder):
  python scripts/run_phase2_demo.py                      # default case, a few minutes with the coverage table
  python scripts/run_phase2_demo.py --coverage 0         # demo only, a few seconds
  python scripts/run_phase2_demo.py --algorithm sarsa --profile intermediate --learner-seed 1000010
  python scripts/run_phase2_demo.py --search 40          # list test learners that show both explanations
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.final_eval.joint_demo import (  # noqa: E402
    ALGORITHMS, DEFAULT_CASE, GROUP_LABELS, PROFILES, TEST_SEEDS, TRAINING_SEEDS,
    compare_techniques, episode_markdown, load_pair, run_explained_episode,
)

OUT = ROOT / "outputs" / "phase2" / "person6"


def showcase(episode: dict) -> bool:
    """A learner worth demonstrating: passes, and one step is explained by both methods."""
    both = [s for s in episode["steps"] if s["assessor"]["explanation"]["status"] == "flipped"
            and s["tutor"] and s["tutor"]["explanation"].get("applicable")]
    return episode["outcome"]["passed"] and bool(both)


def coverage(algorithms, per_profile: int, training_seed: int) -> list[dict]:
    rows = []
    for algorithm in algorithms:
        pair = load_pair(algorithm, training_seed)
        for profile in PROFILES:
            totals = dict(episodes=0, passed=0, assessor_decisions=0, assessor_forced=0, assessor_flipped=0,
                          assessor_no_witness=0, tutor_decisions=0, tutor_with_attribution=0, seconds=0.0)
            for seed in range(TEST_SEEDS.start, TEST_SEEDS.start + per_profile):
                start = time.perf_counter()
                ep = run_explained_episode(algorithm, training_seed, profile, seed, pair=pair)
                totals["seconds"] += time.perf_counter() - start
                c = ep["xai_counts"]
                totals["episodes"] += 1
                totals["passed"] += int(ep["outcome"]["passed"])
                totals["assessor_decisions"] += len(ep["steps"])
                totals["tutor_decisions"] += sum(1 for s in ep["steps"] if s["tutor"])
                for key in ("assessor_forced", "assessor_flipped", "assessor_no_witness", "tutor_with_attribution"):
                    totals[key] += c[key]
            a, t = totals["assessor_decisions"], totals["tutor_decisions"]
            voluntary = a - totals["assessor_forced"]
            rows.append({
                "technique": ALGORITHMS[algorithm], "training_seed": training_seed, "profile": profile,
                "episodes": totals["episodes"], "passed": totals["passed"],
                "assessor_decisions": a, "assessor_forced_share": round(totals["assessor_forced"] / a, 4),
                "assessor_voluntary": voluntary,
                "counterfactual_found_share_of_voluntary": round(totals["assessor_flipped"] / voluntary, 4) if voluntary else None,
                "tutor_decisions": t,
                "tutor_attribution_share": round(totals["tutor_with_attribution"] / t, 4) if t else None,
                "seconds_per_explained_episode": round(totals["seconds"] / totals["episodes"], 3),
            })
            print(f"  {ALGORITHMS[algorithm]:<20} {profile:<12} counterfactual on "
                  f"{rows[-1]['counterfactual_found_share_of_voluntary']} of voluntary Assessor decisions, "
                  f"attribution on {rows[-1]['tutor_attribution_share']} of Tutor decisions")
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_episode(episode: dict, limit: int) -> None:
    case, out = episode["case"], episode["outcome"]
    print(f"\n{case['algorithm_label']} agents (training seed {case['training_seed']}), "
          f"{case['profile']} test learner {case['learner_seed']}")
    print(f"Result: {'PASSED' if out['passed'] else 'not passed'} | steps {out['steps']} | attempts "
          f"{out['attempts_used']}/60 | mastery gain {out['mastery_gain']:.1f} | Assessor reward "
          f"{out['assessor_return']:.2f} | Tutor reward {out['tutor_return']:.2f}")
    shown = 0
    for s in episode["steps"]:
        a, t = s["assessor"], s["tutor"]
        interesting = (a["explanation"]["status"] == "flipped"
                       or (t and t["explanation"] and t["explanation"].get("applicable")))
        if not interesting:
            continue
        print(f"\n[step {s['step']}] Assessor: {a['action']} -> {a['explanation']['sentence']}")
        if t:
            ex = t["explanation"]
            print(f"           Tutor: {t['title']} -> {ex['summary']}")
            if ex.get("applicable"):
                ranked = sorted(ex["attributions"].items(), key=lambda kv: -abs(kv[1]))[:3]
                print("           top groups: " + ", ".join(f"{GROUP_LABELS[g]} {v:+.3f}" for g, v in ranked))
        shown += 1
        if shown >= limit:
            break


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algorithm", choices=list(ALGORITHMS), default=DEFAULT_CASE["algorithm"])
    parser.add_argument("--training-seed", type=int, choices=TRAINING_SEEDS, default=DEFAULT_CASE["training_seed"])
    parser.add_argument("--profile", choices=PROFILES, default=DEFAULT_CASE["profile"])
    parser.add_argument("--learner-seed", type=int, default=DEFAULT_CASE["learner_seed"])
    parser.add_argument("--coverage", type=int, default=20,
                        help="test learners per profile for the XAI coverage table (0 skips it)")
    parser.add_argument("--search", type=int, default=0,
                        help="instead of the demo, list showcase learners among the first N test seeds")
    parser.add_argument("--show", type=int, default=6, help="explained decisions to print")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()

    if args.search:
        pair = load_pair(args.algorithm, args.training_seed)
        for profile in PROFILES:
            for seed in range(TEST_SEEDS.start, TEST_SEEDS.start + args.search):
                ep = run_explained_episode(args.algorithm, args.training_seed, profile, seed, pair=pair)
                if showcase(ep):
                    print(profile, seed, ep["xai_counts"])
        return

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    episode = run_explained_episode(args.algorithm, args.training_seed, args.profile, args.learner_seed)
    print_episode(episode, args.show)
    (out_dir / "demo_episode.json").write_text(json.dumps(episode, indent=2), encoding="utf-8")
    (out_dir / "demo_episode.md").write_text(episode_markdown(episode), encoding="utf-8")

    same = compare_techniques(args.profile, args.learner_seed, args.training_seed)
    write_csv(out_dir / "technique_on_same_learner.csv", same)
    print("\nSame learner, every technique:")
    for r in same:
        print(f"  {r['technique']:<20} {'passed' if r['passed'] else 'not passed':<11} steps {r['steps']:>3}  "
              f"attempts {r['attempts_used']:>2}  mastery gain {r['mastery_gain']:.1f}")

    if args.coverage:
        print(f"\nXAI coverage over {args.coverage} test learners per profile:")
        rows = coverage(("q_learning", "sarsa", "dqn"), args.coverage, args.training_seed)
        write_csv(out_dir / "xai_coverage.csv", rows)
    print(f"\nWrote {out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir}")


if __name__ == "__main__":
    main()
