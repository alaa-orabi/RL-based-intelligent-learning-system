"""Person 6: end-to-end demo - two students, same diagnostic score, different gaps.

Usage (from the project root, .venv active):
    python scripts/run_two_student_demo.py
    python scripts/run_two_student_demo.py --policy outputs/alternative_policy.json

Both students go through the application flow (diagnostic -> RL recommendations
-> lessons/exercises -> final). Their states are saved as learners DEMO-A and
DEMO-B, so they can be opened afterwards in the Streamlit app
(Learner Progress Dashboard). A report is written to outputs/demo/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.final_eval.two_student_demo import run_two_student_demo  # noqa: E402
from src.rl import load_policy_safely  # noqa: E402

SHORT = {"variables_types": "vari", "conditionals": "cond", "loops": "loop"}


def _pct(value) -> str:
    return "  -  " if value is None else f"{value * 100:4.0f}%"


def _skills(values: dict) -> str:
    return " ".join(f"{SHORT[k]}={v * 100:.0f}%" for k, v in values.items())


def render_report(result: dict, policy_name: str) -> str:
    a, b = result["students"]
    lines = [
        f"Two-student demo  (policy: {policy_name})",
        "=" * 78,
    ]
    for s in (a, b):
        lines.append(
            f"{s['learner_id']}: diagnostic {s['diagnostic']['score'] * 100:.1f}%  "
            f"[{_skills(s['diagnostic']['skill_scores'])}]  "
            f"gaps: {', '.join(s['gaps_after_diagnostic']) or 'none'}"
        )
    lines.append(
        f"Same diagnostic score: {result['same_diagnostic_score']}   "
        f"Different mastery gap sets: {result['different_mastery_gaps']}   "
        f"Paths diverge at step: {result['first_divergence_step']}"
    )
    lines.append("-" * 78)
    lines.append(
        f"{'step':>4}  {a['learner_id'] + ' recommendation':<34}{b['learner_id'] + ' recommendation':<34}"
    )
    for i in range(max(len(a["path"]), len(b["path"]))):
        cells = []
        for s in (a, b):
            if i < len(s["path"]):
                p = s["path"][i]
                cells.append(
                    f"{p['action_id']:<14}{_pct(p['score']):>6} ({p['attempts_used']:>2}/60)"
                )
            else:
                cells.append("")
        marker = " <- differs" if result["first_divergence_step"] == i + 1 else ""
        lines.append(f"{i + 1:>4}  {cells[0]:<34}{cells[1]:<34}{marker}")
    lines.append("-" * 78)
    for s in (a, b):
        final = s["final"] or {}
        lines.append(
            f"{s['learner_id']}: {s['activities']} activities, {s['attempts_used']}/60 attempts, "
            f"final {_pct(final.get('score')).strip()} ({final.get('mode', 'not taken')}), "
            f"course completed = {s['course_completed']}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--policy", type=Path, default=ROOT / "outputs" / "main_policy.json"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "demo")
    args = parser.parse_args()

    policy, error = load_policy_safely(args.policy)
    if policy is None:
        raise SystemExit(f"Could not load policy: {error}")

    result = run_two_student_demo(policy)
    for student in result["students"]:
        student["state_path"] = (
            f".runtime/learner_states/{student['learner_id']}_state.json"
        )
    report = render_report(result, args.policy.name)
    print(report)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "two_student_demo.txt").write_text(
        report + "\n", encoding="utf-8"
    )
    (args.output_dir / "two_student_demo.json").write_text(
        json.dumps({"policy": args.policy.name, **result}, indent=2), encoding="utf-8"
    )
    print(
        f"\nSaved report to {args.output_dir.relative_to(ROOT) if args.output_dir.is_relative_to(ROOT) else args.output_dir}"
    )
    print(
        "Open the app and select DEMO-A / DEMO-B in the sidebar to see their progress dashboards."
    )


if __name__ == "__main__":
    main()
