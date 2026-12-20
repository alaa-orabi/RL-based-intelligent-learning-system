"""Build the release narrative from observed outputs; never substitute unmeasured values."""

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FR = OUT / "final_results"
VER = OUT / "verification"


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def read_rows(p):
    with p.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def save(name, text):
    (ROOT / name).write_text(text, encoding="utf-8")


def link(path):
    return f"[{path.name}]({path.relative_to(ROOT).as_posix()})"


def pct(number):
    return f"{float(number):.1%}"


def num(number):
    return f"{float(number):.2f}"


def mdtable(columns, rows):
    return "\n".join(
        [
            "| " + " | ".join(columns) + " |",
            "|" + "|".join("---" for _ in columns) + "|",
        ]
        + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    )


def main():
    import sys

    sys.path.insert(0, str(ROOT))
    from src.api import get_lessons, get_exercises, get_questions
    from src.common.constants import (
        SKILL_IDS,
        MAX_LEARNING_ACTIVITY_ATTEMPTS,
        FINAL_PASS_THRESHOLD,
    )
    from src.content.settings import curriculum_settings
    from src.content.enrichment import extension_bank
    from src.simulator.config import DEFAULT_DYNAMICS
    from scripts.experiments import STRESS_DYNAMICS
    from dataclasses import asdict

    cfg = curriculum_settings()
    from src.common.constants import (
        MASTERY_PRIOR_ALPHA,
        MASTERY_PRIOR_BETA,
        MINIMUM_PRACTICE_PER_SKILL,
    )
    from src.rl.adaptive import MIN_EVIDENCE

    spec = dict(
        beta_prior=[MASTERY_PRIOR_ALPHA, MASTERY_PRIOR_BETA],
        minimum_confident_evidence=MIN_EVIDENCE,
        minimum_distinct_ordinary_exercises=MINIMUM_PRACTICE_PER_SKILL,
        skills=list(SKILL_IDS),
        lessons=len(get_lessons()),
        exercises=len(get_exercises()),
        question_counts={
            k: len(get_questions(k))
            for k in ("diagnostic", "practice", "final", "challenge", "checkpoint")
        },
        learning_budget=MAX_LEARNING_ACTIVITY_ATTEMPTS,
        final_pass=FINAL_PASS_THRESHOLD,
        extensions=len(extension_bank()["activities"]),
        curriculum=cfg,
        dynamics=asdict(DEFAULT_DYNAMICS),
        stress_dynamics=asdict(STRESS_DYNAMICS),
    )
    (FR / "release_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    validation = (VER / "final-validation.txt").read_text(encoding="utf-8").strip()
    tests = (VER / "final-tests.txt").read_text(encoding="utf-8").strip()
    baseline = (
        (VER / "baseline-tests.txt")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()[-1]
    )
    test_line = tests.splitlines()[-1]
    passed = re.search(r"(\d+) passed", test_line)[1]
    scan = (VER / "static-scan.txt").read_text().strip()
    selected = read_json(OUT / "experiments" / "selection.json")
    main_policy = read_json(OUT / "main_policy.json")
    alternative = read_json(OUT / "alternative_policy.json")
    train = main_policy["training_metadata"]
    scores = read_json(FR / "results_table.json")
    roll = {r["policy"]: r for r in scores["rows"] if r["profile"] == "all"}
    order = ("main_rl", "alternative_rl", "rule_based", "fixed_sequence")
    labels = dict(
        zip(order, ["Main RL", "Efficiency RL", "Rule based", "Fixed sequence"])
    )
    before, after = read_rows(FR / "before_after.csv")
    changes = mdtable(
        ["Primary main-policy metric", "Phase 1", "v1.3"],
        [
            [label, fmt(before[key]), fmt(after[key])]
            for key, label, fmt in [
                ("completion", "Official goal completion", pct),
                ("attempts", "Budgeted attempts per learner", num),
                ("repeats", "Repeated exercise actions per learner", num),
                ("repeat_share", "Repeated share of exercise actions", pct),
                (
                    "max_same_exercise",
                    "Maximum uses of one exercise, averaged over learners",
                    num,
                ),
                (
                    "after_mastery",
                    "Repeated exercises after mastery ≥ 0.70, per learner",
                    num,
                ),
                ("premature_rate", "Premature / official finals", pct),
                (
                    "difficulty_match",
                    "Exercise difficulty matched readiness target",
                    pct,
                ),
                (
                    "prepost_gain",
                    "Mean normalized skill score change, different forms",
                    num,
                ),
                ("hidden_gain", "Mean hidden mastery change", num),
            ]
        ],
    )
    current = mdtable(
        [
            "Policy",
            "Completion (95% Wilson CI)",
            "Final score",
            "Attempts, all",
            "Attempts to success¹",
            "Repeats / learner",
            "Exit evaluations",
        ],
        [
            [
                labels[n],
                f"{pct(roll[n]['goal_completion_rate'])} ({pct(roll[n]['ci_low'])}–{pct(roll[n]['ci_high'])})",
                pct(roll[n]["mean_final_score"]),
                num(roll[n]["mean_attempts_all"]),
                num(roll[n]["mean_attempts_to_goal"]),
                num(roll[n]["repeats_per_learner"]),
                roll[n]["exit_evaluations"],
            ]
            for n in order
        ],
    )
    pairs = [
        r for r in read_rows(FR / "paired_comparisons.csv") if r["profile"] == "all"
    ]
    matched = mdtable(
        [
            "RL policy",
            "Comparator",
            "Difference in completion (pp)",
            "Paired 95% CI (pp)",
            "McNemar exact p",
        ],
        [
            [
                labels[r["policy"]],
                labels[r["baseline"]],
                f"{100 * float(r['risk_difference']):+.2f}",
                f"{100 * float(r['ci_low']):+.2f} to {100 * float(r['ci_high']):+.2f}",
                f"{float(r['mcnemar_exact_p']):.3g}",
            ]
            for r in pairs
        ],
    )
    analysis = read_rows(FR / "sensitivity.csv")
    spread = [r for r in read_rows(FR / "training_spread.csv") if r["profile"] == "all"]
    ab = {
        r["policy"]: r
        for r in analysis
        if r["profile"] == "all" and r["analysis"] == "feature_ablation"
    }
    stress = [
        r for r in analysis if r["profile"] == "all" and r["analysis"] == "robustness"
    ]
    demo = read_json(OUT / "demo/two_student_demo.json")
    journeys = read_json(OUT / "demo/journey.json")
    reg = roll["main_rl"]
    units = scores["meta"]
    sources = " ".join(
        link(FR / n)
        for n in ("results_table.md", "results_table.csv", "paired_comparisons.csv")
    )
    report = f"""# Personalized learning paths through adaptive decision-making

## Executive findings

A local Python Fundamentals tutor adapts its recommendations to observed skill evidence. The main policy completed the official learning goal in **{pct(after["completion"])}** of simulated cases. The earlier system achieved **{pct(before["completion"])}** on the same profile/seed cases. Repeated exercise actions fell from **{num(before["repeats"])}** to **{num(after["repeats"])}** per learner. The efficiency policy had the highest completion among the current policies at **{pct(roll["alternative_rl"]["goal_completion_rate"])}**. These are simulation results. {link(FR / "before_after.csv")} {link(FR / "results_table.csv")}

## Problem, intended value and stakeholders

An overall quiz score can hide a weak prerequisite. The student sees a goal-aware next activity, its reasoning and evidence of progress. The educator can set a learning objective and prerequisite map, inspect uncertainty and change the next step with an audit trail. An institution can inspect aggregate mastery, item difficulty and repeat patterns across a sufficiently large group. The local demonstration measures progress within a bounded curriculum and makes no claim of improved achievement in real classrooms.

## Architecture and feedback cycle

```mermaid
flowchart TD
  C["Curriculum and goals · content/settings.py"] --> E["Eligible actions · learner/eligibility.py"]
  S["Learner record · learner/state.py"] --> E
  E --> R["Guidance and Q policy · rl/policy.py"]
  T["Educator · learner/oversight.py"] --> R
  R --> U["Student interaction · app/student_flow.py"]
  U --> F["Score responses · assessment/scoring.py"]
  F --> S
  S --> P["Learner and cohort views · progress/"]
```

Module paths in the diagram are relative to `src/` except for `app/student_flow.py`. The simulator uses the same admission, scoring and posterior-update functions. It keeps its hidden skill vector outside the policy observation. The guided UI and demo also use the same recommendation adapter.

## Curriculum, state and actions

The release includes {spec["lessons"]} lessons, {spec["exercises"]} ordinary exercises and {spec["extensions"]} additional scored forms. Diagnostic, practice and final banks contain {spec["question_counts"]["diagnostic"]}, {spec["question_counts"]["practice"]} and {spec["question_counts"]["final"]} questions. Challenge and checkpoint forms have separate items. The starting Beta(1,1) prior is displayed as unassessed. Each diagnostic item contributes one Bernoulli observation to its skill. An assessment's displayed percent can use point weights. The configuration's initial progression threshold is {pct(cfg["mastery_threshold"])}. {link(FR / "release_spec.json")} {link(VER / "final-validation.txt")}

The state key combines mastery bands, unfinished lessons, distinct exercise completions, remaining budget, final eligibility, evidence bands and capped exposure to the most-used exercise. Live recent scores set a target difficulty. A recent error lowers the target, and successive successes raise it. The full policy screens finals for sufficient evidence, prefers eligible checkpoints/challenges and distributes remedial practice across less-exposed forms. Q values rank the remaining options; content and preference tie-breaks resolve equal values. Pace is shown as attempts per distinct activity. The no-uncertainty/difficulty/repetition ablation removes the new state features, decision guards and repetition cost together.

Each practice item, lesson, challenge form or checkpoint form uses one budget unit. At {spec["learning_budget"]} counted attempts, the learner can take the unlocked official final or a single exit evaluation. Official pass requires {pct(spec["final_pass"])}. Opening a revision lesson costs nothing and supplies no score. {link(FR / "release_spec.json")} {link(OUT / "main_policy.json")}

## RL formulation and training

The algorithm is tabular Q-learning with learning rate {train["learning_rate"]}, discount {train["discount_factor"]}, and epsilon-greedy exploration from {train["epsilon_start"]} toward {train["epsilon_end"]} with decay {train["epsilon_decay"]} per completed episode. Each fit uses {train["episodes"]} rotating beginner/intermediate/advanced episodes. Training seeds were {", ".join(str(s) for s in selected["training_seeds"])}. The representative seed {selected["representative_seed"]} was fixed before validation. Among main reward settings, selection maximized pooled validation completion across seeds, then minimized repetition and attempts. The efficiency setting was designated separately. {link(OUT / "main_policy.json")} {link(OUT / "experiments/selection.json")} {link(OUT / "experiments/validation.csv")}

The reward combines the summed change in observed Beta means, a score term on first exposure, a first-completion term, budget cost, a prior-exposure penalty capped at four, and a terminal pass/fail term. An exit final receives the failure reward even when its score is high. The score and first-completion bonuses are zero in the delivered models. The effects of repeated actions are measured again in the click-through control. {link(OUT / "main_policy.json")} {link(OUT / "experiments/reward_pareto.csv")}

{mdtable(["Weight", "Main", "Efficiency"], [[k, v, alternative["reward_config"][k]] for k, v in main_policy["reward_config"].items()])}

Reward values and fitted Q tables are recorded with each policy. {link(OUT / "main_policy.json")} {link(OUT / "alternative_policy.json")}

## Evaluation

Every primary policy saw the same {units["learners_per_policy"]} profile/seed combinations, {units["learners_per_profile"]} per profile, with seeds {units["seed_min"]:,}–{units["seed_max"]:,}. Validation and secondary analyses use separate ranges. The fixed baseline follows the original ordered syllabus and rotates legally available practice when blocked. The rule baseline follows gaps and uses evidence count and difficulty when choosing practice. The action catalogue is available to all policies; challenge/checkpoint adoption differs by policy. {link(FR / "results_table.json")} {link(OUT / "experiments/selection.json")} {link(FR / "sensitivity.csv")}

{current}

¹ Attempts to success uses only learners who passed the official final. The all-learner cost and exit count include everyone. The full table gives pre/post normalized scores and gains per skill, end-of-episode Beta estimates, offline hidden gains, exercise scores by activity index and conditional sample counts. The final score column includes exit evaluations. The two test forms differ in content and weighting. The plotted population changes with activity index as learners finish. {sources} {link(FR / "learning_curves.csv")}

![Policy comparison](outputs/final_results/policy_comparison.png)

### Matched effects

{matched}

Effect size is the paired absolute risk difference. The percentile bootstrap resamples seeds, retaining the matching of all profiles for each seed in the pooled interval. McNemar's two-sided exact test uses discordant learner cases. Read the per-profile tests alongside pooled p-values because the same seed is reused across profiles. These are descriptive simulation comparisons without a multiple-testing adjustment. {link(FR / "paired_comparisons.csv")}

### Phase comparison

{changes}

Phase 1 figures for missing detail were replayed with the original policy and code. Both releases use the same learner seeds; the posterior, available actions and policy differ. The comparison therefore measures the combined system change. In the current main policy, {pct(reg["premature_final_rate"])} of official finals had at least one skill below the readiness cut-off or with less than four observations. {pct(reg["premature_at_budget_rate"])} of official finals met that definition at budget exhaustion, and {pct(reg["sparse_final_rate"])} had sparse evidence. This distinguishes an available final at the limit from an elective readiness decision. {link(FR / "before_after.csv")} {link(OUT / "evaluation_v1/replay_main.csv")} {link(FR / "results_table.csv")}

### Seed variation, robustness and ablations

{mdtable(["Policy across training seeds", "Mean completion", "Sample SD (pp)", "Range"], [[r["policy"], pct(r["mean"]), f"{100 * float(r['sd']):.2f}", pct(r["minimum"]) + "–" + pct(r["maximum"])] for r in spread])}

Each seed was evaluated on the same secondary learners. The stress environment scales the guess floor by {STRESS_DYNAMICS.guess_scale}, increases slip to {pct(STRESS_DYNAMICS.slip)}, and uses lesson/practice gains of {STRESS_DYNAMICS.lesson_gain}/{STRESS_DYNAMICS.practice_gain}. It adds an uneven profile withheld from training. Combined stress completion was {", ".join(r["policy"] + " " + pct(r["completion"]) for r in stress)}. Per-profile, including uneven-only, results are available. {link(FR / "training_spread.csv")} {link(FR / "sensitivity.csv")} {link(FR / "release_spec.json")}

{mdtable(["Secondary comparison", "Completion", "Attempts", "Repeats / learner", "Difficulty match"], [[n, pct(ab[n]["completion"]), num(ab[n]["attempts"]), num(ab[n]["repeats"]), pct(ab[n]["difficulty_match"])] for n in ("main", "main_without_difficulty", "ablated", "click_through")])}

The difficulty-only comparison switches off difficulty-based choice at inference with the same fitted table. The combined ablation is retrained without the new features. The click-through control takes available lessons then repeats the first accessible exercise. These comparisons use a secondary held-out cohort and have a different denominator from the primary comparison. A larger target-match fraction alone does not establish better learning. {link(FR / "sensitivity.csv")}

![Exercise success by activity index](outputs/final_results/learning_curves.png)

![Validation reward trade-offs](outputs/final_results/reward_pareto.png)

## Example journeys

{mdtable(["Learner", "Diagnostic", "Mastery-based gaps immediately after diagnostic", "First activity"], [[s["learner_id"], pct(s["diagnostic"]["score"]), ", ".join(s["gaps_after_diagnostic"]), s["path"][0]["action_id"]] for s in demo["students"]])}

The equal-total pathways first diverge at step {demo["first_divergence_step"]}. In a separate scripted demonstration, the beginner was offered conditional revision at step {journeys[0]["first_conditional_review"]} and a conditional challenge at step {journeys[0]["first_conditional_challenge"]}. The advanced learner reached that challenge at step {journeys[1]["first_conditional_challenge"]}. These cases were selected to illustrate the decision cycle. {link(OUT / "demo/two_student_demo.json")} {link(OUT / "demo/journey.json")}

## Responsible use, limitations and future work

This is a local, single-operator prototype. Educator roles are interface perspectives. Deployment with actual learners would require authenticated roles, access separation, consent, retention and a protected store. Institution indicators suppress small cohorts and small contributor groups; repeated queries against changing groups can still reveal differences. Response-pattern flags prompt review and never reduce a learner's scored evidence.

The simulator assumes that lessons and practice improve hidden mastery, and its parameters have not been calibrated on real learners. Repeated items can produce optimistic posterior confidence. The small fixed bank also limits the meaning of item discrimination. Partial or legacy snapshots cannot supply historical mastery that was never recorded. Rates on this curriculum cannot establish student learning, identify a disability or support high-stakes decisions.

A future pilot could compare alternate forms on consenting learners, track delayed retention, calibrate item parameters and evaluate why learners reach the attempt limit before readiness. Curriculum and privacy defaults still awaiting confirmation are in [the decisions register](DECISIONS.md).
"""
    save("FINAL_REPORT.md", report)
    statuses = [
        ("WP0", "PDF traceability and baseline", "REQUIREMENTS_TRACEABILITY.md"),
        (
            "WP1",
            "Educator oversight, audits and curriculum settings",
            "app/pages/educator_view.py",
        ),
        ("WP2", "Private cohort and item indicators", "src/progress/cohort.py"),
        (
            "WP3",
            "Item-level diagnostic evidence and migrated records",
            "src/learner/state.py",
        ),
        ("WP4", "Uncertainty, difficulty and pace", "src/rl/adaptive.py"),
        (
            "WP5",
            "Challenges, checkpoints and free revision",
            "src/content/enrichment.py",
        ),
        (
            "WP6",
            "Repetition reward, validation and click-through control",
            "outputs/experiments/reward_pareto.csv",
        ),
        (
            "WP7",
            "Paired evaluation, multiple seeds, robustness and ablation",
            "outputs/final_results/results_table.md",
        ),
        ("WP8", "Recommendation reasons and alternatives", "src/rl/reasons.py"),
        (
            "WP9",
            "Onboarding, preferences and progress charts",
            "src/learner/context.py",
        ),
        ("WP10", "Privacy notice, safe export and erasure", "src/learner/privacy.py"),
        ("WP11", "Team defaults, safe ID allocation and feedback", "DECISIONS.md"),
        ("WP12", "Setup, CI, end-to-end rebuild and report", "run_all.py"),
    ]
    delivery = f"""# Delivery and verification

{mdtable(["Package", "Status", "Outcome", "Entry point"], [[k, "Done", label, f"[{p}]({p})"] for k, label, p in statuses])}

The complete [list of added, changed and archived project files](FILE_CHANGES.md) and [requirements matrix](REQUIREMENTS_TRACEABILITY.md) accompany the release. Original files, historical tests and the named work-package commits can be recovered from the bundled Git history. Fixed version-string assertions, UUID allocation assertions and the trajectory-replay test were updated for the announced contract changes. The original baseline suite was run on the unmodified submission.

## Exact verification output

Original baseline: `{baseline}`. [Original test log](outputs/verification/baseline-tests.txt)

```text
{validation}
```

```text
{tests}
{scan}
```

[Per-package verification logs](outputs/verification/) · [Final test output](outputs/verification/final-tests.txt) · [Final content validation](outputs/verification/final-validation.txt).

## Before and after

{changes}

Primary comparison and release replay. {link(FR / "before_after.csv")}

## Defaults awaiting team confirmation

The default staged prerequisite map, 60-attempt ceiling with exit evaluation, two distinct ordinary exercises per skill for final access, existing EX003 → LES002 link, decimal UUID4 allocation for live attempts, eligible-observation policy interface and aggregate-only final feedback are in force. Educator codes and confirmation status, responsible-use boundaries and free revision are documented in [DECISIONS.md](DECISIONS.md).

## Limitations

All learning results come from simulation. The release reduces repetition and overall cost, and its main policy completes fewer cases than Phase 1. Performance drops under the perturbed simulator. The trusted local interface does not implement multi-user authentication. Linux was exercised end to end; Windows and macOS have setup instructions and CI targets but were not executed in this delivery environment.
"""
    save("DELIVERY.md", delivery)
    readme = f"""# Personalized Learning Path Recommendation

A Python and Streamlit teaching prototype for Python Fundamentals. The guided student path, educator oversight, institution indicators, responsible-use controls and fitted policies run locally. The release was validated with **{passed} passing tests**. The unmodified Phase 1 baseline passed **{baseline.split()[0]} tests**. [Verification](DELIVERY.md)

## Start the app

Open a terminal in `full_project`. Use Python 3.12 and the matching interpreter throughout.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt
.\\.venv\\Scripts\\python.exe -m streamlit run app/main.py
```

**Linux and macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app/main.py
```

Open the local address printed by Streamlit. Trained policies, comparison tables and charts ship in `outputs/`. Use the sidebar to move between perspectives. New live records use random learner codes. The guided app offers a diagnostic or an unassessed baseline. To load the two fictional demonstration learners into the dashboard, run `python scripts/run_two_student_demo.py` with the virtual environment's interpreter.

## Reproduce the work

After activating the environment, use the commands below. You can also substitute the full Python path used above.

```bash
python run_all.py --checks-only
python run_all.py --workers 4
```

The complete command validates content, runs tests and the static scan, trains both policies and ablations, selects reward settings on validation cases, evaluates all policies, generates tables/charts, refreshes simulator samples, replays the demos and builds the final report. The checks-only option leaves fitted policies and experiment outputs in place. All dependencies used directly by the release are pinned. A CI workflow runs validation and pytest on Linux, macOS and Windows.

For an independent Phase 1 replay, clone the included history to a separate folder, check out the `phase1` tag there, then run `python scripts/replay_phase1.py PATH_TO_PHASE1_CHECKOUT` from the current project. The archived original episode tables and the measured baseline replay are in `outputs/evaluation_v1/`.

## Deliverables

| File | Purpose |
|---|---|
| [FINAL_REPORT.md](FINAL_REPORT.md) | Architecture, RL formulation, primary and stress results, limitations |
| [DEMO_SCRIPT.md](DEMO_SCRIPT.md) | Five-minute presentation |
| [DECISIONS.md](DECISIONS.md) | Defaults and people who should confirm them |
| [integration_contract.md](integration_contract.md) | Schema, public interfaces, evidence, budget and privacy |
| [REQUIREMENTS_TRACEABILITY.md](REQUIREMENTS_TRACEABILITY.md) | PDF requirement → code → test |
| [DELIVERY.md](DELIVERY.md) | Work packages, exact checks and release comparison |
| [FILE_CHANGES.md](FILE_CHANGES.md) | Source and output inventory relative to Phase 1 |
| [outputs/final_results/](outputs/final_results/) | CSV, JSON, Markdown tables and PNG charts |

Runtime records default to `.runtime/learner_states/`. Set `PLS_DEMO_STATE_DIR` to choose another directory. The compiled curriculum is supplied in `data/` and the validated educator settings are in `data/curriculum/settings.json`. The app is intended for a trusted local operator with simulated or pseudonymous demo records.
"""
    save("README.md", readme)


if __name__ == "__main__":
    main()
