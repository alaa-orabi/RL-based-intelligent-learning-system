# Personalized learning paths through adaptive decision-making

## Executive findings

A local Python Fundamentals tutor adapts its recommendations to observed skill evidence. The main policy completed the official learning goal in **77.0%** of simulated cases. The earlier system achieved **84.7%** on the same profile/seed cases. Repeated exercise actions fell from **17.51** to **8.30** per learner. The efficiency policy had the highest completion among the current policies at **80.6%**. These are simulation results. [before_after.csv](outputs/final_results/before_after.csv) [results_table.csv](outputs/final_results/results_table.csv)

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

The release includes 9 lessons, 12 ordinary exercises and 6 additional scored forms. Diagnostic, practice and final banks contain 9, 18 and 12 questions. Challenge and checkpoint forms have separate items. The starting Beta(1,1) prior is displayed as unassessed. Each diagnostic item contributes one Bernoulli observation to its skill. An assessment's displayed percent can use point weights. The configuration's initial progression threshold is 70.0%. [release_spec.json](outputs/final_results/release_spec.json) [final-validation.txt](outputs/verification/final-validation.txt)

The state key combines mastery bands, unfinished lessons, distinct exercise completions, remaining budget, final eligibility, evidence bands and capped exposure to the most-used exercise. Live recent scores set a target difficulty. A recent error lowers the target, and successive successes raise it. The full policy screens finals for sufficient evidence, prefers eligible checkpoints/challenges and distributes remedial practice across less-exposed forms. Q values rank the remaining options; content and preference tie-breaks resolve equal values. Pace is shown as attempts per distinct activity. The no-uncertainty/difficulty/repetition ablation removes the new state features, decision guards and repetition cost together.

Each practice item, lesson, challenge form or checkpoint form uses one budget unit. At 60 counted attempts, the learner can take the unlocked official final or a single exit evaluation. Official pass requires 70.0%. Opening a revision lesson costs nothing and supplies no score. [release_spec.json](outputs/final_results/release_spec.json) [main_policy.json](outputs/main_policy.json)

## RL formulation and training

The algorithm is tabular Q-learning with learning rate 0.15, discount 0.98, and epsilon-greedy exploration from 1.0 toward 0.05 with decay 0.992 per completed episode. Each fit uses 600 rotating beginner/intermediate/advanced episodes. Training seeds were 1200, 21200, 41200. The representative seed 1200 was fixed before validation. Among main reward settings, selection maximized pooled validation completion across seeds, then minimized repetition and attempts. The efficiency setting was designated separately. [main_policy.json](outputs/main_policy.json) [selection.json](outputs/experiments/selection.json) [validation.csv](outputs/experiments/validation.csv)

The reward combines the summed change in observed Beta means, a score term on first exposure, a first-completion term, budget cost, a prior-exposure penalty capped at four, and a terminal pass/fail term. An exit final receives the failure reward even when its score is high. The score and first-completion bonuses are zero in the delivered models. The effects of repeated actions are measured again in the click-through control. [main_policy.json](outputs/main_policy.json) [reward_pareto.csv](outputs/experiments/reward_pareto.csv)

| Weight | Main | Efficiency |
|---|---|---|
| budget_cost | 0.15 | 0.4 |
| final_fail | -6.0 | -6.0 |
| final_pass | 12.0 | 12.0 |
| mastery_gain | 10.0 | 10.0 |
| newly_completed | 0.0 | 0.0 |
| repetition | 0.25 | 0.45 |
| score | 0.0 | 0.0 |

Reward values and fitted Q tables are recorded with each policy. [main_policy.json](outputs/main_policy.json) [alternative_policy.json](outputs/alternative_policy.json)

## Evaluation

Every primary policy saw the same 900 profile/seed combinations, 300 per profile, with seeds 1,000,000–1,000,299. Validation and secondary analyses use separate ranges. The fixed baseline follows the original ordered syllabus and rotates legally available practice when blocked. The rule baseline follows gaps and uses evidence count and difficulty when choosing practice. The action catalogue is available to all policies; challenge/checkpoint adoption differs by policy. [results_table.json](outputs/final_results/results_table.json) [selection.json](outputs/experiments/selection.json) [sensitivity.csv](outputs/final_results/sensitivity.csv)

| Policy | Completion (95% Wilson CI) | Final score | Attempts, all | Attempts to success¹ | Repeats / learner | Exit evaluations |
|---|---|---|---|---|---|---|
| Main RL | 77.0% (74.1%–79.6%) | 82.1% | 42.13 | 39.95 | 8.30 | 48 |
| Efficiency RL | 80.6% (77.8%–83.0%) | 83.0% | 42.41 | 40.44 | 8.53 | 43 |
| Rule based | 69.1% (66.0%–72.0%) | 83.2% | 40.16 | 35.33 | 10.05 | 179 |
| Fixed sequence | 67.4% (64.3%–70.4%) | 78.2% | 35.71 | 31.37 | 6.52 | 113 |

¹ Attempts to success uses only learners who passed the official final. The all-learner cost and exit count include everyone. The full table gives pre/post normalized scores and gains per skill, end-of-episode Beta estimates, offline hidden gains, exercise scores by activity index and conditional sample counts. The final score column includes exit evaluations. The two test forms differ in content and weighting. The plotted population changes with activity index as learners finish. [results_table.md](outputs/final_results/results_table.md) [results_table.csv](outputs/final_results/results_table.csv) [paired_comparisons.csv](outputs/final_results/paired_comparisons.csv) [learning_curves.csv](outputs/final_results/learning_curves.csv)

![Policy comparison](outputs/final_results/policy_comparison.png)

### Matched effects

| RL policy | Comparator | Difference in completion (pp) | Paired 95% CI (pp) | McNemar exact p |
|---|---|---|---|---|
| Main RL | Rule based | +7.89 | +4.33 to +11.44 | 2.36e-05 |
| Main RL | Fixed sequence | +9.56 | +5.56 to +13.56 | 1.19e-06 |
| Efficiency RL | Rule based | +11.44 | +8.11 to +14.78 | 1.16e-09 |
| Efficiency RL | Fixed sequence | +13.11 | +9.56 to +16.78 | 5.48e-12 |

Effect size is the paired absolute risk difference. The percentile bootstrap resamples seeds, retaining the matching of all profiles for each seed in the pooled interval. McNemar's two-sided exact test uses discordant learner cases. Read the per-profile tests alongside pooled p-values because the same seed is reused across profiles. These are descriptive simulation comparisons without a multiple-testing adjustment. [paired_comparisons.csv](outputs/final_results/paired_comparisons.csv)

### Phase comparison

| Primary main-policy metric | Phase 1 | v1.3 |
|---|---|---|
| Official goal completion | 84.7% | 77.0% |
| Budgeted attempts per learner | 46.64 | 42.13 |
| Repeated exercise actions per learner | 17.51 | 8.30 |
| Repeated share of exercise actions | 67.4% | 44.8% |
| Maximum uses of one exercise, averaged over learners | 10.03 | 2.96 |
| Repeated exercises after mastery ≥ 0.70, per learner | 10.95 | 0.00 |
| Premature / official finals | 8.8% | 22.3% |
| Exercise difficulty matched readiness target | 28.8% | 35.7% |
| Mean normalized skill score change, different forms | 0.20 | 0.18 |
| Mean hidden mastery change | 0.34 | 0.33 |

Phase 1 figures for missing detail were replayed with the original policy and code. Both releases use the same learner seeds; the posterior, available actions and policy differ. The comparison therefore measures the combined system change. In the current main policy, 22.3% of official finals had at least one skill below the readiness cut-off or with less than four observations. 22.3% of official finals met that definition at budget exhaustion, and 0.0% had sparse evidence. This distinguishes an available final at the limit from an elective readiness decision. [before_after.csv](outputs/final_results/before_after.csv) [replay_main.csv](outputs/evaluation_v1/replay_main.csv) [results_table.csv](outputs/final_results/results_table.csv)

### Seed variation, robustness and ablations

| Policy across training seeds | Mean completion | Sample SD (pp) | Range |
|---|---|---|---|
| main | 78.9% | 3.67 | 75.3%–82.7% |
| alternative | 77.6% | 3.67 | 73.3%–80.0% |

Each seed was evaluated on the same secondary learners. The stress environment scales the guess floor by 0.8, increases slip to 10.0%, and uses lesson/practice gains of 0.19/0.035. It adds an uneven profile withheld from training. Combined stress completion was main 37.5%, alternative 41.0%, fixed_sequence 33.0%, rule_based 37.5%. Per-profile, including uneven-only, results are available. [training_spread.csv](outputs/final_results/training_spread.csv) [sensitivity.csv](outputs/final_results/sensitivity.csv) [release_spec.json](outputs/final_results/release_spec.json)

| Secondary comparison | Completion | Attempts | Repeats / learner | Difficulty match |
|---|---|---|---|---|
| main | 78.7% | 42.24 | 8.49 | 34.9% |
| main_without_difficulty | 80.0% | 42.93 | 8.56 | 32.1% |
| ablated | 78.7% | 49.63 | 19.32 | 17.9% |
| click_through | 0.0% | 60.00 | 25.61 | 5.4% |

The difficulty-only comparison switches off difficulty-based choice at inference with the same fitted table. The combined ablation is retrained without the new features. The click-through control takes available lessons then repeats the first accessible exercise. These comparisons use a secondary held-out cohort and have a different denominator from the primary comparison. A larger target-match fraction alone does not establish better learning. [sensitivity.csv](outputs/final_results/sensitivity.csv)

![Exercise success by activity index](outputs/final_results/learning_curves.png)

![Validation reward trade-offs](outputs/final_results/reward_pareto.png)

## Example journeys

| Learner | Diagnostic | Mastery-based gaps immediately after diagnostic | First activity |
|---|---|---|---|
| DEMO-A | 72.7% | conditionals, loops | ACT-L-LES004 |
| DEMO-B | 72.7% | variables_types | ACT-L-LES001 |

The equal-total pathways first diverge at step 1. In a separate scripted demonstration, the beginner was offered conditional revision at step 18 and a conditional challenge at step 23. The advanced learner reached that challenge at step 3. These cases were selected to illustrate the decision cycle. [two_student_demo.json](outputs/demo/two_student_demo.json) [journey.json](outputs/demo/journey.json)

## Responsible use, limitations and future work

This is a local, single-operator prototype. Educator roles are interface perspectives. Deployment with actual learners would require authenticated roles, access separation, consent, retention and a protected store. Institution indicators suppress small cohorts and small contributor groups; repeated queries against changing groups can still reveal differences. Response-pattern flags prompt review and never reduce a learner's scored evidence.

The simulator assumes that lessons and practice improve hidden mastery, and its parameters have not been calibrated on real learners. Repeated items can produce optimistic posterior confidence. The small fixed bank also limits the meaning of item discrimination. Partial or legacy snapshots cannot supply historical mastery that was never recorded. Rates on this curriculum cannot establish student learning, identify a disability or support high-stakes decisions.

A future pilot could compare alternate forms on consenting learners, track delayed retention, calibrate item parameters and evaluate why learners reach the attempt limit before readiness. Curriculum and privacy defaults still awaiting confirmation are in [the decisions register](DECISIONS.md).
