# Delivery and verification

| Package | Status | Outcome | Entry point |
|---|---|---|---|
| WP0 | Done | PDF traceability and baseline | [REQUIREMENTS_TRACEABILITY.md](REQUIREMENTS_TRACEABILITY.md) |
| WP1 | Done | Educator oversight, audits and curriculum settings | [app/pages/educator_view.py](app/pages/educator_view.py) |
| WP2 | Done | Private cohort and item indicators | [src/progress/cohort.py](src/progress/cohort.py) |
| WP3 | Done | Item-level diagnostic evidence and migrated records | [src/learner/state.py](src/learner/state.py) |
| WP4 | Done | Uncertainty, difficulty and pace | [src/rl/adaptive.py](src/rl/adaptive.py) |
| WP5 | Done | Challenges, checkpoints and free revision | [src/content/enrichment.py](src/content/enrichment.py) |
| WP6 | Done | Repetition reward, validation and click-through control | [outputs/experiments/reward_pareto.csv](outputs/experiments/reward_pareto.csv) |
| WP7 | Done | Paired evaluation, multiple seeds, robustness and ablation | [outputs/final_results/results_table.md](outputs/final_results/results_table.md) |
| WP8 | Done | Recommendation reasons and alternatives | [src/rl/reasons.py](src/rl/reasons.py) |
| WP9 | Done | Onboarding, preferences and progress charts | [src/learner/context.py](src/learner/context.py) |
| WP10 | Done | Privacy notice, safe export and erasure | [src/learner/privacy.py](src/learner/privacy.py) |
| WP11 | Done | Team defaults, safe ID allocation and feedback | [DECISIONS.md](DECISIONS.md) |
| WP12 | Done | Setup, CI, end-to-end rebuild and report | [run_all.py](run_all.py) |

The complete [list of added, changed and archived project files](FILE_CHANGES.md) and [requirements matrix](REQUIREMENTS_TRACEABILITY.md) accompany the release. Original files, historical tests and the named work-package commits can be recovered from the bundled Git history. Fixed version-string assertions, UUID allocation assertions and the trajectory-replay test were updated for the announced contract changes. The original baseline suite was run on the unmodified submission.

## Exact verification output

Original baseline: `257 passed, 1 warning in 21.47s`. [Original test log](outputs/verification/baseline-tests.txt)

```text
Extension forms: 6; extension items: 12
=== Personalized Learning — content bank validation (contract v1.3.0) ===
Topics: 3
Lessons: 9
Exercises: 12
Diagnostic questions: 9
Practice questions: 18
Final questions: 12
Sample learners: 2
Exercise -> lesson/skill/questions mapping:
  EX001 -> LES001 (variables_types) ['PR001', 'PR002']
  EX002 -> LES002 (variables_types) ['PR003', 'PR004']
  EX003 -> LES002 (variables_types) ['PR005']
  EX004 -> LES003 (variables_types) ['PR006']
  EX005 -> LES004 (conditionals) ['PR007', 'PR008']
  EX006 -> LES005 (conditionals) ['PR009', 'PR010']
  EX007 -> LES005 (conditionals) ['PR011']
  EX008 -> LES006 (conditionals) ['PR012']
  EX009 -> LES007 (loops) ['PR013', 'PR014']
  EX010 -> LES008 (loops) ['PR015', 'PR016']
  EX011 -> LES008 (loops) ['PR017']
  EX012 -> LES009 (loops) ['PR018']
Valid: True
```

```text
........................................................................ [ 25%]
........................................................................ [ 51%]
........................................................................ [ 77%]
................................................................         [100%]
280 passed, 1 warning in 21.21s
Static scan: clean (67 Python files in src/ and app/).
```

[Per-package verification logs](outputs/verification/) · [Final test output](outputs/verification/final-tests.txt) · [Final content validation](outputs/verification/final-validation.txt).

## Before and after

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

Primary comparison and release replay. [before_after.csv](outputs/final_results/before_after.csv)

## Defaults awaiting team confirmation

The default staged prerequisite map, 60-attempt ceiling with exit evaluation, two distinct ordinary exercises per skill for final access, existing EX003 → LES002 link, decimal UUID4 allocation for live attempts, eligible-observation policy interface and aggregate-only final feedback are in force. Educator codes and confirmation status, responsible-use boundaries and free revision are documented in [DECISIONS.md](DECISIONS.md).

## Limitations

All learning results come from simulation. The release reduces repetition and overall cost, and its main policy completes fewer cases than Phase 1. Performance drops under the perturbed simulator. The trusted local interface does not implement multi-user authentication. Linux was exercised end to end; Windows and macOS have setup instructions and CI targets but were not executed in this delivery environment.
