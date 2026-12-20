# Assessor timing experiment (final stage, six reward settings)

Training source: person1_fixed_tutor_harness. The fixed Tutor is the supplied v1.3 main policy.
All rates below come from simulated learners. Each policy saw the same 300 seeds in each of three profiles.
This folder extends the reference study in outputs/phase2/assessor/, which is unchanged. The three original settings and protocol are identical; three settings were added.

## Reward settings

| Setting | Origin | Pass | Fail | Attempt cost | Early final | Delay | Evidence |
|---|---|---:|---:|---:|---:|---:|---:|
| balanced | reference study | +8 | -6 | 0.1 | 2 | 0.45 | 0.15 |
| early_strict | reference study | +8 | -6 | 0.1 | 6 | 0.45 | 0.15 |
| delay_strict | reference study | +8 | -6 | 0.1 | 2 | 1.5 | 0.15 |
| costly_attempts | added in final stage | +8 | -6 | 0.5 | 2 | 0.45 | 0.15 |
| harsh_failure | added in final stage | +8 | -14 | 0.1 | 2 | 0.45 | 0.15 |
| small_pass | added in final stage | +3 | -6 | 0.1 | 2 | 0.45 | 0.15 |

## Pilot gate: do the settings change greedy decisions?

One fit (seed 1200) per setting, scored on 10 pilot seeds per profile starting at 3000000, disjoint from training, validation and test. A decision is compared with balanced on every voluntary state visited by any pilot policy.

| Setting | Role | Changed vs balanced | Share |
|---|---|---:|---:|
| balanced | reference | 0 / 224 | 0.0% |
| early_strict | existing | 0 / 224 | 0.0% |
| delay_strict | existing | 0 / 224 | 0.0% |
| costly_attempts | new | 137 / 224 | 61.2% |
| harsh_failure | new | 54 / 224 | 24.1% |
| small_pass | new | 37 / 224 | 16.5% |
| delay_extreme | rejected | 0 / 224 | 0.0% |

## Matched held-out comparison

| Policy | Episodes | Official finals | Official pass / all | Attempts | Chosen early / official | Forced early at budget / official | Common return | Native return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rule | 900 | 852 | 78.00% | 42.38 | 0.00% | 23.24% | 3.595 | 3.595 |
| always_final | 900 | 852 | 66.67% | 34.63 | 63.73% | 1.29% | 2.449 | 2.449 |
| early_strict_1200 | 900 | 852 | 75.33% | 40.32 | 22.89% | 16.43% | 3.256 | 2.389 |
| early_strict_guarded_1200 | 900 | 852 | 78.00% | 42.38 | 0.00% | 23.24% | 3.595 | 3.595 |

## Reward sensitivity

Each entry is the mean ± sample standard deviation across three independent fits evaluated on identical cases.

| Training reward | Official pass | Attempts | Chosen early | Forced early at budget | Common return | Native return |
|---|---:|---:|---:|---:|---:|---:|
| balanced | 72.63% ± 3.19 pp | 38.160 ± 2.125 | 39.24% ± 15.24 pp | 10.80% ± 6.30 pp | 3.061 ± 0.188 | 3.061 ± 0.188 |
| early_strict | 77.44% ± 1.85 pp | 41.997 ± 1.469 | 9.12% ± 12.09 pp | 21.64% ± 4.52 pp | 3.330 ± 0.071 | 2.985 ± 0.527 |
| delay_strict | 72.63% ± 3.19 pp | 38.160 ± 2.125 | 39.24% ± 15.24 pp | 10.80% ± 6.30 pp | 3.061 ± 0.188 | 3.060 ± 0.188 |
| costly_attempts | 70.30% ± 2.35 pp | 36.493 ± 0.938 | 53.01% ± 10.98 pp | 4.93% ± 4.19 pp | 2.895 ± 0.256 | 2.152 ± 0.302 |
| harsh_failure | 77.22% ± 2.31 pp | 41.486 ± 2.902 | 29.93% ± 17.62 pp | 13.77% ± 2.20 pp | 3.192 ± 0.562 | 2.146 ± 0.692 |
| small_pass | 76.74% ± 1.87 pp | 43.012 ± 1.350 | 16.55% ± 12.34 pp | 19.68% ± 6.60 pp | 2.821 ± 0.049 | -0.344 ± 0.164 |
| *rule (reference, one deterministic policy)* | 78.00% | 42.377 | 0.00% | 23.24% | 3.595 | 3.595 |
| *always_final (reference, one deterministic policy)* | 66.67% | 34.634 | 63.73% | 1.29% | 2.449 | 2.449 |

## Selection before held-out scoring

The declared rule selected **early_strict** on disjoint validation cases. Seed **1200** was fixed as the representative fit in advance.

| Reward | Validation pass, mean across fits |
|---|---:|
| balanced | 72.22% |
| early_strict | 80.37% |
| delay_strict | 72.22% |
| costly_attempts | 69.26% |
| harsh_failure | 77.78% |
| small_pass | 77.41% |

The selection rule is the reference rule, unchanged. No new setting won validation, so early_strict stays selected.

## Reading the selected policy against the confidence rule

- Representative fit early_strict_1200: pass 75.33% against 78.00% for the rule (-2.67 pp), attempts 40.32 against 42.38 (-2.05).
- Mean of three fits: pass 77.44% (-0.56 pp against the rule), attempts 42.00 (-0.38); fit-to-fit SD is 1.85 pp for pass and 1.47 for attempts.
- Each fit against the rule (pass pp / attempts): 1200: -2.67 / -2.05; 21200: +0.78 / +0.69; 41200: +0.22 / +0.22.
- Mean pass is below the rule's and mean attempts are below the rule's; fits with fewer attempts than the rule: 1 of 3; fits with higher pass than the rule: 2 of 3.

Settings whose 900 test-episode outcomes are identical within one training seed (they make the same decisions on these cases):

- Seed 1200: 4 distinct behaviours from 6 settings. {balanced, early_strict, delay_strict}; {costly_attempts}; {harsh_failure}; {small_pass}
- Seed 21200: 4 distinct behaviours from 6 settings. {balanced, delay_strict, costly_attempts}; {early_strict}; {harsh_failure}; {small_pass}
- Seed 41200: 5 distinct behaviours from 6 settings. {balanced, delay_strict}; {early_strict}; {costly_attempts}; {harsh_failure}; {small_pass}

## Guarded variant (post-hoc, not eligible for selection)

The wrapper vetoes a voluntary TAKE_FINAL when some skill is not ready. It wraps the selected table, which is not modified.

| Split | Fit | Official pass | Attempts | Chosen early | Forced early at budget |
|---|---|---:|---:|---:|---:|
| validation | early_strict_guarded_1200 | 77.78% | 42.51 | 0.00% | 25.88% |
| validation | early_strict_guarded_21200 | 83.33% | 43.46 | 0.00% | 27.06% |
| validation | early_strict_guarded_41200 | 80.00% | 42.92 | 0.00% | 27.06% |
| validation | **mean ± SD of 3 fits** | 80.37% ± 2.80 pp | 42.96 ± 0.47 | 0.00% | 26.67% |
| test | early_strict_guarded_1200 | 78.00% | 42.38 | 0.00% | 23.24% |
| test | early_strict_guarded_21200 | 78.78% | 43.09 | 0.00% | 23.94% |
| test | early_strict_guarded_41200 | 78.22% | 42.81 | 0.00% | 25.12% |
| test | **mean ± SD of 3 fits** | 78.33% ± 0.40 pp | 42.76 ± 0.36 | 0.00% | 24.10% |

Share of test episodes where the guarded variant's outcome equals the confidence rule's, by fit: 1200: 100.0%, 21200: 88.8%, 41200: 84.1%.

## Boundary audit

Table columns scan the learned Q-tables: a final taken while some skill is below target, and whether a state with higher mastery or evidence in one skill continues. 'Supported' means that neighbour has its own table row. 'Unseen neighbour' means it has none and the readiness rule would continue there. Failed-item columns replay each fit greedily on the 90 validation episodes and run the explainer on every distinct voluntary CONTINUE state.

| Fit | Rows | Final below target | …of which sparse | Non-monotone (supported) | Non-monotone (unseen neighbour only) | CONTINUE states | Failed-item flips | …sparse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| balanced_1200 | 17 | 3 | 2 | 1 | 0 | 352 | 143 | 135 |
| balanced_21200 | 14 | 4 | 0 | 2 | 0 | 59 | 26 | 0 |
| balanced_41200 | 15 | 6 | 2 | 1 | 1 | 244 | 12 | 0 |
| costly_attempts_1200 | 14 | 4 | 1 | 0 | 0 | 65 | 4 | 0 |
| costly_attempts_21200 | 14 | 4 | 0 | 2 | 0 | 59 | 26 | 0 |
| costly_attempts_41200 | 15 | 7 | 2 | 1 | 1 | 215 | 20 | 0 |
| delay_strict_1200 | 17 | 3 | 2 | 1 | 0 | 352 | 143 | 135 |
| delay_strict_21200 | 14 | 4 | 0 | 2 | 0 | 59 | 26 | 0 |
| delay_strict_41200 | 15 | 6 | 2 | 1 | 1 | 244 | 12 | 0 |
| early_strict_1200 | 16 | 3 | 2 | 1 | 0 | 352 | 143 | 135 |
| early_strict_21200 | 17 | 1 | 0 | 0 | 0 | 577 | 1 | 0 |
| early_strict_41200 | 20 | 4 | 4 | 1 | 0 | 539 | 3 | 3 |
| harsh_failure_1200 | 18 | 5 | 2 | 3 | 0 | 243 | 71 | 69 |
| harsh_failure_21200 | 18 | 3 | 1 | 2 | 0 | 620 | 63 | 44 |
| harsh_failure_41200 | 20 | 6 | 5 | 2 | 0 | 490 | 24 | 9 |
| small_pass_1200 | 18 | 4 | 3 | 2 | 0 | 494 | 143 | 136 |
| small_pass_21200 | 19 | 3 | 1 | 2 | 0 | 664 | 47 | 44 |
| small_pass_41200 | 17 | 4 | 2 | 3 | 0 | 477 | 14 | 3 |
| early_strict_guarded_1200 | n/a | n/a | n/a | n/a | n/a | 515 | 0 | 0 |
| early_strict_guarded_21200 | n/a | n/a | n/a | n/a | n/a | 577 | 0 | 0 |
| early_strict_guarded_41200 | n/a | n/a | n/a | n/a | n/a | 545 | 0 | 0 |

Concrete examples from the selected setting's fits (9 of the rows in boundary_examples.csv, which lists every fit):

- **table_nonmonotone** (early_strict_1200): TAKE_FINAL at [variables_types at target, 4+ items; conditionals just below target, 4+ items; loops far below target, 4+ items; budget left 16+; streak 0] with Q {"CONTINUE": -0.0238} Neighbour: CONTINUE at [variables_types at target, 4+ items; conditionals at target, 4+ items; loops far below target, 4+ items; budget left 16+; streak 0] with Q {"CONTINUE": 1.0205245797069835, "TAKE_FINAL": -2.0524984363253758}
- **table_sparse_final** (early_strict_1200): TAKE_FINAL at [variables_types at target, 4+ items; conditionals just below target, 4+ items; loops at target, 4+ items; budget left 16+; streak 0] with Q {"TAKE_FINAL": 0.4}
- **failed_item_flip** (early_strict_1200): intermediate, seed 2000002, step 32: chose to continue learning; after one more correct and one more wrong answers in conditionals (hypothetical, 1 failed) it would take the final although it is still below readiness. Neighbour: This switch after a failed item comes from sparse training data around this state; an educator may want to review it.
- **failed_item_flip** (early_strict_1200): intermediate, seed 2000002, step 33: chose to continue learning; after one more wrong answer in conditionals (hypothetical, 1 failed) it would take the final although it is still below readiness. Neighbour: This switch after a failed item comes from sparse training data around this state; an educator may want to review it.
- **failed_item_flip** (early_strict_21200): intermediate, seed 2000026, step 28: chose to continue learning; after one more wrong answer in conditionals, and one more correct answer in loops (hypothetical, 1 failed) it would take the final although it is still below readiness. Neighbour: This switch after a failed item comes from the learned values around this state, which are not monotone in mastery; an educator may want to review it.
- **table_nonmonotone** (early_strict_41200): TAKE_FINAL at [variables_types at target, 4+ items; conditionals at target, 4+ items; loops far below target, 4+ items; budget left 16+; streak 1] with Q {"CONTINUE": -0.09498796534394825} Neighbour: CONTINUE at [variables_types at target, 4+ items; conditionals at target, 4+ items; loops just below target, 4+ items; budget left 16+; streak 1] with Q {"CONTINUE": 0.26038528}

## Reproduction of the reference fits

9 of 9 reference tables regenerated byte for byte and reproduced their test metrics exactly (reproduction_check.csv).

Native returns apply each model's own training weights. The common column rescores every policy with balanced weights.
Pass uses all episodes. The two premature columns divide by official finals and exclude exit evaluations. Episode-level numerators, exit outcomes and other forced masks are in episodes.csv. Confidence intervals for the entire team evaluation belong to Person 5.

Shared settings, training and evaluation seed ranges are recorded in selection.json. See by_fit.csv for each individual model and training.csv for local training curves when present.
