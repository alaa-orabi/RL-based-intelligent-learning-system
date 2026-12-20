# Tutor agent and feature-importance XAI (Person 2, final stage)

Training uses the **fixed rule Assessor** (`RuleAssessor`): the Tutor learns only which learning activity to pick, and the Assessor decides when the final assessment is taken. Joint training with Person 4's trainer is still pending, so nothing here is a joint multi-agent result. All numbers below come from the files in this folder.

## Protocol

- Fits: 3 seeds (1200, 21200, 41200) per representation, 2500 episodes each, all with the same hyperparameters and reward.
- Q-learning settings read from `src/rl/training.py`: learning rate 0.15, discount 0.98, epsilon 1.0 to floor 0.05 with decay 0.9988 per completed episode.
- Validation: 30 seeds x 3 profiles (from 2000000). Test: 300 seeds x 3 profiles (from 1000000), scored once after the selection was frozen.
- Selection rule (written before any run, `selection.json`): Highest mean validation official pass rate across the three fits; ties broken by (1) lower mean attempts, (2) higher mean mastery gain, (3) higher mean Tutor episode return, (4) the fixed representation order baseline, trend, uncertainty, difficulty, rich.

## Test results: every representation and baseline

Mean ± sample SD over the three fits; baselines are single-policy rows.

| Policy | Official pass | Attempts | Mastery gain (pp) | Repetition rate | Tutor return | Voluntary / forced |
|---|---:|---:|---:|---:|---:|---:|
| **baseline** (mean of 3 fits) | 78.52% ± 0.17 pp | 41.80 ± 0.25 | 14.89 ± 0.15 | 24.23% | 32.94 ± 0.96 | 24.5 / 7.9 |
| **uncertainty** (mean of 3 fits) | 78.44% ± 0.38 pp | 41.84 ± 0.22 | 14.91 ± 0.15 | 24.27% | 32.93 ± 0.92 | 24.5 / 7.9 |
| **rich** (mean of 3 fits) | 79.37% ± 1.85 pp | 41.97 ± 0.12 | 15.00 ± 0.15 | 24.67% | 32.30 ± 0.44 | 24.6 / 7.9 |
| *rule (baseline)* | 81.67% | 40.85 | 15.70 | 23.39% | 34.18 | 24.4 / 7.5 |
| *first (baseline)* | 83.89% | 42.12 | 16.29 | 20.91% | 38.64 | 24.7 / 7.5 |
| *random (baseline)* | 80.11% | 43.05 | 14.72 | 25.47% | 31.73 | 24.9 / 8.4 |
| *main (baseline)* | 77.22% | 43.09 | 14.72 | 25.46% | 32.29 | 24.8 / 8.2 |

## Validation table (used for the selection)

| Representation | Official pass | Attempts | Mastery gain (pp) | Tutor return |
|---|---:|---:|---:|---:|
| baseline | 82.59% ± 3.90 pp | 41.81 ± 0.34 | 16.73 | 33.27 |
| uncertainty | 81.85% ± 2.80 pp | 41.77 ± 0.20 | 16.76 | 33.37 |
| rich | 79.63% ± 2.80 pp | 42.27 ± 0.62 | 16.54 | 32.50 |

The declared rule selected **baseline**; the representative fit is `baseline_1200`.

## Pilot gate: do the richer representations change decisions?

One fit per representation (seed 1200), scored on 10 pilot seeds per profile from 3000000 (disjoint from training, validation and test). Each richer representation is compared with the baseline representation on every voluntary state the baseline visited.

| Representation | States compared | Decisions changed | Share | Q keys visited | Table states |
|---|---:|---:|---:|---:|---:|
| baseline | 639 | 0 | 0.00% | 262 | 3312 |
| uncertainty | 639 | 6 | 0.94% | 264 | 3312 |
| rich | 639 | 430 | 67.29% | 375 | 14134 |

## State growth and sparsity

| Fit | States | Tried (state, action) pairs | Tried per row | Rows with a negative value |
|---|---:|---:|---:|---:|
| baseline_1200 | 3312 | 9972 | 3.01 | 321 |
| baseline_21200 | 3170 | 9892 | 3.12 | 352 |
| baseline_41200 | 3296 | 9899 | 3.00 | 350 |
| rich_1200 | 14134 | 21551 | 1.52 | 1863 |
| rich_21200 | 14408 | 21873 | 1.52 | 1889 |
| rich_41200 | 14120 | 21821 | 1.55 | 1891 |
| uncertainty_1200 | 3312 | 9972 | 3.01 | 321 |
| uncertainty_21200 | 3170 | 9892 | 3.12 | 352 |
| uncertainty_41200 | 3296 | 9899 | 3.00 | 350 |

Does the richer key actually split the observations?

Computed on the logged example observations (`representation_partition.csv`). `baseline_keys_mapping_to_one_key` counts baseline states that a richer key merged, so a non-zero value means the richer key is coarser somewhere.

| Representation | Observations | Distinct keys | Distinct baseline keys | Merged baseline states | Splits baseline states |
|---|---:|---:|---:|---:|---:|
| baseline | 600 | 237 | 237 | 0 | 0 |
| uncertainty | 600 | 237 | 237 | 0 | 0 |
| rich | 600 | 382 | 237 | 0 | 1 |

Representations whose 900 test-episode outcomes are identical within one training seed (identical outcomes mean identical behaviour on these cases):

- Seed 1200: 3 distinct behaviours from 3 representations — {baseline}; {uncertainty}; {rich}.
- Seed 21200: 3 distinct behaviours from 3 representations — {baseline}; {uncertainty}; {rich}.
- Seed 41200: 3 distinct behaviours from 3 representations — {baseline}; {uncertainty}; {rich}.

## Audit of the learned tables

`rows_where_untried_default_wins` counts Q rows whose best tried value is negative, so any eligible untried action's default zero would beat it. The decision columns come from replaying each fit greedily on the 90 validation cases: a decision counts as an untried-default win when the chosen activity has no learned value and every tried activity in that row is negative. A non-monotone decision is one where raising one skill's public mastery by a bin moves the choice, in the same skill, to a less advanced activity.

| Fit | Rows | Untried-default rows | Logged decisions | Untried-default wins | Share | Non-monotone | Share |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline_1200 | 9972 | 174 | 1765 | 3 | 0.17% | 121 | 6.86% |
| baseline_21200 | 9892 | 192 | 1745 | 11 | 0.63% | 130 | 7.45% |
| baseline_41200 | 9899 | 195 | 1727 | 5 | 0.29% | 113 | 6.54% |
| rich_1200 | 21551 | 1572 | 1722 | 62 | 3.60% | 128 | 7.43% |
| rich_21200 | 21873 | 1583 | 1761 | 61 | 3.46% | 137 | 7.78% |
| rich_41200 | 21821 | 1557 | 1776 | 46 | 2.59% | 140 | 7.88% |
| uncertainty_1200 | 9972 | 174 | 1757 | 3 | 0.17% | 121 | 6.89% |
| uncertainty_21200 | 9892 | 192 | 1750 | 15 | 0.86% | 131 | 7.49% |
| uncertainty_41200 | 9899 | 195 | 1726 | 4 | 0.23% | 113 | 6.55% |

## Where the logged decisions came from

Source: `xai_decision_sources.csv` (12 source rows across the fits).

| Decision source | Decisions | Share |
|---|---:|---:|
| learned_q_value | 368 | 40.89% |
| mask_removed_higher_q_action | 311 | 34.56% |
| mask_only_one_action | 218 | 24.22% |
| untried_default_tie_break | 3 | 0.33% |
## Stability under a 1e-9 mastery perturbation

Source: `xai_stability.csv` (682 logged decisions).

- Comparable decisions: 682 of 682.
- Same action after the perturbation: **682 of 682** (100.00%).
- With a non-zero margin, also the same top group and sign: **368 of 368** (100.00%).
## Faithfulness: neutralizing the top group against a random group

Source: `xai_faithfulness.csv` (368 logged decisions).

- Decisions with a testable margin: 368.
- Mean margin reduction from the top group: 1.9491; from a random group: 0.7364.
- Top group reduced the margin more often: **247 of 368** (67.12%).
## Model randomization: shuffled Q values

Source: `xai_randomization.csv` (682 logged decisions).

- Decisions with a non-zero attribution vector: 368 of 682.
- Top group changed after shuffling the table's values: 38 of 368 (10.33%).
- Mean relative L1 change in the attribution vector: 2.50.
## Shapley efficiency

Source: `xai_efficiency.csv` (682 logged decisions).

- Decisions with a non-zero margin: 368 of 682.
- Largest |sum(attributions) - value difference| over both baselines: 5.33e-15 (exact Shapley, so this is floating-point noise).
## Baseline sensitivity

Source: `xai_baseline_sensitivity.csv` (682 logged decisions).

- Mean L1 difference between the `neutral` and `low_mastery` attribution vectors: 1.3525.
- Same top group under both baselines: 577 of 682.
## Global importance

Mean |attribution| per feature group over the learned-value decisions of the selected fits; mean ± sample SD across the three fits.

| Feature group | Mean | SD across fits |
|---|---:|---:|
| mastery | 0.4657 | 0.0219 |
| evidence | 0.5118 | 0.0141 |
| recent_trend | 0.0000 | 0.0000 |
| budget | 0.5017 | 0.0315 |
| repetition | 0.3306 | 0.0045 |
| prerequisites_lessons | 0.0000 | 0.0000 |
| preferences | 0.0000 | 0.0000 |

## Honest limits

- Training uses the fixed rule Assessor. Joint training with Person 4 and the integrated multi-agent loop are still open, so these are component results, not joint multi-agent results.
- Feature importance explains the learned table under declared interventions. It is not causal evidence about learning, and it never reads hidden simulator state.
- Pass rates are high for every policy because the Assessor decides when the final is taken; the Tutor's influence is limited to which activity is practised. Differences of a few points over the test cases should not be read as a ranking without Person 5's confidence intervals.
- A learned value of zero is indistinguishable from an untried action; the audit quantifies how often that decides a logged decision, and the learned policy is reported unchanged.
- Person 6's snippet uses a policy file that exists (`outputs/phase2/tutor/policies/<selected>.json`).
