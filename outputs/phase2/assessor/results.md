# Assessor timing experiment

Training source: person1_fixed_tutor_harness. The fixed Tutor is the supplied v1.3 main policy.
All rates below come from simulated learners. Each policy saw the same 300 seeds in each of three profiles.

## Matched held-out comparison

| Policy | Episodes | Official finals | Official pass / all | Attempts | Chosen early / official | Forced early at budget / official | Common return | Native return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rule | 900 | 852 | 78.00% | 42.38 | 0.00% | 23.24% | 3.595 | 3.595 |
| always_final | 900 | 852 | 66.67% | 34.63 | 63.73% | 1.29% | 2.449 | 2.449 |
| early_strict_1200 | 900 | 852 | 75.33% | 40.32 | 22.89% | 16.43% | 3.256 | 2.389 |

## Reward sensitivity

Each entry is the mean ± sample standard deviation across three independent fits evaluated on identical cases.

| Training reward | Official pass | Attempts | Chosen early | Forced early at budget | Common return | Native return |
|---|---:|---:|---:|---:|---:|---:|
| balanced | 72.63% ± 3.19 pp | 38.160 ± 2.125 | 39.24% ± 15.24 pp | 10.80% ± 6.30 pp | 3.061 ± 0.188 | 3.061 ± 0.188 |
| early_strict | 77.44% ± 1.85 pp | 41.997 ± 1.469 | 9.12% ± 12.09 pp | 21.64% ± 4.52 pp | 3.330 ± 0.071 | 2.985 ± 0.527 |
| delay_strict | 72.63% ± 3.19 pp | 38.160 ± 2.125 | 39.24% ± 15.24 pp | 10.80% ± 6.30 pp | 3.061 ± 0.188 | 3.060 ± 0.188 |

## Selection before held-out scoring

The declared rule selected **early_strict** on disjoint validation cases. Seed **1200** was fixed as the representative fit in advance.

| Reward | Validation pass, mean across fits |
|---|---:|
| balanced | 72.22% |
| early_strict | 80.37% |
| delay_strict | 72.22% |

Native returns apply each model's own training weights. The common column rescores every policy with balanced weights.
Pass uses all episodes. The two premature columns divide by official finals and exclude exit evaluations. Episode-level numerators, exit outcomes and other forced masks are in episodes.csv. Confidence intervals for the entire team evaluation belong to Person 5.

Shared settings, training and evaluation seed ranges are recorded in selection.json. See by_fit.csv for each individual model and training.csv for local training curves when present.
