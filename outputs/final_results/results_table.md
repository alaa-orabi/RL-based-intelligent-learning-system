# Final comparison: RL policies vs baselines

Same 300 held-out simulated learners per profile (900 in total) for every policy (seeds 1,000,000-1,000,299, never used in training), activity limit 60 attempts, success = official final passed (>= 70%).

## Overall

| Policy | Profile | Goal completion | 95% CI | Mean final score | Activities to goal | Attempts to goal (/60) | Exit evals |
|---|---|---|---|---|---|---|---|
| Main RL (Q-learning) | all | **77.0%** | [74.1%, 79.6%] | 82.1% | 31.2 | 39.9 | 48 |
| Alternative RL (efficiency reward) | all | **80.6%** | [77.8%, 83.0%] | 83.0% | 31.7 | 40.4 | 43 |
| Rule-based baseline | all | **69.1%** | [66.0%, 72.0%] | 83.2% | 26.2 | 35.3 | 179 |
| Fixed-sequence baseline | all | **67.4%** | [64.3%, 70.4%] | 78.2% | 24.0 | 31.4 | 113 |

## By learner profile

| Policy | Profile | Goal completion | 95% CI | Mean final score | Activities to goal | Attempts to goal (/60) | Exit evals |
|---|---|---|---|---|---|---|---|
| Main RL (Q-learning) | beginner | 56.3% | [50.7%, 61.8%] | 75.1% | 42.3 | 57.1 | 45 |
| Main RL (Q-learning) | intermediate | 84.3% | [79.8%, 88.0%] | 83.8% | 31.8 | 40.9 | 3 |
| Main RL (Q-learning) | advanced | 90.3% | [86.5%, 93.2%] | 87.5% | 23.7 | 28.4 | 0 |
| Alternative RL (efficiency reward) | beginner | 64.3% | [58.8%, 69.5%] | 77.9% | 42.7 | 57.2 | 42 |
| Alternative RL (efficiency reward) | intermediate | 82.0% | [77.3%, 85.9%] | 83.0% | 32.5 | 41.7 | 1 |
| Alternative RL (efficiency reward) | advanced | 95.3% | [92.3%, 97.2%] | 88.1% | 23.7 | 28.0 | 0 |
| Rule-based baseline | beginner | 35.7% | [30.5%, 41.2%] | 79.2% | 38.3 | 53.5 | 168 |
| Rule-based baseline | intermediate | 78.7% | [73.7%, 82.9%] | 82.8% | 27.4 | 37.1 | 11 |
| Rule-based baseline | advanced | 93.0% | [89.5%, 95.4%] | 87.5% | 20.6 | 26.9 | 0 |
| Fixed-sequence baseline | beginner | 34.0% | [28.9%, 39.5%] | 67.2% | 32.4 | 44.0 | 108 |
| Fixed-sequence baseline | intermediate | 75.3% | [70.2%, 79.9%] | 80.0% | 23.4 | 30.5 | 5 |
| Fixed-sequence baseline | advanced | 93.0% | [89.5%, 95.4%] | 87.4% | 21.3 | 27.5 | 0 |

*Activities to goal* and *attempts to goal* are averaged over learners who reached the goal only. *Activities* include lessons, exercises, challenges and checkpoints. *Attempts* are budget units (one per lesson, ordinary practice item, checkpoint form or challenge form).


## Activity use and evidence by profile

| Policy | Profile | Attempts (all) | Repeats/learner | Repeat share | Repeats after mastery/learner | Premature official finals | Hidden gain | Difficulty match |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| main_rl | beginner | 57.44 | 17.86 | 61.6% | 0.00 | 69.4% | 0.522 | 31.1% |
| main_rl | intermediate | 40.61 | 6.46 | 37.0% | 0.00 | 4.4% | 0.332 | 36.9% |
| main_rl | advanced | 28.34 | 0.59 | 6.5% | 0.00 | 0.0% | 0.132 | 47.8% |
| main_rl | all | 42.13 | 8.30 | 44.8% | 0.00 | 22.3% | 0.329 | 35.7% |
| alternative_rl | beginner | 57.76 | 18.11 | 61.7% | 0.00 | 74.4% | 0.527 | 29.8% |
| alternative_rl | intermediate | 41.35 | 6.88 | 38.0% | 0.00 | 6.0% | 0.333 | 34.9% |
| alternative_rl | advanced | 28.10 | 0.59 | 6.5% | 0.00 | 0.0% | 0.132 | 48.4% |
| alternative_rl | all | 42.41 | 8.53 | 45.2% | 0.00 | 24.5% | 0.331 | 34.4% |
| rule_based | beginner | 56.56 | 22.08 | 68.8% | 0.00 | 22.0% | 0.512 | 28.2% |
| rule_based | intermediate | 37.11 | 7.55 | 40.8% | 0.00 | 0.3% | 0.331 | 25.5% |
| rule_based | advanced | 26.83 | 0.53 | 4.6% | 0.00 | 0.0% | 0.133 | 24.4% |
| rule_based | all | 40.16 | 10.05 | 48.5% | 0.00 | 4.2% | 0.325 | 26.7% |
| fixed_sequence | beginner | 48.98 | 16.65 | 60.9% | 7.86 | 99.5% | 0.469 | 22.6% |
| fixed_sequence | intermediate | 30.73 | 2.62 | 18.0% | 1.34 | 80.7% | 0.314 | 23.2% |
| fixed_sequence | advanced | 27.43 | 0.29 | 2.4% | 0.12 | 16.0% | 0.134 | 26.4% |
| fixed_sequence | all | 35.71 | 6.52 | 36.1% | 3.11 | 60.6% | 0.306 | 23.6% |

## Skill estimates and different-form gain

| Policy | Profile | Skill | Diagnostic | Final | Final − diagnostic | Posterior mastery | Hidden gain |
|---|---|---|---:|---:|---:|---:|---:|
| main_rl | beginner | variables_types | 0.764 | 0.909 | 0.144 | 0.769 | 0.380 |
| main_rl | beginner | conditionals | 0.343 | 0.875 | 0.532 | 0.719 | 0.624 |
| main_rl | beginner | loops | 0.183 | 0.570 | 0.387 | 0.568 | 0.563 |
| main_rl | intermediate | variables_types | 0.931 | 0.908 | -0.023 | 0.845 | 0.177 |
| main_rl | intermediate | conditionals | 0.679 | 0.900 | 0.221 | 0.763 | 0.329 |
| main_rl | intermediate | loops | 0.407 | 0.752 | 0.344 | 0.715 | 0.490 |
| main_rl | advanced | variables_types | 0.932 | 0.932 | 0.000 | 0.861 | 0.065 |
| main_rl | advanced | conditionals | 0.913 | 0.924 | 0.011 | 0.833 | 0.111 |
| main_rl | advanced | loops | 0.828 | 0.805 | -0.022 | 0.794 | 0.220 |
| main_rl | all | variables_types | 0.876 | 0.916 | 0.040 | 0.825 | 0.207 |
| main_rl | all | conditionals | 0.645 | 0.900 | 0.255 | 0.771 | 0.355 |
| main_rl | all | loops | 0.473 | 0.709 | 0.236 | 0.692 | 0.424 |
| alternative_rl | beginner | variables_types | 0.764 | 0.903 | 0.138 | 0.770 | 0.379 |
| alternative_rl | beginner | conditionals | 0.343 | 0.885 | 0.542 | 0.718 | 0.623 |
| alternative_rl | beginner | loops | 0.183 | 0.630 | 0.447 | 0.561 | 0.578 |
| alternative_rl | intermediate | variables_types | 0.931 | 0.920 | -0.011 | 0.848 | 0.177 |
| alternative_rl | intermediate | conditionals | 0.679 | 0.894 | 0.215 | 0.764 | 0.330 |
| alternative_rl | intermediate | loops | 0.407 | 0.730 | 0.323 | 0.713 | 0.493 |
| alternative_rl | advanced | variables_types | 0.932 | 0.919 | -0.013 | 0.849 | 0.064 |
| alternative_rl | advanced | conditionals | 0.913 | 0.940 | 0.027 | 0.835 | 0.112 |
| alternative_rl | advanced | loops | 0.828 | 0.816 | -0.011 | 0.790 | 0.220 |
| alternative_rl | all | variables_types | 0.876 | 0.914 | 0.038 | 0.822 | 0.207 |
| alternative_rl | all | conditionals | 0.645 | 0.906 | 0.261 | 0.772 | 0.355 |
| alternative_rl | all | loops | 0.473 | 0.726 | 0.253 | 0.688 | 0.431 |
| rule_based | beginner | variables_types | 0.764 | 0.813 | 0.049 | 0.776 | 0.283 |
| rule_based | beginner | conditionals | 0.343 | 0.835 | 0.492 | 0.715 | 0.560 |
| rule_based | beginner | loops | 0.183 | 0.749 | 0.566 | 0.643 | 0.694 |
| rule_based | intermediate | variables_types | 0.931 | 0.916 | -0.016 | 0.856 | 0.171 |
| rule_based | intermediate | conditionals | 0.679 | 0.872 | 0.193 | 0.779 | 0.311 |
| rule_based | intermediate | loops | 0.407 | 0.746 | 0.338 | 0.714 | 0.511 |
| rule_based | advanced | variables_types | 0.932 | 0.938 | 0.006 | 0.866 | 0.066 |
| rule_based | advanced | conditionals | 0.913 | 0.911 | -0.002 | 0.845 | 0.113 |
| rule_based | advanced | loops | 0.828 | 0.811 | -0.016 | 0.798 | 0.222 |
| rule_based | all | variables_types | 0.876 | 0.889 | 0.013 | 0.832 | 0.173 |
| rule_based | all | conditionals | 0.645 | 0.873 | 0.228 | 0.780 | 0.328 |
| rule_based | all | loops | 0.473 | 0.769 | 0.296 | 0.718 | 0.475 |
| fixed_sequence | beginner | variables_types | 0.764 | 0.897 | 0.133 | 0.852 | 0.435 |
| fixed_sequence | beginner | conditionals | 0.343 | 0.880 | 0.537 | 0.703 | 0.587 |
| fixed_sequence | beginner | loops | 0.183 | 0.393 | 0.209 | 0.367 | 0.386 |
| fixed_sequence | intermediate | variables_types | 0.931 | 0.922 | -0.009 | 0.866 | 0.180 |
| fixed_sequence | intermediate | conditionals | 0.679 | 0.886 | 0.207 | 0.786 | 0.320 |
| fixed_sequence | intermediate | loops | 0.407 | 0.667 | 0.260 | 0.578 | 0.442 |
| fixed_sequence | advanced | variables_types | 0.932 | 0.934 | 0.002 | 0.866 | 0.066 |
| fixed_sequence | advanced | conditionals | 0.913 | 0.898 | -0.015 | 0.845 | 0.113 |
| fixed_sequence | advanced | loops | 0.828 | 0.822 | -0.006 | 0.785 | 0.224 |
| fixed_sequence | all | variables_types | 0.876 | 0.918 | 0.042 | 0.861 | 0.227 |
| fixed_sequence | all | conditionals | 0.645 | 0.888 | 0.243 | 0.778 | 0.340 |
| fixed_sequence | all | loops | 0.473 | 0.627 | 0.154 | 0.577 | 0.351 |

[Paired risk differences, 95% bootstrap intervals and McNemar tests](paired_comparisons.csv) · [Exercise scores and denominators by activity index](learning_curves.csv) · [Sensitivity and ablation](sensitivity.csv).
