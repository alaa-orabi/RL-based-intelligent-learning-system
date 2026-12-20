# Person 5: evaluation and technique comparison

**All results come from a simulator, not real students.**

Command: `python scripts/evaluate_comparison.py --workers 2 --time-training 100 --output-dir outputs\phase2\person5_final`

Cases: 300 per profile x 3 profiles = 900 per policy, test seeds 1000000 to 1000299; every policy plays the same (profile, seed) cases.

## 1. Technique comparison (all profiles)

Success = official final passed. Length = joint steps (each step is one Assessor decision; a Tutor action happens in every step except the final one). Rewards are the cumulative rewards of each agent over one episode (different scales, so they are not added in the main table). Time = wall-clock seconds to play one episode on the machine that ran this script. Intervals: Wilson over cases for baselines and single-seed rows, t interval across training seeds for multi-seed rows.

| group | kind | seeds | success [95% CI] | length | attempts | Assessor reward | Tutor reward | s/episode | exit evals | too early | forced at budget |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rule_baseline | baseline | 0 | 81.7% [79.0%, 84.1%] | 32.9 | 40.85 | 3.639 | 34.18 | 0.07339 | 2.7% | 0.0% | 19.6% |
| first_eligible | baseline | 0 | 83.9% [81.3%, 86.1%] | 33.2 | 42.12 | 4.026 | 38.64 | 0.06909 | 1.6% | 0.0% | 18.4% |
| random_tutor | baseline | 0 | 82.2% [79.6%, 84.6%] | 34.45 | 43.11 | 3.531 | 31.75 | 0.09137 | 3.3% | 0.0% | 22.8% |
| always_final | baseline | 0 | 69.1% [66.0%, 72.0%] | 26.76 | 32.02 | 2.578 | 36.03 | 0.07845 | 2.7% | 64.6% | 0.0% |
| single_policy_as_tutor | baseline | 0 | 77.2% [74.4%, 79.8%] | 34.06 | 43.09 | 3.459 | 32.29 | 0.1137 | 4.8% | 0.0% | 22.6% |
| Q-learning default | default | 3 | 79.9% [74.4%, 85.5%] | 35.37 | 44.5 | 3.088 | 31.29 | 0.04286 | 5.7% | 7.4% | 20.1% |
| SARSA default | default | 3 | 80.1% [77.4%, 82.8%] | 34.84 | 43.7 | 3.219 | 31.96 | 0.04163 | 5.0% | 11.6% | 22.3% |
| DQN (extra) default | default | 3 | 77.7% [73.3%, 82.1%] | 30.58 | 37.37 | 3.062 | 37.56 | 0.06489 | 2.0% | 45.3% | 11.3% |
| Q-learning tuned (ql_high_decay) | tuned | 1 | 80.7% [78.0%, 83.1%] | 35.15 | 43.98 | 3.006 | 31.38 | 0.04195 | 5.2% | 5.6% | 23.9% |
| SARSA tuned (sarsa_low_gamma) | tuned | 1 | 82.6% [79.9%, 84.9%] | 34.85 | 43.84 | 3.325 | 31.1 | 0.04175 | 4.6% | 0.2% | 27.0% |
| DQN (extra) tuned (dqn_lr5e4) | tuned | 1 | 81.2% [78.5%, 83.6%] | 33.76 | 41.87 | 2.83 | 35.01 | 0.04186 | 2.7% | 13.7% | 21.2% |

![Success rate](pass_rate_comparison.png)

![Other metrics](metrics_panel.png)

![By profile](pass_rate_by_profile.png)

## 2. Several training seeds

Learners were trained on several seeds (Person 4). Each seed's policy was evaluated on the same 900 cases. Interval = t interval across the training seeds (few seeds make it wide). Tuned policies exist only for the seeds listed; a row with one seed has no seed interval.

| group | seeds | success mean [95% t CI] | sd | length mean [CI] | Assessor reward [CI] | Tutor reward [CI] |
|---|---|---|---|---|---|---|
| Q-learning default | 1200 21200 41200 | 79.9% [74.4%, 85.5%] | 0.02226 | 35.37 [33.3, 37.44] | 3.088 [1.484, 4.692] | 31.29 [30.13, 32.44] |
| SARSA default | 1200 21200 41200 | 80.1% [77.4%, 82.8%] | 0.01072 | 34.84 [32.35, 37.32] | 3.219 [2.71, 3.728] | 31.96 [29.58, 34.34] |
| DQN (extra) default | 1200 21200 41200 | 77.7% [73.3%, 82.1%] | 0.01772 | 30.58 [27.5, 33.65] | 3.062 [2.652, 3.471] | 37.56 [35.08, 40.04] |
| Q-learning tuned (ql_high_decay) | 1200 | 80.7% [n/a] | n/a | 35.15 [n/a] | 3.006 [n/a] | 31.38 [n/a] |
| SARSA tuned (sarsa_low_gamma) | 1200 | 82.6% [n/a] | n/a | 34.85 [n/a] | 3.325 [n/a] | 31.1 [n/a] |
| DQN (extra) tuned (dqn_lr5e4) | 1200 | 81.2% [n/a] | n/a | 33.76 [n/a] | 2.83 [n/a] | 35.01 [n/a] |

![Seeds](multi_seed_pass_rate.png)

## 3. Paired comparisons (success rate, A minus B, all profiles)

Same cases for A and B; percentile bootstrap (2000 resamples) and exact McNemar test.

| comparison | cases | A | B | difference [95% CI] | only A | only B | McNemar p |
|---|---|---|---|---|---|---|---|
| Q-learning vs SARSA (default, representative seed) | 900 | 79.1% | 79.3% | -0.002222 [-0.03667, 0.02889] | 111 | 113 | 0.9467 |
| Q-learning vs SARSA (default, training seed 1200) | 900 | 79.1% | 79.3% | -0.002222 [-0.03667, 0.02889] | 111 | 113 | 0.9467 |
| Q-learning vs SARSA (default, training seed 21200) | 900 | 82.4% | 81.3% | 0.01111 [-0.01889, 0.04222] | 112 | 102 | 0.5385 |
| Q-learning vs SARSA (default, training seed 41200) | 900 | 78.2% | 79.7% | -0.01444 [-0.04667, 0.01667] | 103 | 116 | 0.4175 |
| Q-learning default vs rule baseline | 900 | 79.1% | 81.7% | -0.02556 [-0.05778, 0.005583] | 104 | 127 | 0.1476 |
| SARSA default vs rule baseline | 900 | 79.3% | 81.7% | -0.02333 [-0.05556, 0.01111] | 110 | 131 | 0.1975 |
| DQN default vs rule baseline | 900 | 78.9% | 81.7% | -0.02778 [-0.06111, 0.004444] | 106 | 131 | 0.1188 |
| DQN (extra) tuned vs default (training seed 1200) | 900 | 81.2% | 78.9% | 0.02333 [-0.006667, 0.05556] | 124 | 103 | 0.1842 |
| Q-learning tuned vs default (training seed 1200) | 900 | 80.7% | 79.1% | 0.01556 [-0.01556, 0.04889] | 121 | 107 | 0.3893 |
| SARSA tuned vs default (training seed 1200) | 900 | 82.6% | 79.3% | 0.03222 [0.001111, 0.06333] | 120 | 91 | 0.05365 |
| Q-learning default (two agents) vs single-agent main_rl | 900 | 79.1% | 77.0% | 0.02111 [-0.01333, 0.05333] | 121 | 102 | 0.228 |
| SARSA default (two agents) vs single-agent main_rl | 900 | 79.3% | 77.0% | 0.02333 [-0.01111, 0.05667] | 134 | 113 | 0.2031 |
| DQN default (two agents) vs single-agent main_rl | 900 | 78.9% | 77.0% | 0.01889 [-0.01333, 0.05222] | 131 | 114 | 0.3067 |
| rule baseline (two agents) vs single-agent main_rl | 900 | 81.7% | 77.0% | 0.04667 [0.01331, 0.08] | 143 | 101 | 0.008536 |

## 4. Convergence from the learning curves

Window 10% of each run, band 5% (Person 3's definition: a run is *settled* only if its moving average stays within the band for at least one full window). Spread is across training seeds.

| agent | run | seeds | settled | final MA mean | final MA sd | convergence episode mean |
|---|---|---|---|---|---|---|
| assessor | dqn_default | 3 | 0 | 1.043 | 0.8287 | n/a |
| assessor | q_learning_default | 3 | 0 | 2.226 | 0.9818 | n/a |
| assessor | sarsa_default | 3 | 0 | 2.074 | 1.366 | n/a |
| tutor | dqn_default | 3 | 0 | 38.14 | 0.1464 | n/a |
| tutor | q_learning_default | 3 | 1 | 32.89 | 2.249 | 497 |
| tutor | sarsa_default | 3 | 2 | 34.1 | 1.647 | 457 |

Learning gain = mean return of the last window minus the first window of each run:

| agent | run | gain mean [95% CI] | runs improved |
|---|---|---|---|
| assessor | dqn_default | 1.013 [-1.18, 3.206] | 2/3 |
| assessor | q_learning_default | 2.541 [-1.679, 6.762] | 3/3 |
| assessor | sarsa_default | 1.708 [-2.515, 5.931] | 3/3 |
| tutor | dqn_default | 2.731 [-0.5865, 6.049] | 3/3 |
| tutor | q_learning_default | -2.489 [-8.671, 3.693] | 1/3 |
| tutor | sarsa_default | -0.7796 [-2.927, 1.368] | 1/3 |

Number of settled runs at looser bands:

| agent | run | runs | 5% | 10% | 20% |
|---|---|---|---|---|---|
| assessor | dqn_default | 3 | 0 | 0 | 0 |
| assessor | q_learning_default | 3 | 0 | 0 | 0 |
| assessor | sarsa_default | 3 | 0 | 0 | 0 |
| tutor | dqn_default | 3 | 0 | 3 | 3 |
| tutor | q_learning_default | 3 | 1 | 1 | 3 |
| tutor | sarsa_default | 3 | 2 | 2 | 3 |

![Learning curves](learning_curves.png)

![Learning gain](learning_gain.png)

## 5. Two agents versus the single-agent policy

The Phase 1 single-agent policy picks every action itself (including when to take the final). Success means the same thing in both systems: the official final was passed (`course_completed` / `passed`). Rewards are not compared: the single agent and the two agents were trained on different reward definitions. Single-agent time includes its offline measurement code, so time is indicative only across the two families.

| system | policy | seeds | success [95% CI] | length | attempts | s/episode | exit evals |
|---|---|---|---|---|---|---|---|
| single agent (Phase 1) | single_main_rl | 1 (fixed file) | 77.0% [74.1%, 79.6%] | 33.57 | 42.13 | 0.01863 | 5.3% |
| single agent (Phase 1) | single_alternative_rl | 1 (fixed file) | 80.6% [77.8%, 83.0%] | 33.97 | 42.41 | 0.01853 | 4.8% |
| single agent (Phase 1) | single_fixed_sequence | 1 (fixed file) | 67.4% [64.3%, 70.4%] | 27.74 | 35.71 | 0.01465 | 12.6% |
| single agent (Phase 1) | single_rule_based | 1 (fixed file) | 69.1% [66.0%, 72.0%] | 30.31 | 40.16 | 0.01581 | 19.9% |
| two agents (Phase 2) | rule_baseline | 0 | 81.7% [79.0%, 84.1%] | 32.9 | 40.85 | 0.07339 | 2.7% |
| two agents (Phase 2) | Q-learning default | 3 | 79.9% [74.4%, 85.5%] | 35.37 | 44.5 | 0.04286 | 5.7% |
| two agents (Phase 2) | SARSA default | 3 | 80.1% [77.4%, 82.8%] | 34.84 | 43.7 | 0.04163 | 5.0% |
| two agents (Phase 2) | DQN (extra) default | 3 | 77.7% [73.3%, 82.1%] | 30.58 | 37.37 | 0.06489 | 2.0% |

![Single vs multi](single_vs_multi.png)

## 6. Training cost (measured here)

| algorithm | episodes | seconds | seconds/episode |
|---|---|---|---|
| q_learning | 100 | 3.078 | 0.03078 |
| sarsa | 100 | 3.03 | 0.0303 |
| dqn | 100 | 4.29 | 0.0429 |

## 7. Reproduction checks

26 of 26 numbers equal the ones published by Person 4 (`test_summary.csv`) and in Phase 1 (`outputs/evaluation/summary.csv`). Details: `reproduction_check.csv`.

## Limits

- Intervals describe sampling variation over simulated learners (and, for multi-seed rows, over training seeds), not real learners.
- Only a few training seeds exist, so t intervals across seeds are wide. Tuned policies were trained on one seed only.
- Tuned policies were chosen on validation cases (seeds from 2,000,000); test cases start at 1,000,000 and never overlap.
- DQN is an extra technique from Person 4 and was trained for fewer episodes than Q-learning and SARSA (see `configs/joint_training_config.json`).
- All results come from a simulator, not real students.
