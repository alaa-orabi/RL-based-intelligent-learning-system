# Person 5: evaluation and technique comparison

**All results come from a simulator, not real students.**

Command: `python scripts/evaluate_comparison.py --episodes 20 --workers 1 --output-dir outputs\phase2\person5_quick`

Cases: 20 per profile x 3 profiles = 60 per policy, test seeds 1000000 to 1000019; every policy plays the same (profile, seed) cases.

## 1. Technique comparison (all profiles)

Success = official final passed. Length = joint steps (each step is one Assessor decision; a Tutor action happens in every step except the final one). Rewards are the cumulative rewards of each agent over one episode (different scales, so they are not added in the main table). Time = wall-clock seconds to play one episode on the machine that ran this script. Intervals: Wilson over cases for baselines and single-seed rows, t interval across training seeds for multi-seed rows.

| group | kind | seeds | success [95% CI] | length | attempts | Assessor reward | Tutor reward | s/episode | exit evals | too early | forced at budget |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rule_baseline | baseline | 0 | 81.7% [70.1%, 89.4%] | 32.6 | 40.5 | 3.935 | 34.66 | 0.03876 | 3.3% | 0.0% | 15.5% |
| first_eligible | baseline | 0 | 83.3% [72.0%, 90.7%] | 32.83 | 41.6 | 4.23 | 40.27 | 0.03669 | 0.0% | 0.0% | 11.7% |
| random_tutor | baseline | 0 | 80.0% [68.2%, 88.2%] | 34.4 | 43.1 | 2.375 | 33.43 | 0.03799 | 0.0% | 0.0% | 20.0% |
| always_final | baseline | 0 | 71.7% [59.2%, 81.5%] | 25.9 | 30.85 | 2.933 | 36.83 | 0.02757 | 3.3% | 67.2% | 0.0% |
| single_policy_as_tutor | baseline | 0 | 76.7% [64.6%, 85.6%] | 34.72 | 44.1 | 3.637 | 32.19 | 0.0492 | 6.7% | 0.0% | 19.6% |
| Q-learning default | default | 3 | 86.1% [70.4%, 100.0%] | 35.16 | 44.11 | 3.642 | 32.73 | 0.04102 | 2.2% | 7.5% | 19.2% |
| SARSA default | default | 3 | 73.9% [64.3%, 83.5%] | 34.38 | 42.99 | 2.708 | 33.36 | 0.03921 | 3.9% | 14.2% | 17.7% |
| DQN (extra) default | default | 3 | 80.0% [72.8%, 87.2%] | 30.18 | 36.8 | 3.226 | 38.88 | 0.0347 | 1.7% | 48.0% | 8.5% |
| Q-learning tuned (ql_high_decay) | tuned | 1 | 78.3% [66.4%, 86.9%] | 34.58 | 43.03 | 2.665 | 33.3 | 0.03972 | 3.3% | 5.2% | 27.6% |
| SARSA tuned (sarsa_low_gamma) | tuned | 1 | 83.3% [72.0%, 90.7%] | 34.5 | 43.3 | 3.502 | 32.83 | 0.03959 | 3.3% | 0.0% | 19.0% |
| DQN (extra) tuned (dqn_lr5e4) | tuned | 1 | 88.3% [77.8%, 94.2%] | 33.42 | 41.42 | 3.787 | 36.94 | 0.04035 | 0.0% | 20.0% | 13.3% |

![Success rate](pass_rate_comparison.png)

![Other metrics](metrics_panel.png)

![By profile](pass_rate_by_profile.png)

## 2. Several training seeds

Learners were trained on several seeds (Person 4). Each seed's policy was evaluated on the same 60 cases. Interval = t interval across the training seeds (few seeds make it wide). Tuned policies exist only for the seeds listed; a row with one seed has no seed interval.

| group | seeds | success mean [95% t CI] | sd | length mean [CI] | Assessor reward [CI] | Tutor reward [CI] |
|---|---|---|---|---|---|---|
| Q-learning default | 1200 21200 41200 | 86.1% [70.4%, 100.0%] | 0.0631 | 35.16 [32.89, 37.42] | 3.642 [1.999, 5.284] | 32.73 [29.82, 35.65] |
| SARSA default | 1200 21200 41200 | 73.9% [64.3%, 83.5%] | 0.03849 | 34.38 [31.91, 36.85] | 2.708 [0.1823, 5.234] | 33.36 [30.59, 36.13] |
| DQN (extra) default | 1200 21200 41200 | 80.0% [72.8%, 87.2%] | 0.02887 | 30.18 [27.23, 33.13] | 3.226 [2.6, 3.853] | 38.88 [38, 39.77] |
| Q-learning tuned (ql_high_decay) | 1200 | 78.3% [n/a] | n/a | 34.58 [n/a] | 2.665 [n/a] | 33.3 [n/a] |
| SARSA tuned (sarsa_low_gamma) | 1200 | 83.3% [n/a] | n/a | 34.5 [n/a] | 3.502 [n/a] | 32.83 [n/a] |
| DQN (extra) tuned (dqn_lr5e4) | 1200 | 88.3% [n/a] | n/a | 33.42 [n/a] | 3.787 [n/a] | 36.94 [n/a] |

![Seeds](multi_seed_pass_rate.png)

## 3. Paired comparisons (success rate, A minus B, all profiles)

Same cases for A and B; percentile bootstrap (2000 resamples) and exact McNemar test.

| comparison | cases | A | B | difference [95% CI] | only A | only B | McNemar p |
|---|---|---|---|---|---|---|---|
| Q-learning vs SARSA (default, representative seed) | 60 | 81.7% | 78.3% | 0.03333 [-0.08333, 0.15] | 8 | 6 | 0.7905 |
| Q-learning vs SARSA (default, training seed 1200) | 60 | 81.7% | 78.3% | 0.03333 [-0.08333, 0.15] | 8 | 6 | 0.7905 |
| Q-learning vs SARSA (default, training seed 21200) | 60 | 93.3% | 71.7% | 0.2167 [0.1, 0.3333] | 15 | 2 | 0.00235 |
| Q-learning vs SARSA (default, training seed 41200) | 60 | 83.3% | 71.7% | 0.1167 [0, 0.2333] | 11 | 4 | 0.1185 |
| Q-learning default vs rule baseline | 60 | 81.7% | 81.7% | 0 [-0.1333, 0.1333] | 9 | 9 | 1 |
| SARSA default vs rule baseline | 60 | 78.3% | 81.7% | -0.03333 [-0.1667, 0.1167] | 9 | 11 | 0.8238 |
| DQN default vs rule baseline | 60 | 78.3% | 81.7% | -0.03333 [-0.15, 0.08333] | 6 | 8 | 0.7905 |
| DQN (extra) tuned vs default (training seed 1200) | 60 | 88.3% | 78.3% | 0.1 [-0.01667, 0.2167] | 10 | 4 | 0.1796 |
| Q-learning tuned vs default (training seed 1200) | 60 | 78.3% | 81.7% | -0.03333 [-0.1667, 0.1] | 8 | 10 | 0.8145 |
| SARSA tuned vs default (training seed 1200) | 60 | 83.3% | 78.3% | 0.05 [-0.06667, 0.1667] | 7 | 4 | 0.5488 |
| Q-learning default (two agents) vs single-agent main_rl | 60 | 81.7% | 75.0% | 0.06667 [-0.05, 0.1833] | 9 | 5 | 0.424 |
| SARSA default (two agents) vs single-agent main_rl | 60 | 78.3% | 75.0% | 0.03333 [-0.08375, 0.1667] | 9 | 7 | 0.8036 |
| DQN default (two agents) vs single-agent main_rl | 60 | 78.3% | 75.0% | 0.03333 [-0.1, 0.1667] | 9 | 7 | 0.8036 |
| rule baseline (two agents) vs single-agent main_rl | 60 | 81.7% | 75.0% | 0.06667 [-0.08333, 0.2167] | 12 | 8 | 0.5034 |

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
| single agent (Phase 1) | single_main_rl | 1 (fixed file) | 75.0% [62.8%, 84.2%] | 33.73 | 42.32 | 0.01759 | 6.7% |
| single agent (Phase 1) | single_alternative_rl | 1 (fixed file) | 85.0% [73.9%, 91.9%] | 33.13 | 41.18 | 0.01741 | 3.3% |
| single agent (Phase 1) | single_fixed_sequence | 1 (fixed file) | 78.3% [66.4%, 86.9%] | 26.97 | 34.48 | 0.01334 | 6.7% |
| single agent (Phase 1) | single_rule_based | 1 (fixed file) | 76.7% [64.6%, 85.6%] | 30.02 | 39.67 | 0.01534 | 11.7% |
| two agents (Phase 2) | rule_baseline | 0 | 81.7% [70.1%, 89.4%] | 32.6 | 40.5 | 0.03876 | 3.3% |
| two agents (Phase 2) | Q-learning default | 3 | 86.1% [70.4%, 100.0%] | 35.16 | 44.11 | 0.04102 | 2.2% |
| two agents (Phase 2) | SARSA default | 3 | 73.9% [64.3%, 83.5%] | 34.38 | 42.99 | 0.03921 | 3.9% |
| two agents (Phase 2) | DQN (extra) default | 3 | 80.0% [72.8%, 87.2%] | 30.18 | 36.8 | 0.0347 | 1.7% |

![Single vs multi](single_vs_multi.png)

## Limits

- Intervals describe sampling variation over simulated learners (and, for multi-seed rows, over training seeds), not real learners.
- Only a few training seeds exist, so t intervals across seeds are wide. Tuned policies were trained on one seed only.
- Tuned policies were chosen on validation cases (seeds from 2,000,000); test cases start at 1,000,000 and never overlap.
- DQN is an extra technique from Person 4 and was trained for fewer episodes than Q-learning and SARSA (see `configs/joint_training_config.json`).
- All results come from a simulator, not real students.
