# Multi-agent evaluation

**All results come from a simulator, not real students.**

Command: `python scripts/evaluate_multiagent.py --episodes 30 --policy rule=rule,rule --policy rule_first=rule,first --policy learned=selected,learned --policy random=rule,random --policy always_final=always_final,rule --compare rule learned --compare rule rule_first --compare rule always_final --training-log tutor=outputs/phase2/tutor/training_curves.csv --training-log assessor=outputs/phase2/assessor_v2/training.csv --output-dir outputs/phase2/multiagent_eval_test30`

## Method A: outcomes on identical cases

30 episodes per profile and policy, split `test`, seeds 1000000 to 1000029, Assessor streak carried: False. Every policy plays the same (profile, seed) cases. Pass rate = official finals that were passed, over all episodes, with a Wilson 95% interval. Premature finals follow `scripts/assessor_harness.py`: an official final taken while the Assessor state was not confident; `chosen too early` = voluntary, `forced at budget` = no attempts left; both are shares of official finals. Repetition = repeated Tutor actions over Tutor actions. Seconds are wall-clock on the machine that ran the script.

### beginner

| policy | n | pass rate [95% CI] | mean attempts | too early | forced at budget | exit evals | repetition | Assessor return | Tutor return | s/episode |
|---|---|---|---|---|---|---|---|---|---|---|
| rule | 30 | 66.7% [48.8%, 80.8%] | 53.4 | 0 (0.0%) | 12 (46.2%) | 4 | 38.4% | 0.57 | 22.69 | 0.04766 |
| rule_first | 30 | 70.0% [52.1%, 83.3%] | 54.33 | 0 (0.0%) | 14 (48.3%) | 1 | 35.6% | 0.5533 | 28.93 | 0.04594 |
| learned | 30 | 56.7% [39.2%, 72.6%] | 51.77 | 16 (57.1%) | 10 (35.7%) | 2 | 35.2% | -0.4 | 25.57 | 0.04453 |
| random | 30 | 60.0% [42.3%, 75.4%] | 57.87 | 0 (0.0%) | 18 (64.3%) | 2 | 41.1% | -1.853 | 17.64 | 0.04811 |
| always_final | 30 | 36.7% [21.9%, 54.5%] | 38.43 | 26 (100.0%) | 0 (0.0%) | 4 | 25.1% | -1.8 | 30.84 | 0.03366 |

### intermediate

| policy | n | pass rate [95% CI] | mean attempts | too early | forced at budget | exit evals | repetition | Assessor return | Tutor return | s/episode |
|---|---|---|---|---|---|---|---|---|---|---|
| rule | 30 | 80.0% [62.7%, 90.5%] | 41.57 | 0 (0.0%) | 2 (6.7%) | 0 | 21.4% | 3.367 | 37.97 | 0.03754 |
| rule_first | 30 | 90.0% [74.4%, 96.5%] | 40 | 0 (0.0%) | 0 (0.0%) | 0 | 16.3% | 5.447 | 42.66 | 0.03347 |
| learned | 30 | 86.7% [70.3%, 94.7%] | 40 | 12 (40.0%) | 0 (0.0%) | 0 | 18.2% | 4.147 | 40.21 | 0.03697 |
| random | 30 | 80.0% [62.7%, 90.5%] | 42.97 | 0 (0.0%) | 1 (3.3%) | 0 | 22.2% | 3.46 | 38.36 | 0.03711 |
| always_final | 30 | 76.7% [59.1%, 88.2%] | 28.57 | 26 (86.7%) | 0 (0.0%) | 0 | 5.8% | 3 | 38.36 | 0.0254 |

### advanced

| policy | n | pass rate [95% CI] | mean attempts | too early | forced at budget | exit evals | repetition | Assessor return | Tutor return | s/episode |
|---|---|---|---|---|---|---|---|---|---|---|
| rule | 30 | 96.7% [83.3%, 99.4%] | 28.8 | 0 (0.0%) | 0 (0.0%) | 0 | 3.4% | 7.35 | 40.55 | 0.02628 |
| rule_first | 30 | 93.3% [78.7%, 98.2%] | 32.13 | 0 (0.0%) | 0 (0.0%) | 0 | 2.6% | 6.97 | 45.81 | 0.02692 |
| learned | 30 | 90.0% [74.4%, 96.5%] | 29.63 | 2 (6.7%) | 0 (0.0%) | 0 | 4.4% | 6.283 | 41.16 | 0.02802 |
| random | 30 | 90.0% [74.4%, 96.5%] | 28.9 | 0 (0.0%) | 0 (0.0%) | 0 | 2.5% | 6.397 | 40.45 | 0.02499 |
| always_final | 30 | 93.3% [78.7%, 98.2%] | 26.97 | 6 (20.0%) | 0 (0.0%) | 0 | 1.0% | 6.667 | 39.79 | 0.02434 |

### all

| policy | n | pass rate [95% CI] | mean attempts | too early | forced at budget | exit evals | repetition | Assessor return | Tutor return | s/episode |
|---|---|---|---|---|---|---|---|---|---|---|
| rule | 90 | 81.1% [71.8%, 87.9%] | 41.26 | 0 (0.0%) | 14 (16.3%) | 4 | 24.0% | 3.762 | 33.74 | 0.03716 |
| rule_first | 90 | 84.4% [75.6%, 90.5%] | 42.16 | 0 (0.0%) | 14 (15.7%) | 1 | 20.7% | 4.323 | 39.13 | 0.03544 |
| learned | 90 | 77.8% [68.2%, 85.1%] | 40.47 | 30 (34.1%) | 10 (11.4%) | 2 | 21.6% | 3.343 | 35.65 | 0.03651 |
| random | 90 | 76.7% [66.9%, 84.2%] | 43.24 | 0 (0.0%) | 19 (21.6%) | 2 | 25.6% | 2.668 | 32.15 | 0.03674 |
| always_final | 90 | 68.9% [58.7%, 77.5%] | 31.32 | 58 (67.4%) | 0 (0.0%) | 4 | 12.0% | 2.622 | 36.33 | 0.0278 |

![Pass rate](pass_rate.png)

## Paired comparison (pass rate, A minus B)

Paired percentile bootstrap of the per-case difference (10000 resamples, seed 0) and an exact two-sided McNemar test on the discordant cases.

| A | B | profile | cases | A pass | B pass | difference [95% CI] | only A | only B | McNemar p |
|---|---|---|---|---|---|---|---|---|---|
| rule | learned | beginner | 30 | 66.7% | 56.7% | 0.1 [-0.1333, 0.3333] | 8 | 5 | 0.5811 |
| rule | learned | intermediate | 30 | 80.0% | 86.7% | -0.06667 [-0.2333, 0.1] | 3 | 5 | 0.7266 |
| rule | learned | advanced | 30 | 96.7% | 90.0% | 0.06667 [0, 0.1667] | 2 | 0 | 0.5 |
| rule | learned | all | 90 | 81.1% | 77.8% | 0.03333 [-0.06667, 0.1336] | 13 | 10 | 0.6776 |
| rule | rule_first | beginner | 30 | 66.7% | 70.0% | -0.03333 [-0.2333, 0.2] | 5 | 6 | 1 |
| rule | rule_first | intermediate | 30 | 80.0% | 90.0% | -0.1 [-0.3, 0.1] | 3 | 6 | 0.5078 |
| rule | rule_first | advanced | 30 | 96.7% | 93.3% | 0.03333 [-0.06667, 0.1333] | 2 | 1 | 1 |
| rule | rule_first | all | 90 | 81.1% | 84.4% | -0.03333 [-0.1333, 0.06667] | 10 | 13 | 0.6776 |
| rule | always_final | beginner | 30 | 66.7% | 36.7% | 0.3 [0.06667, 0.5333] | 12 | 3 | 0.03516 |
| rule | always_final | intermediate | 30 | 80.0% | 76.7% | 0.03333 [-0.1333, 0.2] | 4 | 3 | 1 |
| rule | always_final | advanced | 30 | 96.7% | 93.3% | 0.03333 [0, 0.1] | 1 | 0 | 1 |
| rule | always_final | all | 90 | 81.1% | 68.9% | 0.1222 [0.02222, 0.2222] | 17 | 6 | 0.03469 |

## Method B: learning curves and convergence

Trailing moving average over full windows (window: 10% of the length of each run episodes). Convergence = first episode from which the moving average stays within 5% of its final value. A run counts as *settled* only if it stayed in that band for at least one full window; the convergence statistics use settled runs only (the per-seed table has the literal episode and the flag in `convergence_by_seed.csv`). Spread is across training seeds (sample standard deviation; n/a for one seed).

| agent | label | seeds | settled | final MA mean | final MA sd | final MA min..max | convergence mean | sd | min..max |
|---|---|---|---|---|---|---|---|---|---|
| assessor | balanced | 3 | 0 | 0.9014 | 0.5331 | 0.2958..1.3 | n/a | n/a | n/a..n/a |
| assessor | costly_attempts | 3 | 0 | 1.319 | 1.209 | 0.5..2.708 | n/a | n/a | n/a..n/a |
| assessor | delay_strict | 3 | 0 | 0.8722 | 0.5829 | 0.2083..1.3 | n/a | n/a | n/a..n/a |
| assessor | early_strict | 3 | 0 | 1.264 | 1.92 | -0.525..3.292 | n/a | n/a | n/a..n/a |
| assessor | harsh_failure | 3 | 0 | 0.3444 | 3.197 | -3.046..3.304 | n/a | n/a | n/a..n/a |
| assessor | small_pass | 3 | 0 | -1.003 | 0.1507 | -1.1..-0.8292 | n/a | n/a | n/a..n/a |
| tutor | baseline | 3 | 2 | 32.29 | 0.6031 | 31.63..32.81 | 1068 | 1156 | 250..1885 |
| tutor | rich | 3 | 3 | 31.73 | 0.6465 | 31.11..32.4 | 1139 | 977 | 250..2185 |
| tutor | uncertainty | 3 | 2 | 32.29 | 0.6031 | 31.63..32.81 | 1068 | 1156 | 250..1885 |

![Learning curves](learning_curves.png)

## Limits

- Existing Assessor and Tutor policies were each trained against a fixed partner; unless a policy came from joint training, its result here is not a joint-training result.
- Intervals describe sampling variation over simulated learners, not uncertainty about real learners.
- All results come from a simulator, not real students.
