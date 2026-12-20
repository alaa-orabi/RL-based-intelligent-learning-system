# Person 5 Delivery: Evaluation and Technique Comparison

All results come from a simulator, not real students.

## 1. What is delivered

| Item | Path |
|---|---|
| Evaluation script (all stages) | `scripts/evaluate_comparison.py` |
| Tests (18) | `tests/test_person5_evaluation.py` |
| Results folder | `outputs/phase2/person5_final/` |
| This document | `docs/phase2/PERSON5_DELIVERY.md` |

No file of Persons 1 to 4 was changed. The script **imports and reuses**:

`run_cases`, the baseline builders, the convergence analysis and the curve plot from `scripts/evaluate_multiagent.py` (Person 3);

the statistics in `src/multiagent/metrics.py` (Person 3); `load_saved_pair` from `src/multiagent/joint_training.py` (Person 4);

`build_policies` and `run_one` from `scripts/evaluate_policies.py` (Phase 1, the single-agent policy).

## 2. How to run (Windows PowerShell, from the `full_project` folder)

```powershell
py -3.12 -m venv .venv                                              # once
.\.venv\Scripts\python.exe -m pip install -r requirements.txt       # once
# quick check, about 1 minute, writes to a separate folder
.\.venv\Scripts\python.exe scripts\evaluate_comparison.py --episodes 20 --workers 1 --output-dir outputs\phase2\person5_quick
# the delivered full evaluation (900 cases per policy; runtime depends on the machine)
.\.venv\Scripts\python.exe scripts\evaluate_comparison.py --workers 2 --time-training 100
# tests
.\.venv\Scripts\python.exe -m pytest tests\test_person5_evaluation.py -q
.\.venv\Scripts\python.exe -m pytest tests -q
```

Useful options: `--episodes N` (per profile), `--workers 1` (no multiprocessing; use it if parallel runs misbehave on your machine),
`--algorithms q_learning sarsa` (leave DQN out), `--skip-single-agent`, `--skip-convergence`, `--time-training N`, `--output-dir`.

The evaluation script has been verified on Windows PowerShell using Python 3.12. The quick evaluation completed successfully, and all 429 project tests passed.

Re-running after Person 4 adds policies: the script finds every file named `assessor_<algorithm>_<default|tuned_<config>>_<seed>.json`
(with its matching `tutor_` file) in `outputs/phase2/person4/policies/`. Tuned policies for more seeds appear in the multi-seed table automatically.

## 3. What each stage measures

| Official item | Where |
|---|---|
| Success rate | Official final passed, with Wilson 95% interval (`pass_rate*` columns) |
| Average episode length | Joint steps per episode (`mean_steps`); learning attempts used (`mean_attempts`) |
| Average cumulative reward | Per episode: Assessor reward, Tutor reward, and their sum (`mean_joint_return`) |
| Execution time | Wall-clock seconds per evaluated episode; training time per algorithm with `--time-training` |
| Convergence from learning curves | Moving average, settling episode, learning gain, sensitivity to the band width |
| Q-learning vs SARSA vs baselines | `comparison_table.csv`, paired tests, graphs |
| Several training seeds + confidence intervals | `per_seed_results.csv`, `multi_seed_summary.csv` (t interval across seeds) |
| Two agents vs single agent | `single_vs_multi.csv`, paired tests against `single_main_rl` |

Policies compared: baselines `rule_baseline`, `first_eligible`, `random_tutor`, `always_final` (lower bound), `single_policy_as_tutor`;
Q-learning and SARSA default policies on seeds 1200, 21200, 41200; DQN (extra) the same way; validation-tuned policies (seed 1200 only) are always shown separately and hatched in the graphs.

## 4. Results (300 test episodes per profile, 900 cases per policy)

| Group | Training seeds | Success [95% CI] | Length (steps) | Time/episode |
|---|---|---|---|---|
| rule baseline | - | 81.7% [79.0, 84.1] | 32.9 | 0.07339 s |
| first-eligible baseline | - | 83.9% [81.3, 86.1] | 33.2 | 0.06909 s |
| Q-learning default | 3 | 79.9% [74.4, 85.5] | 35.4 | 0.04286 s |
| SARSA default | 3 | 80.1% [77.4, 82.8] | 34.8 | 0.04163 s |
| DQN (extra) default | 3 | 77.7% [73.3, 82.1] | 30.6 | 0.06489 s |
| Q-learning tuned | 1 | 80.7% [78.0, 83.1] | 35.2 | 0.04195 s |
| SARSA tuned | 1 | 82.6% [79.9, 84.9] | 34.9 | 0.04175 s |
| Single agent `main_rl` (Phase 1) | - | 77.0% [74.1, 79.6] | 33.6 | 0.018 s* |

Intervals: Wilson over cases for baselines, single seed and single agent; t interval across training seeds for multi-seed rows.

*Single-agent time includes its offline measurement code, so time is indicative only across the two families. Full tables, per-profile values, rewards, premature-final rates: `results.md`.

What the evidence supports (see `paired_comparisons.csv` for every test):

- **Q-learning and SARSA do not differ**: difference -0.2 points (p = 0.95) on seed 1200 and also not significant on seeds 21200 and 41200. Q-learning varies more across seeds (sd 2.2 points against 1.1).
- **Learned agents do not beat the simple rules.** Every default learner is 2.3 to 2.8 points below the rule baseline; none of those gaps is significant (p between 0.12 and 0.20). The first-eligible baseline is the best row.
- **Tuning**: SARSA tuned is 3.2 points above SARSA default on the same cases, borderline (p = 0.054); the other tuned gains are not significant. Tuned policies come from one seed, so this may be seed luck.
- **Two agents vs single agent**: learned two-agent systems are 1.9 to 2.3 points above `main_rl`, not significant (p 0.20 to 0.31). The rule-based two-agent baseline is 4.7 points above `main_rl` (p = 0.009).
- **Convergence**: the Assessor curve never settles inside a 5% band at any band tried (5, 10, 20%), although its return rises in 3 of 3 Q-learning and SARSA runs (gain +2.5 and +1.7; intervals include 0 with three seeds). Tabular Tutor curves settle in 1 or 2 of 3 runs at 5% and 3 of 3 at 20%, but the Tutor return did not improve (gain -2.5 and -0.8, intervals include 0). The DQN Tutor return improved in 3 of 3 runs (gain +2.7, not significant).

**Training time:** On the tested Windows environment, 100 training episodes took approximately 3.08 seconds for Q-learning, 3.03 seconds for SARSA, and 4.29 seconds for DQN. Execution times are hardware- and system-load-dependent and may vary across machines.

## 5. Output files (`outputs/phase2/person5_final/`)

| File | Content |
|---|---|
| `results.md` | Everything below in one readable report (give this to Person 6) |
| `comparison_table.csv` | Main table, one row per group |
| `summary_by_policy.csv` | One row per policy and profile |
| `episodes_multiagent.csv` | Every evaluated episode (15,300 rows: 17 policies x 900) |
| `per_seed_results.csv`, `multi_seed_summary.csv` | Training-seed results and intervals |
| `paired_comparisons.csv` | Bootstrap difference and McNemar test per pair and profile |
| `convergence_summary.csv`, `convergence_by_seed.csv`, `learning_gain*.csv`, `convergence_tolerance_sensitivity.csv` | Convergence analysis |
| `single_agent_summary.csv`, `single_agent_episodes.csv`, `single_vs_multi.csv` | Single-agent comparison |
| `training_time.csv` | Training cost per algorithm |
| `reproduction_check.csv` | 26 numbers compared with Person 4's `test_summary.csv` and Phase 1's `summary.csv`: all 26 match |
| `pass_rate_comparison.png`, `metrics_panel.png`, `pass_rate_by_profile.png`, `multi_seed_pass_rate.png`, `learning_curves.png`, `learning_gain.png`, `single_vs_multi.png` | Graphs |
| `run_manifest.json` | Command, seeds and policies used |

## 6. Rules the evaluation follows

- Every policy plays the same (profile, seed) cases; test seeds 1,000,000 to 1,000,299 never overlap training (below 100,000) or validation (from 2,000,000).
- Success means the same in both systems: the official final was passed (`passed` in the two-agent environment, `course_completed` in the single-agent one).
- Rewards of the single agent and the two agents are not compared (different reward definitions).
- Default and tuned policies are never mixed in one row.

## 7. Limits to state in the report

- Simulator only. Intervals describe simulated learners and, for multi-seed rows, three training seeds, which gives wide t intervals.
- Tuned policies exist for seed 1200 only; their rows have no seed interval.
- DQN was trained for 450 episodes, Q-learning and SARSA for 600 (`configs/joint_training_config.json`), so DQN is not an equal-budget comparison.
- Each agent was trained inside the joint loop with Person 4's settings; the Phase 1 single-agent policy is a fixed file, not retrained here.
- Times depend on the machine and on running two workers in parallel.
- Person 4's `plot_algorithm_comparison` can fail when a pass rate is exactly 100% or 0% for certain sample sizes (not used by this script, which clamps its error bars; recommended to Person 4 for fixing).

## 8. Requirement checklist

| Official requirement | Satisfied by |
|---|---|
| Extend the evaluation script to the multi-agent system | `scripts/evaluate_comparison.py` (reuses Person 3's evaluation engine) |
| Success rate | `comparison_table.csv` (`pass_rate*`), `pass_rate_comparison.png` |
| Average episode length | `mean_steps`, `mean_attempts`, `metrics_panel.png` |
| Average cumulative reward | `mean_assessor_return`, `mean_tutor_return`, `mean_joint_return` |
| Execution time | `mean_seconds_per_episode`, `training_time.csv` |
| Convergence analysis from learning curves | `convergence_*.csv`, `learning_gain*.csv`, `learning_curves.png`, `learning_gain.png` |
| Compare Q-learning, SARSA and baselines (tables, graphs) | `comparison_table.csv`, `results.md` sections 1 and 3, graphs |
| Several training seeds | `per_seed_results.csv`, `multi_seed_pass_rate.png` |
| Confidence intervals | Wilson, t across seeds, paired bootstrap, in every table |
| Multi-agent vs single-agent | `single_vs_multi.csv/.png`, paired tests in `paired_comparisons.csv` |
| Evaluation script, results, tables, graphs to Person 6 | `scripts/`, `outputs/phase2/person5_final/`, `results.md` |
| Run instructions to the whole team | Section 2 of this document |
| PDF: at least two evaluation methods with quantitative results and their significance | Outcome metrics (Method A) and convergence analysis (Method B), sections 3 and 4 |