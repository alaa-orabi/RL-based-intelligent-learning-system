# Person 4 Delivery: RL Techniques, Training and Interaction Log

All results come from a simulator, not real students.

## 1. Delivered Files

### Shared Training Script & Configuration (Whole Team)
- `scripts/train_multiagent.py` — single shared CLI script supporting `--mode all | train | tune | evaluate | log | plot` and `--algorithms q_learning sarsa dqn`
- `configs/joint_training_config.json` — shared configuration (seeds, splits, episodes, `carry_streak`, reward configs, default hyperparameters, and validation tuning grid)
- `src/multiagent/joint_training.py` — joint Q-learning, on-policy SARSA, Double DQN training, evaluation, convergence analysis, interaction logging, and plotting
- `src/multiagent/dqn.py` — pure-NumPy masked MLP Double DQN (`AssessorDQNPolicy`, `TutorDQNPolicy`, replay buffer, target network, Adam optimizer)
- `tests/test_person4_training.py` — 8 tests covering config, determinism, policy schemas, Q-learning vs SARSA updates, DQN save/load, interaction logs, privacy, and CLI smoke run

### Outputs (`outputs/phase2/person4/`)
- `policies/` — trained Assessor & Tutor policies for Q-learning, SARSA, and Double DQN across seeds `1200`, `21200`, `41200`, plus validation-tuned models for representative seed `1200`
- `tuning_policies/` — all 13 candidate policy pairs evaluated during validation tuning
- `learning_curves.csv` — per-episode joint curves (return, pass, attempts, repeats, epsilon, states, updates)
- `learning_curves_long.csv` — per-agent per-episode CSV compatible with `scripts/evaluate_multiagent.py --training-log`
- `learning_curves.png` — Assessor and Tutor episode return curves (seed mean + moving average)
- `convergence_summary.csv` — moving-average settlement analysis per algorithm, seed, and agent
- `tuning_results.csv` & `tuning_comparison.png` — validation hyperparameter tuning across 13 configurations
- `best_config.json` & `tuned_policies.json` — selected configurations per algorithm and overall best
- `training_config.json` & `training_runs.json` — resolved run configuration and artifact paths
- `interaction_log.jsonl` — 1,524 agent decision events across 24 episodes (no hidden information)
- `interaction_log_summary.json` — episode-level summary showing which agent decided what and when
- `test_episodes.csv`, `test_summary.csv`, `paired_comparisons.csv` — held-out test evaluation (900 cases per policy pair)
- `algorithm_comparison.png` — pass rate (95% Wilson CI), mean attempts, and repetition rate chart
- `delivery_manifest.json` — delivery map for Persons 1, 2, 5, 6 and the whole team

## 2. How to Reproduce

```powershell
python scripts\train_multiagent.py --mode all --workers 8
python -m pytest tests\test_person4_training.py -v
python -m pytest tests -q
```

Compatibility check with Person 3's evaluation script:

```powershell
python scripts\evaluate_multiagent.py --episodes 2 `
  --policy ql_joint=file:outputs/phase2/person4/policies/assessor_q_learning_default_1200.json,file:outputs/phase2/person4/policies/tutor_q_learning_default_1200.json `
  --policy sarsa_joint=file:outputs/phase2/person4/policies/assessor_sarsa_default_1200.json,file:outputs/phase2/person4/policies/tutor_sarsa_default_1200.json `
  --training-log outputs/phase2/person4/learning_curves_long.csv
```

## 3. Held-Out Test Results (900 cases: 300 seeds × 3 profiles, seeds `1,000,000–1,000,299`)

| Policy Pair | Official Pass Rate (95% Wilson CI) | Mean Attempts | Chosen Too Early | Forced at Budget | Exit Rate | Repetition Rate |
|---|---|---|---|---|---|---|
| `rule_baseline` | 81.7% (79.0%–84.1%) | 40.85 | 0.0% | 19.6% | 2.7% | 23.4% |
| `q_learning_default` | 79.1% (76.3%–81.6%) | 43.28 | 18.1% | 12.0% | 5.7% | 25.9% |
| `sarsa_default` | 79.3% (76.6%–81.9%) | 42.01 | 25.6% | 16.3% | 4.6% | 24.0% |
| `dqn_default` | 78.9% (76.1%–81.4%) | 37.68 | 41.9% | 15.8% | 2.1% | 18.7% |
| `q_learning_tuned` (`ql_high_decay`) | 80.7% (78.0%–83.1%) | 43.98 | 5.6% | 23.9% | 5.2% | 26.1% |
| `sarsa_tuned` (`sarsa_low_gamma`) | 82.6% (79.9%–84.9%) | 43.84 | 0.2% | 27.0% | 4.6% | 26.4% |
| `dqn_tuned` (`dqn_lr5e4`) | 81.2% (78.5%–83.6%) | 41.87 | 13.7% | 21.2% | 2.7% | 23.8% |

Source: `outputs/phase2/person4/test_summary.csv`.

## 4. Validation Tuning Winners (90 cases: 30 seeds × 3 profiles, seeds `2,000,000–2,000,029`)

| Algorithm | Best Config | Key Hyperparameters | Validation Pass Rate |
|---|---|---|---|
| `q_learning` | `ql_high_decay` | `lr=0.2, gamma=0.95, eps_start=0.6, eps_decay=0.985` | 86.7% (78/90) |
| `sarsa` | `sarsa_low_gamma` | `lr=0.15, gamma=0.95, eps_start=1.0, eps_decay=0.992` | 83.3% (75/90) |
| `dqn` | `dqn_lr5e4` | `lr=0.0005, gamma=0.98, eps_start=1.0, eps_decay=0.99` | 84.4% (76/90) |

Source: `outputs/phase2/person4/best_config.json` and `outputs/phase2/person4/tuning_results.csv`.

## 5. Interaction Log Summary

- Total events: `1,524` across `24` episodes (`774` Assessor, `750` Tutor)
- Decision breakdown: `817` forced (`learning_signal=false`, reward `0.0`), `707` voluntary
- Privacy check: `assert_no_hidden_information` passed on every logged event
- Source: `outputs/phase2/person4/interaction_log.jsonl` and `outputs/phase2/person4/interaction_log_summary.json`

## 6. Delivery Map

- **Person 1**: `outputs/phase2/person4/policies/`, `learning_curves.*`, `training_config.json`
- **Person 2**: `outputs/phase2/person4/policies/`, `learning_curves.*`, `interaction_log.jsonl`
- **Person 5**: `outputs/phase2/person4/policies/`, `learning_curves.*`, `test_episodes.csv`, `test_summary.csv`, `paired_comparisons.csv`
- **Person 6**: `outputs/phase2/person4/policies/`, `learning_curves.*`, `interaction_log.jsonl`, `algorithm_comparison.png`
- **Whole Team**: `scripts/train_multiagent.py`, `configs/joint_training_config.json`, `outputs/phase2/person4/training_config.json`
