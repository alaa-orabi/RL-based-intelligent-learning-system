# Final comparison: RL policies vs baselines

Same 300 held-out simulated learners per profile (900 in total) for every policy (seeds 1,000,000-1,000,299, never used in training), activity limit 60 attempts, success = official final passed (>= 70%).

## Overall

| Policy | Profile | Goal completion | 95% CI | Mean final score | Activities to goal | Attempts to goal (/60) | Exit evals |
|---|---|---|---|---|---|---|---|
| Main RL (Q-learning) | all | **84.7%** | [82.2%, 86.9%] | 85.2% | 34.5 | 46.3 | 14 |
| Alternative RL (efficiency reward) | all | **77.3%** | [74.5%, 79.9%] | 81.6% | 28.7 | 31.7 | 0 |
| Rule-based baseline | all | **75.8%** | [72.9%, 78.5%] | 83.3% | 26.8 | 36.2 | 98 |
| Fixed-sequence baseline | all | **68.3%** | [65.2%, 71.3%] | 78.8% | 23.6 | 30.7 | 95 |

## By learner profile

| Policy | Profile | Goal completion | 95% CI | Mean final score | Activities to goal | Attempts to goal (/60) | Exit evals |
|---|---|---|---|---|---|---|---|
| Main RL (Q-learning) | beginner | 72.0% | [66.7%, 76.8%] | 80.1% | 40.6 | 52.7 | 10 |
| Main RL (Q-learning) | intermediate | 88.0% | [83.8%, 91.2%] | 86.9% | 35.6 | 48.5 | 2 |
| Main RL (Q-learning) | advanced | 94.0% | [90.7%, 96.2%] | 88.6% | 28.8 | 39.4 | 2 |
| Alternative RL (efficiency reward) | beginner | 60.3% | [54.7%, 65.7%] | 74.6% | 31.7 | 37.5 | 0 |
| Alternative RL (efficiency reward) | intermediate | 80.0% | [75.1%, 84.1%] | 83.1% | 30.3 | 32.5 | 0 |
| Alternative RL (efficiency reward) | advanced | 91.7% | [88.0%, 94.3%] | 87.2% | 25.5 | 27.1 | 0 |
| Rule-based baseline | beginner | 51.0% | [45.4%, 56.6%] | 78.8% | 37.1 | 51.7 | 96 |
| Rule-based baseline | intermediate | 84.3% | [79.8%, 88.0%] | 83.5% | 26.9 | 36.4 | 2 |
| Rule-based baseline | advanced | 92.0% | [88.4%, 94.6%] | 87.7% | 21.0 | 27.5 | 0 |
| Fixed-sequence baseline | beginner | 37.3% | [32.1%, 42.9%] | 68.4% | 30.2 | 40.6 | 90 |
| Fixed-sequence baseline | intermediate | 75.0% | [69.8%, 79.6%] | 80.3% | 22.9 | 29.7 | 5 |
| Fixed-sequence baseline | advanced | 92.7% | [89.1%, 95.1%] | 87.6% | 21.4 | 27.6 | 0 |

*Activities to goal* and *attempts to goal* are averaged over learners who reached the goal only. *Activities* are recommended lessons/exercises; *attempts* are budget units (each lesson and each practice question counts 1).
