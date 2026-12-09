# Person 5 - Alternative Policy, Baselines and Evaluation Handoff

**Consumer:** Person 6 (final comparison and application).

## Delivered

| Item | Location |
|---|---|
| Alternative RL policy (trained) | `outputs/alternative_policy.json` |
| Fixed-sequence baseline | `src/baselines/fixed_sequence.py` (`FixedSequencePolicy`) |
| Rule-based baseline | `src/baselines/rule_based.py` (`RuleBasedPolicy`) |
| Evaluation script (all 4 policies) | `scripts/evaluate_policies.py` |
| Tests | `tests/test_evaluation.py` |
| Saved results of the run below | `outputs/evaluation/` (`summary.csv`, `summary.json`, `episodes.csv`) |

All four policies share one interface: `policy(observation) -> action_id`.

## 1. Alternative policy

Trained with Person 4's script. **Only the reward weights differ** from the main
policy; algorithm (tabular Q-learning), simulator, episodes (3000), seed (0),
learning rate, discount, and exploration schedule are identical.

| Reward weight | Main | Alternative |
|---|---|---|
| `mastery_gain` | 10.0 | **4.0** |
| `final_pass` | 12.0 | **20.0** |
| `budget_cost` | 0.15 | **0.4** |
| `score`, `newly_completed`, `final_fail` | 0.1, 1.0, -6.0 | unchanged |

Intent ("efficiency-focused"): a higher price per used attempt and a higher
payoff for passing the final should push the policy to reach the final with
fewer learning attempts, at the possible cost of a lower pass rate.

Retrain command (Windows PowerShell, from the project root, `.venv` active):

```powershell
python scripts/train_rl_policy.py --episodes 3000 --seed 0 --reward-mastery-gain 4 --reward-final-pass 20 --reward-budget-cost 0.4 --output outputs/alternative_policy.json
```

## 2. Baselines (use only the agent-visible observation)

* **Fixed sequence:** every learner gets the same curriculum order
  (lesson -> its exercises -> next lesson ... -> final). It ignores mastery. If the
  next lesson is locked by a prerequisite, it repeats completed exercises in a
  fixed rotation until the lesson unlocks.
* **Rule-based:** (1) take the final when it is the only action, or when every skill
  has evidence and estimated mastery >= 0.70 and the final is available;
  (2) otherwise work on skills below 0.70 first, in curriculum order;
  (3) inside a skill prefer a new exercise, then a new lesson, then a repeated exercise.

## 3. Evaluation

Run from the project root with the `.venv` active:

```powershell
python scripts/evaluate_policies.py --episodes 300
```

* Same 300 learners per profile (beginner / intermediate / advanced) for every
  policy: seeds 1,000,000 to 1,000,299. Training used seeds 0 to 2999, so there is
  no overlap; the script refuses start seeds below 100,000.
* Takes about 3.5 minutes on a laptop. Use `--episodes 30` only as a quick smoke
  test; its confidence intervals are too wide for conclusions.
* **Success** = `course_completed` (official final passed, >= 0.70). Passing an
  exit evaluation (learning budget of 60 used up) is not course completion; those
  cases are counted separately in `exit evals`.
* Metrics: pass rate with a 95% Wilson interval, mean final score, mean learning
  attempts used (budget 60), number of exit evaluations, termination reasons.

### Results (300 learners per profile, seeds 1,000,000-1,000,299)

| Policy | Beginner | Intermediate | Advanced | **All** | Attempts (all) | Exit evals (all) |
|---|---|---|---|---|---|---|
| main_rl | 72.0% | 88.0% | 94.0% | **84.7%** [82, 87] | 46.6 | 14 |
| alternative_rl | 60.3% | 80.0% | 91.7% | **77.3%** [74, 80] | 32.2 | 0 |
| rule_based | 51.0% | 84.3% | 92.0% | **75.8%** [73, 78] | 39.2 | 98 |
| fixed_sequence | 37.3% | 75.0% | 92.7% | **68.3%** [65, 71] | 34.4 | 95 |

Pass-rate intervals in brackets are 95% Wilson intervals, in percent.

### How to read the results

* The main policy has the highest overall pass rate. Its advantage is largest for
  beginners (72% vs 51% for the best baseline); the intervals do not overlap.
* The alternative policy trades pass rate for efficiency: about 14 fewer learning
  attempts on average than the main policy (32.2 vs 46.6), and no learner exhausted
  the budget.
* The alternative and the rule-based baseline are **not clearly different** overall
  (77.3% vs 75.8%, overlapping intervals).
* For advanced learners all four policies are within about 3 points; there is
  little room for a smarter policy there.
* Beginners under the fixed sequence and the rule-based baseline often use up
  the 60-attempt budget before the final unlocks (90 and 96 of 300 learners ended in an
  exit evaluation).

## 4. Limitations (state these in the final report)

* All results come from Person 3's simulator and its assumptions (A1-A3), not
  from real students.
* One training seed (0) per RL policy. Different training seeds may change the
  numbers; this was not measured.
* The alternative reward was chosen once, not tuned; other reward settings were not
  compared.
* Only three learner profiles are evaluated.
* The main and the alternative policies are tabular Q-learning with a coarse state;
  the baselines are simple on purpose.

## 5. For Person 6

Use the same activity limit (60 attempts) and success criterion (official final
passed) when presenting the comparison. To load policies in the application:

```python
from src.rl import load_policy_safely
policy, error = load_policy_safely("outputs/alternative_policy.json")
```
