# Person 4 - RL Engine and Main Policy Handoff

## Delivered

* Tabular Q-learning policy in `src/rl/` trained against Person 3's simulator.
* Configurable observable-signal reward through `RewardConfig`.
* Eligibility-safe application adapter: `recommend_next_activity()` never
  recommends an activity outside Person 2's canonical eligibility result.
* Policy artifact at `outputs/main_policy.json`, including the algorithm,
  reward configuration, action table, Q-values, and reproducibility metadata.
* Safe UI loader: `load_policy_safely()` returns `(policy, error)` so a missing,
  corrupt, or incompatible artifact does not crash the application.

## Train the main policy

```powershell
.\.venv\Scripts\python.exe scripts\train_rl_policy.py --episodes 3000 --seed 0
```

The command writes `outputs/main_policy.json`. The saved `training_metadata`
records the seed, episodes, profiles, Q-learning hyperparameters, reward
weights, states visited, average return, and final exploration rate.

For Person 5, preserve the same algorithm, episode count, seed, and all
hyperparameters. Change only the `--reward-*` arguments and choose a different
output path, for example:

```powershell
.\.venv\Scripts\python.exe scripts\train_rl_policy.py --episodes 3000 --seed 0 --reward-mastery-gain 12 --output outputs\alternative_experiment.json
```

The command for reproducing the published alternative policy appears in `PERSON_5_HANDOFF.md`.

## Use from Person 6's application

```python
from src.rl import load_policy_safely, recommend_next_activity

policy, error = load_policy_safely("outputs/main_policy.json")
if policy is None:
    # Display a recoverable message; do not select an activity from a bad model.
    raise RuntimeError(error)

recommendation = recommend_next_activity(
    learner_state,
    policy,
    goal_skill_ids=["conditionals"],  # optional learner-selected goal
)
```

`goal_skill_ids` is optional. When supplied, it prioritises currently eligible
activities that address those skills; prerequisites and the activity budget
still win over the preference. Do not pass free-text goals directly: map UI
choices to canonical skill IDs (`variables_types`, `conditionals`, `loops`).

## Scope boundaries

The current curriculum has lesson, practice, and final-assessment actions.
Passive lesson reviews do not update learner state, so they are intentionally
not RL actions. There is no separate advanced-challenge content type in the
provided content bank; adding one requires a new canonical content/action
definition from the curriculum owners before it can be trained safely.

Person 5 owns the alternative-policy artifact and baseline implementations.
Person 6 runs the held-out comparison and presents results; both should use
the same activity limit and success criteria.
