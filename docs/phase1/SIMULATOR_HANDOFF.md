# Student Simulator and Training Episodes — Person 3 Handoff

**Package:** `src/simulator/`  **Trajectory/observation schema:** 1.0.0  **Built on contract:** v1.2.0
**Consumers:** Person 4 (RL engine), Person 5 (alternative policy + evaluation), Person 6 (final comparison).

No Person 1 / Person 2 file was modified. The simulator only calls `src.api` (plus `PREREQUISITES`
and ID constants from `src.common.constants`).

## 1. Quick start

```python
from src.simulator import LearningEnv

env = LearningEnv(profile="beginner", seed=0)
obs, info = env.reset(seed=123)            # reproduces exactly one learner
done = False
while not done:
    action = obs["eligible_actions"][0]    # replace with your policy
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
trajectory = env.get_trajectory()          # JSON-safe dict, agent-safe
```

* `reset(profile=None, seed=None, true_mastery_override=None, learner_id=None)`
  * Takes the diagnostic (`DIAG001`) automatically and returns the first observation.
  * `seed=None` uses `base_seed + episode_counter`; an explicit seed reproduces that exact learner.
* `step(action_id)` returns `(observation, reward, terminated, truncated, info)`.
  * **`reward` is always `0.0`.** The reward is owned by Person 4/5. Build it from `info["signals"]`.
  * Choosing an action that is not in `obs["eligible_actions"]` raises `InvalidActionError`.
* `env.action_ids`, `env.action_table` — fixed action space and public metadata (skill, difficulty, lesson link).
* `run_episode(env, policy, profile, seed)` — runs a full episode with `policy(observation) -> action_id`.

## 2. Action space

| Action ID | Meaning |
|---|---|
| `ACT-L-LES001` … `ACT-L-LES009` | complete a lesson (no questions, no mastery evidence — contract rule) |
| `ACT-E-EX001` … `ACT-E-EX012` | do an exercise: each mapped `PRAC` question is submitted as its own attempt |
| `ACT-P-PRAC001` … `ACT-P-PRAC018` | one practice question; only with `LearningEnv(include_question_actions=True)` |
| `FINAL001` | final assessment; official mode normally, `exit_evaluation` if the budget ended the learning |

Eligibility, prerequisites, retakes and the 60-attempt budget come from Person 2's
`get_eligible_activities()`. Completed lessons (passive "review") are removed from the action list.

## 3. Observation (agent-visible; whitelist of Person 2 state)

`learner_id, step_index, skills{skill: mastery_estimate, evidence_count, has_evidence, mastery_status},
knowledge_gaps[{skill_id, severity, reason}], diagnostic_skill_scores, completed_lessons,
completed_exercises, attempts_used, attempts_remaining, learning_status, last_result,
final_assessment (aggregate only, after the final), eligible_actions`

`mastery_estimate` is Person 2's Beta estimate, **not** hidden true mastery.
Never pass the raw `learner_state` to the agent: it stores per-question final results.

## 4. `info["signals"]` (ingredients for any reward)

`score` (None for lessons), `mastery_before`, `mastery_after`, `mastery_delta` (estimated, per skill),
`attempts_used_before/after`, `budget_cost`, `newly_completed`, `is_retake`.
The final result is in `info`/`last_result` (`passed`, `assessment_mode`) and in the trajectory `outcome`.

## 5. Stopping conditions

| `termination_reason` | When |
|---|---|
| `course_completed` | official `FINAL001` passed (>= 0.70) |
| `final_failed` | official `FINAL001` taken and not passed (final is single-attempt) |
| `exit_evaluation_completed` | learning budget (60) exhausted without final unlock; the single exit evaluation was taken |
| `no_eligible_actions` | no eligible action remains |
| `max_steps_reached` (`truncated=True`) | safety guard, default 120 steps |

Termination depends only on the learner state and the budget, never on hidden true mastery.

## 6. Trajectory files

`env.get_trajectory()` / `write_trajectory(...)`. Schema is documented at the top of
`src/simulator/trajectory.py`; `validate_trajectory()` enforces it. Per step:
`observation, action_id, action_type, attempts[], result, signals, next_observation, terminated, truncated, termination_reason`.
`metadata.profile_name` is offline bookkeeping — do not use it as a model input.
Samples: `data/simulator_samples/` (9 files + `manifest.json`).
`env.get_trajectory(include_hidden=True)` adds `hidden_debug` (true mastery) for Person 3's own debugging only.

## 7. Assumptions and unresolved team decisions

| ID | Item | What the code does now | Needs confirmation from |
|---|---|---|---|
| D1 | Action granularity | `ACT-E` runs its PRAC questions one by one (matches the contract's 27-attempt baseline); `ACT-P` optional | Person 4 |
| D2 | Final as action | `FINAL001` is an agent action when eligible (completion-based unlock, so rushing is possible) | Person 4 |
| D3 | Reward | simulator returns `0.0`; Person 4 applies configurable reward weights from `src/rl/config.py` | Person 4 / 5 |
| D4 | Observation contents | list in section 3 | Person 4 |
| D5 | Seeds | proposal: training seeds `0..99999`, held-out evaluation seeds `1_000_000+` | Person 5 / 6 |
| D6 | Person 6 demo (same diagnostic score, different gaps) | use `reset(true_mastery_override=...)`; no dedicated profile yet | Person 6 |
| A1 | Answer model | `P = guess + (1-guess-slip) * sigmoid(8*(mastery - required(difficulty)))`; required = 0.30/0.55/0.75, slip 0.05 | Team |
| A2 | Learning dynamics | true mastery grows after lessons (0.25) and practice (0.05) x learning_rate x (1 - mastery) | Team |
| A3 | Profile values | see `src/simulator/profiles.py` (beginner/intermediate/advanced), seed jitter std 0.05 | Team |

Inherited from Person 1/2 (unchanged): prerequisite map, `EX003 -> LES002`, 60-attempt budget, completion-based final unlock.

## 8. Verified behaviour (measured, not claimed)

At handoff (Linux, Python 3.13): full suite 207 passed = 152 existing + 55 simulator tests; `validate.py` reports `Valid: True`.
Re-run on your own machine with the commands below.

```powershell
.\.venv\Scripts\python.exe scripts\validate.py
.\.venv\Scripts\python.exe -m pytest tests/ -q
.\.venv\Scripts\python.exe -m pytest tests/test_simulator_profiles_student.py tests/test_simulator_env.py tests/test_simulator_integration.py -q
.\.venv\Scripts\python.exe scripts\run_sample_episode.py --profile beginner --seed 0 --policy heuristic
.\.venv\Scripts\python.exe scripts\generate_sample_trajectories.py
```

Throughput on the build machine (Linux, Python 3.13, random policy): about 70 ms per episode, ~590 steps/s, single process.

## 9. Known limitations

* The demo policies are not Person 5's baselines.
* Hidden dynamics (A1-A3) are modelling assumptions, not project rules.
* One learner per environment instance; run several instances for parallel rollouts.

## 10. Person 4 RL policy delivery

Person 4's implementation is available in `src/rl/` and `scripts/train_rl_policy.py`.
It trains tabular Q-learning using this simulator, accepts configurable reward
weights, and saves the main model to `outputs/main_policy.json`. Person 5 can
reuse `RewardConfig`, `train_q_learning`, and `QLearningPolicy` for training and
evaluation; Person 6 can load the saved policy and call
`recommend_next_activity(learner_state, policy)` for an eligibility-checked
recommendation. The application Home page also shows the current recommendation.

From the project root:

```powershell
.\.venv\Scripts\python.exe scripts\train_rl_policy.py --episodes 500 --seed 0 --output outputs\smoke_policy.json
.\.venv\Scripts\python.exe -m pytest tests\test_rl_policy.py -q
```
