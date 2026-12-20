# Hand-off: Person 3 (multi-agent environment) to Person 4 (joint training)

What you get: a two-agent environment around `LearningEnv` that gives each agent its own observation, action
mask, reward, `forced` flag and `learning_signal`, plus a joint loop that reproduces `run_episode` exactly.
What you do not get: any training. Full design and reasoning: `docs/phase2/MULTIAGENT_ENV.md`.

All results mentioned anywhere in this package come from a simulator, not from real students. Both frozen agents were
trained against fixed partners; joint training has not been done yet and is Person 4's job.

No number in this file is a result. Hyperparameters are read from code and saved policies, not retyped (section 4).
Test counts below come from `outputs/phase2/multiagent/pytest_new_tests.txt` and `pytest_before_packaging.txt`.

## 1. Files to copy (paths relative to `full_project`)

New code and tests:
- `src/multiagent/__init__.py`
- `src/multiagent/env.py`
- `src/multiagent/loop.py`
- `src/multiagent/metrics.py` (statistics used by the evaluation script)
- `tests/test_multiagent_env.py`

New scripts and their saved outputs:
- `scripts/run_multiagent_demo.py`
- `scripts/print_trainer_hyperparameters.py`
- `scripts/evaluate_multiagent.py` (evaluation of fixed Assessor/Tutor pairs; see section 2)
- `outputs/phase2/multiagent/interaction_log.jsonl`
- `outputs/phase2/multiagent/demo_summary.json`
- `outputs/phase2/multiagent/trainer_hyperparameters.json`

Docs (and one optional check script):
- `docs/phase2/MULTIAGENT_ENV.md`
- `docs/phase2/HANDOFF_PERSON3_TO_PERSON4.md`
- `scripts/_p3_sanity.py` (optional: loads the frozen policies and plays one episode)
- `scripts/check_p3_docs.py` (optional: runs the commands and code blocks of these two documents; output in
  `outputs/phase2/multiagent/docs_check.txt`)

No existing file was edited. The three outputs can be regenerated with the scripts, so copying them is optional.

## 2. How to run

```powershell
cd full_project
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python scripts\run_multiagent_demo.py
python scripts\print_trainer_hyperparameters.py
python scripts\evaluate_multiagent.py --episodes 3 --policy rule=rule,rule --policy learned=selected,learned --output-dir outputs\phase2\multiagent_eval_smoke
python -m pytest tests\test_multiagent_env.py -q
python -m pytest tests -q
```

`--episodes 3` is only a smoke test of the evaluation script. The full run uses the default `--episodes`; its
output folder `outputs/phase2/multiagent_eval/` is not part of this package (it was not run).

- The demo plays one episode per profile with `RuleAssessor` and `RuleTutor`, writes the JSON Lines log and
  `demo_summary.json`, and prints one line per episode. Success: every line ends with `'identical_row': True,
  'identical_trace': True`.
- The new test file should show `19 passed`. The full suite should end with `403 passed` (the 384 existing tests
  plus the 19 new ones) and no failures, errors or skips. That was my run on a Linux copy of the project, not yet
  on your Windows setup.

## 3. What you need to train both agents jointly

### 3.1 The environment

```python
from src.multiagent import MultiAgentEnv
env = MultiAgentEnv(carry_streak=True)          # see 3.4 for True versus False
views, info = env.reset(profile="beginner", seed=12, split="train")
result = env.step({"assessor": "CONTINUE", "tutor": views["tutor"].allowed_actions[0]})
```

`reset` needs an explicit `seed` and `split`. `step` takes `{"assessor": a}` for `TAKE_FINAL` and
`{"assessor": a, "tutor": t}` for `CONTINUE`. Anything else raises. Your policies, exploration and RNGs stay on
your side: the environment never calls a policy.

### 3.2 Where each quantity comes from

| Quantity | Assessor | Tutor |
|---|---|---|
| State (before) | `views["assessor"].observation`, or `outcome.observation` | `views["tutor"].observation`, or `outcome.observation` |
| Action mask | `views["assessor"].allowed_actions` | `views["tutor"].allowed_actions` |
| Acts when | every step | only if the Assessor chose `CONTINUE` (`views["tutor"].acts_if`) |
| Reward | `result.outcomes["assessor"].reward` | `result.outcomes["tutor"].reward` (key absent if it did not act) |
| Next state | `outcome.next_observation` | `outcome.next_observation` |
| Next mask | `outcome.next_allowed_actions` (`[]` when done) | same |
| Done | `outcome.done` or `result.done` | same |
| Forced | `outcome.forced` (`len(mask) == 1`) | same |
| Learning signal | `outcome.learning_signal` (= `not forced`) | same |

Forced decisions always have reward exactly 0.0 and `learning_signal` False. Do not update on them.
Also available: `result.terminated`, `result.truncated`, and `result.info` (`signals`, `repeat`,
`simulator_action`, `reason`, `termination_reason`). `info` never contains per-question data. The offline labels
(profile, seed, split) are in `env.episode_meta`; the profile is never agent-visible.

### 3.3 State keys

```python
outcome = result.outcomes["assessor"]        # or result.outcomes["tutor"] for the Tutor key
from src.agents.assessor import assessor_state_key
from src.agents.tutor import tutor_state_key
a_key = assessor_state_key(outcome.observation)                       # Assessor: one representation
t_key = tutor_state_key(outcome.observation, representation="rich")   # "baseline" | "uncertainty" | "rich"
```

The environment never writes a key, because the Tutor representation is chosen at training time
(`REPRESENTATIONS` in `src/agents/tutor_training.py`). Both functions accept the observations the environment
returns. `scripts/check_p3_docs.py` checks that all three Tutor representations work on them.

### 3.4 Streak: the one decision you must make

`confident_continues` is part of the Assessor state key (capped at 2).
- `carry_streak=False` (default): the Assessor always sees 0, exactly as `run_episode` does.
- `carry_streak=True`: the streak is carried between steps, exactly as `scripts/assessor_harness.py` trains.

The saved Assessor table `early_strict_1200.json` contains states with streak 1 and 2, so an Assessor trained in
the harness is not strictly evaluated by `run_episode`. I did not decide which the team wants (question 1 below).
Whichever you choose, use the same value for training and evaluation.

### 3.5 Per-step recipe (run by `scripts/check_p3_docs.py` with stand-in policies and all three representations)

The environment returns the raw ingredients. The Tutor transition must be closed one decision late, because the
existing Tutor trainer does not bootstrap when the Assessor takes the final at the next state
(`tutor_training.py` lines 338-346). The Assessor trainer bootstraps only when the next state has two actions
(`scripts/assessor_harness.py` lines 114-120).

```python
views, _ = env.reset(profile=profile, seed=seed, split="train")
pending, done = None, False
while not done:
    a_view, t_view = views["assessor"], views["tutor"]
    a_act = choose_assessor(a_view)                  # yours: epsilon-greedy over a_view.allowed_actions
    if pending is not None:                          # close the previous Tutor transition now
        bootstrap = (not pending.done) and a_act != "TAKE_FINAL" and bool(pending.next_allowed_actions)
        update_tutor(pending, bootstrap)             # yours: target = reward (+ discount * max next Q if bootstrap)
        pending = None
    actions = {"assessor": a_act}
    if a_act == "CONTINUE":
        actions["tutor"] = choose_tutor(t_view)      # yours
    result = env.step(actions)
    a = result.outcomes["assessor"]
    if a.learning_signal:                            # skip forced decisions
        update_assessor(a, bootstrap=len(a.next_allowed_actions) == 2)
    t = result.outcomes.get("tutor")
    if t is not None and t.learning_signal:
        pending = t
    if result.done and pending is not None:
        update_tutor(pending, False); pending = None
    views, done = result.views, result.done
```

Notes:
- Whether to skip the policy call on forced turns is yours to decide. `train_tutor` does skip it.
- When you want a row or a log, use `run_joint_episode` instead; it has the same call pattern as `run_episode`.
- `iter_transitions` and `finalize_tutor_transition` (design doc, section 4) are not written. Say so if you want them.

## 4. Hyperparameters used by the existing trainers

Do not retype them. Run `python scripts\print_trainer_hyperparameters.py`, which writes
`outputs/phase2/multiagent/trainer_hyperparameters.json` with three blocks:
- `tutor_and_shared_trainer`: from `shared_hyperparameters()` in `src/agents/tutor_training.py`, which reads the
  defaults of `train_q_learning` in `src/rl/training.py` (learning rate, discount, epsilon start, end and decay).
- `tutor_saved_policy`: the `training_metadata` of `baseline_1200.json`.
- `assessor_saved_policy`: the `training_metadata` of the policy chosen in `assessor_v2/selection.json`.

**The two existing trainers do not use the same values.** The Assessor harness has its own literals
(`scripts/assessor_harness.py` lines 120, 155 and 161), and they differ from the shared ones in the JSON above.
Decide which set joint training uses, and record it in the policy metadata.

## 5. Seed conventions

- `train`: seeds from 0 up to (not including) 100000. `train_tutor` also requires `seed + episodes <= 100000`.
- `test`: from 1,000,000. `validation`: from 2,000,000. `pilot`: from 3,000,000.
- `reset` rejects a seed outside the declared split, and seeds in `[100000, 1000000)` belong to no split.
- The upper bounds of test and validation (the next split's start) are my assumption: the existing code checks
  only lower bounds (question 3 in the design doc).
- The same (profile, seed) always gives the same episode, including on a reused environment object.

## 6. Interaction log format

`run_joint_episode(env, assessor, tutor, *, profile, seed, trace=callback)` calls `callback(event)` once per agent
decision, the Assessor first and then the Tutor. `write_interaction_log(rows, path)` writes JSON Lines. Every event
has the same 14 keys, with `null` where a field does not apply:

`agent, step, action, forced, reward, reward_kind, simulator_action, learning_signal, observation_hash, reason,
action_type, skill_id, repeat, state_key`

- `reason` is set for Assessor events only. `action_type`, `skill_id`, `repeat` and `state_key` are set for Tutor
  events only. `state_key` is copied from the Tutor policy's decision dict, so it is `null` for policies that do
  not return one (for example `RuleTutor`).
- The raw observation is not logged. An example is `outputs/phase2/multiagent/interaction_log.jsonl`.
- The two older example logs differ from each other, so this is a superset. Tell me if Person 2 or 5 need a
  different layout.

## 7. What is NOT done

- Joint training of the Assessor and the Tutor (yours). Both frozen agents were trained against fixed partners,
  and the Tutor policy's metadata says `joint_training: pending_person4`.
- SARSA. Nothing in the environment depends on the learning rule, but I wrote and ran no SARSA code.
- Tutor memory: it is always empty, as in `run_episode`.
- `iter_transitions` and `finalize_tutor_transition` (section 3.5 shows the logic by hand).
- Exploration, discounting and state keys inside the environment (by design, they are yours).
- Evaluation of jointly trained agents (Person 5) and any stress test with a non-default `DynamicsConfig`. The
  environment accepts `dynamics=...`, but I have not tested that on a stress configuration.
- All results come from a simulator, not real students. Nothing here says anything about real learners.
- The agents were trained against fixed partners; no joint training yet (Person 4's job).

## 8. Three questions Person 4 should ask me

1. Which streak behaviour should joint training use, `carry_streak=True` (as the Assessor harness trained) or
   `False` (as `run_episode` evaluates)? I defaulted to `False` so that behaviour is identical to `run_episode`.
2. Do you want me to write `iter_transitions` and `finalize_tutor_transition` (with the `train_tutor` bootstrap
   rule), or will your trainer close the Tutor transition itself as in section 3.5?
3. Which hyperparameter set is the baseline for joint runs, the shared Tutor one or the Assessor harness one, and
   do you need the Tutor to see anything extra (memory) that would have to go through the environment?
