# Multi-agent environment (Person 3): design of `src/multiagent/env.py`

Status: **`env.py`, `loop.py` and the demo script are implemented** (section 15); `tests/test_multiagent_env.py` exists (section 11). Line references are to the
code as delivered (`TT` = `src/agents/tutor_training.py`, `A` = `src/agents/assessor.py`,
`T` = `src/agents/tutor.py`, `E` = `src/simulator/env.py`, `O` = `src/simulator/observation.py`).
No number below is a result. Reward weights are not repeated here; they are the code defaults of
`AssessorRewardConfig` (A:174-181) and `TutorRewardConfig` (T:17-24).

## 1. Purpose

Wrap one `LearningEnv` into a two-agent environment where each agent has its own observation, action mask,
reward, `forced` flag and `learning_signal`, and add a joint loop whose behaviour is **identical to
`run_episode` (TT:163-240)**. The wrapper adds no learning logic. It calls the frozen interfaces
`assessor/1` and `tutor/1` and the existing `assert_no_hidden_information`. No existing file is edited.

Out of scope: training (Person 4), new rewards, new state representations, any change to the agents.

## 2. Review of the proposed design (flaws found, and how this design fixes them)

| # | Finding | Evidence | Resolution in this design |
|---|---|---|---|
| F1 | **The Assessor streak is not carried by `run_episode`.** `state` is rebuilt with the default `confident_continues=0` (TT:177) and the policy is called on the raw observation (TT:183), so it always sees streak 0. `scripts/assessor_harness.py` does carry it (lines 99, 138, 142). The saved table `assessor_v2/policies/early_strict_1200.json` contains keys with streak 1 and 2 (checked by inspecting the key suffix), so the choice changes what a learned Assessor sees. | TT:177, 183, 209; harness 99-142; streak feature `min(2, streak)` at A:148 | Constructor flag `carry_streak`, **default `False` = identical to `run_episode`**. `True` = harness semantics. Open question Q1. |
| F2 | **The Tutor transition cannot be completed inside one `step()`.** `train_tutor` bootstraps the Tutor from the next state only if the *Assessor will not take the final there* (TT:341), which depends on the next Assessor decision. | TT:341-346 | `step()` returns the raw ingredients. The joint loop completes a Tutor transition one decision late (field `bootstrap_allowed`). Open question Q2. |
| F3 | **The Tutor must be *called* even when forced**, to keep `RandomTutor` identical: its `rng.choice` consumes randomness even on a one-element list (checked by `scripts/check_p3_docs.py`, output in `outputs/phase2/multiagent/docs_check.txt`). `run_episode` calls `choose` on every Tutor turn but calls the Assessor only when two actions exist (short-circuit at TT:183). | TT:183, 199; T:144-147 | The call pattern is part of the behaviour and is fixed in section 7. The env never calls a policy itself. |
| F4 | **`forced` must come from the mask, not from the policy.** In `run_episode` it comes from `decision["forced"]` (TT:151-154), which every shipped Tutor sets as `len(mask)==1`. An exploring trainer policy would not set it. | TT:151-154; T:108, 162 | The env computes `forced = len(allowed) == 1` for both agents. |
| F5 | **"Tutor only acts if the Assessor chose CONTINUE" must be a dependency, not a static flag.** The Tutor mask is computed from the same observation and does not depend on the Assessor's action. | T:50-58 | View field `acts_if`. Invariant checked at runtime: `CONTINUE` in the Assessor mask <=> the Tutor mask is non-empty. |
| F6 | **`info["attempts"]` leaks per-question data.** `LearningEnv.step` puts `submitted_answers` and `question_correct` into `info` (E:265, 391-394). `question_correct` is not in `FORBIDDEN_KEYS`, so the checker would not flag it. | O:22-37 | The wrapper's `info` holds `signals` and scalar fields only, never `attempts`. |
| F7 | **`tutor_reward` is not hidden-information checked** (T:86 has no check) and consumes `info["signals"]`. | T:86-98 | The wrapper runs `assert_no_hidden_information` on `signals` before computing the Tutor reward. |
| F8 | **The two example logs do not share one schema.** Tutor file: Assessor events have `reward_kind` but no `observation_hash` or `reason`; Tutor events have no `learning_signal`. Assessor file: has `observation_hash` and `reason`, no `reward_kind`. | the two `interaction_example.jsonl` files | One superset schema (section 9); fields a source lacks are `null`. Open question Q4. |
| F9 | **`state_key` cannot come from the env** (the representation is chosen at training time). In the Tutor log it comes from the policy's `decision` dict (TT:227). | TT:224-228 | The env never writes `state_key`. The joint loop copies it from the policy decision when present. |
| F10 | **Agents currently receive the raw observation**, not their own projection (TT:183, 199); projection happens inside each call. The `main` baseline (`MainPolicyTutor`, TT:81-114) reads the raw observation through `observation_state_key`; feeding it the `tutor/1` projection may change or break it. Checked later: `MainPolicyTutor` on the projected views gave results identical to `run_episode` (result line in `outputs/phase2/multiagent/docs_check.txt`). | TT:81-114 | Views carry the projection (what the task asks for). Section 11 requires an equivalence test per baseline before this is trusted. Open question Q6. |
| F11 | **Seeds.** `LearningEnv.reset(seed=None)` silently uses `base_seed + counter` (E:125-126), and nothing in `run_episode` checks a split. | E:108-130 | `reset` requires an explicit `seed` and a `split` and validates the range (section 8). |
| F13 | **`profile` is a forbidden key** (`FORBIDDEN_KEYS`, O:22-37): putting it in `info` made the hidden-information check fail during implementation. | O:22-37 | `info` carries `seed` and `split` only. The offline labels are available through the property `env.episode_meta` (not agent-visible). |
| F12 | `run_episode` hard-codes `60` for attempts (TT:236). | TT:236; `src/common/constants.py:48` | Use `MAX_LEARNING_ACTIVITY_ATTEMPTS` (same value today). |

Not a flaw: submitting both actions in one `step()` is correct, because in `run_episode` the Tutor decides from
the same observation as the Assessor, with no information arriving between the two decisions.

## 3. Turn order

```
reset(profile, seed, split)
   |  obs0 -> views: assessor{obs, allowed}, tutor{obs, allowed, acts_if = assessor==CONTINUE}
   v
 +--------------------------- loop while not done ------------------------------+
 | caller: a = assessor action     (policy NOT called if only one action allowed) |
 |   a == TAKE_FINAL                         a == CONTINUE                        |
 |        |                                      |                                |
 |        |                          caller: t = tutor action  (ALWAYS called,    |
 |        |                                       even if its mask has 1 action)  |
 |        v                                      v                                |
 |  sim.step(FINAL001)                     sim.step(t)                            |
 |        |                                      |                                |
 |  Assessor reward from (before, after)   Tutor reward from info["signals"]      |
 |  Tutor: did not act (None)              Assessor reward from (before, after)   |
 |                                         (computed AFTER the simulator step)    |
 |  terminated always                      terminated or truncated if limit hit   |
 +-------------------------------------------------------------------------------+
   v
 summary row == run_episode row
```

Exactly one simulator action is executed per `step()`. A `TAKE_FINAL` always ends the episode (E:479-487).

## 4. Signatures (as implemented in `env.py`/`loop.py`, except `iter_transitions` and `finalize_tutor_transition`, which are not written)

```python
# src/multiagent/env.py
SCHEMA = "multiagent/1"
ASSESSOR, TUTOR = "assessor", "tutor"
SPLITS = {"train": (0, 100_000), "test": (1_000_000, 2_000_000),
          "validation": (2_000_000, 3_000_000), "pilot": (3_000_000, None)}   # upper bounds: see Q3

@dataclass(frozen=True)
class AgentView:                      # what one agent may see before deciding
    observation: dict                 # assessor_observation(...) or tutor_observation(...)
    allowed_actions: list[str]        # assessor_actions(...) or tutor_actions(...)
    acts_if: dict | None              # tutor: {"agent": "assessor", "action": "CONTINUE"}; assessor: None

@dataclass(frozen=True)
class AgentOutcome:                   # one agent decision = one training transition (before bootstrap rule)
    agent: str; step: int
    action: str; forced: bool; learning_signal: bool; reward: float
    observation: dict; allowed_actions: list[str]              # before
    next_observation: dict; next_allowed_actions: list[str]    # after ([] when done)
    done: bool

@dataclass(frozen=True)
class StepResult:
    views: dict[str, AgentView]        # next decision point (empty masks when done)
    outcomes: dict[str, AgentOutcome]  # "assessor" always; "tutor" only if it acted
    terminated: bool; truncated: bool; done: bool
    info: dict                         # section 6

class MultiAgentEnv:
    def __init__(self, *, assessor_config: AssessorRewardConfig | None = None,
                 tutor_config: TutorRewardConfig | None = None,
                 carry_streak: bool = False, max_steps: int = DEFAULT_MAX_STEPS,   # config.py:31
                 dynamics: DynamicsConfig = DEFAULT_DYNAMICS,
                 record_trajectory: bool = False, check_hidden: bool = True) -> None: ...
    def reset(self, *, profile: str, seed: int, split: str) -> tuple[dict[str, AgentView], dict]: ...
    def step(self, actions: dict[str, str]) -> StepResult: ...
    @property
    def agents(self) -> tuple[str, str]: ...
    @property
    def episode_meta(self) -> dict: ...   # {"profile", "seed", "split"}: offline labels, never agent-visible

# src/multiagent/loop.py
def run_joint_episode(env, assessor, tutor, *, profile, seed, trace=None, split=None) -> dict:   # split defaults to split_for_seed(seed)
    """Same call pattern and same returned row as run_episode (TT:163-240)."""
def split_for_seed(seed: int) -> str: ...
def write_interaction_log(rows, path) -> Path: ...        # JSON Lines
# Designed but NOT written: iter_transitions, finalize_tutor_transition (see section 15). The row is built inside run_joint_episode.
def iter_transitions(result: StepResult) -> Iterator[AgentOutcome]: ...
def finalize_tutor_transition(tutor_outcome, next_assessor_action: str | None) -> dict:
    """Adds bootstrap_allowed = False when done, or when the next Assessor action is TAKE_FINAL."""
```

`step()` raises: `RuntimeError` before `reset` or after `done`; `KeyError` if `"assessor"` is missing;
`ValueError` if an action is outside its agent's mask; `ValueError` if `"tutor"` is given together with
`TAKE_FINAL`, or missing together with `CONTINUE` (Q7). A failed validation never reaches the simulator.
Only `include_question_actions=False` is supported (the Tutor `TABLE` is built that way, T:15).

## 5. Per-agent table

| | Assessor | Tutor |
|---|---|---|
| Observation | `assessor_observation(raw, confident_continues=streak, done)` (A:51). Streak is 0 unless `carry_streak`. | `tutor_observation(raw, memory=None)` (T:31). Memory is always `{}`, as in `run_episode`. |
| Mask | `assessor_actions` (A:112): `CONTINUE` if study is available, `TAKE_FINAL` if `FINAL001` is eligible. | `tutor_actions` (T:50): eligible minus final, then the shared `candidate_actions`. |
| Acts when | every step | only if the Assessor chose `CONTINUE` |
| Forced | `len(mask) == 1` | `len(mask) == 1` |
| Reward, voluntary | `TAKE_FINAL` or `CONTINUE`: `assessor_reward({before, action, after})` (A:213). For `CONTINUE`, `after` is built **after** the simulator step. Config: `AssessorRewardConfig`. | `tutor_reward({"forced": False, "signals": signals}, cfg)` (T:86). Config: `TutorRewardConfig`. |
| Reward, forced | 0.0 and `learning_signal=False` | 0.0 and `learning_signal=False` |
| Reward inputs | public states before and after; for `CONTINUE` it depends on the Tutor's activity through budget spent and evidence gained | `info["signals"]`: `mastery_delta`, `score`, `is_retake`, `newly_completed`, `prior_visits`, `budget_cost` |
| Hidden-info check | `assessor_observation`, `public_state`, `assessor_reward` (A:53, 89, 214) | `tutor_observation` in and out (T:32, 44), plus the wrapper's check on `signals` (F7) |

The Assessor's `forced` depends on the Assessor mask alone (TT:182, 211), whether or not the Tutor is forced,
and the reverse.

## 6. What `info` contains

Simulator `termination_reason`, `signals` (after the hidden-information check), `repeat` (the `run_episode`
definition, TT:205-206), `simulator_action`, `step` (the pre-step `step_index`), `seed`, `split`, and
the Assessor `reason` (`decision_reason(state)` when forced, else `"policy_choice"`). **Never** `attempts`,
`submitted_answers`, `question_correct`, or `debug_true_mastery()`.

## 7. Joint loop call pattern (copied from `run_episode`)

1. Build views. If the Assessor mask is empty: `RuntimeError("An active learner has no Assessor action")`.
2. Assessor: `forced_a = len(mask) == 1`. Call the Assessor policy **only** if both actions are allowed.
3. If `CONTINUE`: call the Tutor through the existing `choose(tutor, observation)` (TT:144) **always**, forced or
   not. `choose` raises if the mask is empty (TT:148) or the action is outside it (TT:157), as today.
4. `env.step({...})`; collect outcomes; call `trace` with the Assessor event first, then the Tutor event.

Exploration (epsilon-greedy and so on) belongs to a wrapper policy passed to `run_joint_episode`. Whether a trainer
skips the Tutor policy on forced turns (`train_tutor` does, TT:323-326) is the trainer's choice; it changes RNG use
but not the environment.

## 8. Seeds

| Split | Seeds | Source of the rule |
|---|---|---|
| train | `0 <= seed < 100000` (`train_tutor` also requires `seed + episodes <= 100000`, TT:290) | task rule 4 |
| test | from 1,000,000 | task rule 4; `seeds_from` (TT:65-68) already requires `>= 1,000,000` |
| validation | from 2,000,000 | task rule 4 |
| pilot | from 3,000,000 | task rule 4; `PILOT_START` (TT:46) |

`reset` requires an explicit `seed` and `split` and raises `ValueError` if the seed is outside the split.
Seeds in `[100000, 1000000)` are rejected. The upper bounds are my reading (the next split's start), because
existing code checks only lower bounds: Q3. Profiles come from `PROFILE_NAMES`.

## 9. Interaction log

One JSON object per agent decision (`multiagent-log/1`, a superset of both example files). `null` where a source
does not have the field.

| Field | Assessor event | Tutor event |
|---|---|---|
| `agent`, `step`, `action`, `forced`, `reward`, `reward_kind`, `learning_signal`, `simulator_action` | yes | yes |
| `observation_hash` | hash of `public_state` (A:169) | `observation_hash(obs)` (TT:71) |
| `reason` | `decision_reason` / `"policy_choice"` / `"exploration"` (set by the trainer) | `null` |
| `action_type`, `skill_id`, `repeat` | `null` | yes |
| `state_key` | `null` | from the policy's decision dict if present, else `null` |

`reward_kind` is `"assessor_reward"` or `"tutor_reward"`. `learning_signal` is `not forced`. The raw
`observation` is **not** written (the shipped demo in `tutor_harness.py` strips it too).

## 10. Reproducing every number `run_episode` computes

| `run_episode` field (TT line) | Reproduced from |
|---|---|
| `profile`, `seed` (172) | arguments of `reset` |
| `steps` (193, 219) | number of `step()` calls |
| `assessor_decisions` (192, 213) | number of `step()` calls (forced ones included) |
| `tutor_decisions` (214) | steps where a Tutor outcome exists |
| `forced`, `voluntary` (215-216) | Tutor outcomes by `forced` |
| `repeats` (217) | `info["repeat"]` per Tutor step |
| `tutor_return` (218) | sum of Tutor `reward` |
| `truncated` (230) | `truncated` of the last `step()` |
| `official`, `passed`, `exit` (231-235) | `final_assessment` (`mode`, `passed`) in the last Assessor `next_observation` (A:64-68) |
| `attempts` (236) | `MAX_LEARNING_ACTIVITY_ATTEMPTS - attempts_remaining` in the last observation |
| `mastery_gain` (237-239) | `mastery_estimate` per skill in the first (from `reset`) and last observation |
| trace events (195-228) | outcomes plus `info`; same order and values, minus the added fields |

Nothing `run_episode` computes is missing from `step()`. One known difference with `carry_streak=False`: the
`confident_continues` field of the Assessor's *returned next observation* is 0, while `run_episode`'s internal
`after` holds `next_streak(...)` (TT:209). `assessor_reward` does not read that field, so the reward is unchanged.

## 11. Test plan (implemented in `tests/test_multiagent_env.py`; the joint episode function there is `run_joint_episode`)

1. **Row identity:** for every profile and several test seeds, `run_joint_episode` equals `run_episode` on the whole
   row, for Tutors `learned`, `rule`, `first`, `random` (fresh per case), `main`, and Assessors `RuleAssessor`
   and a learned table. This also settles F10.
2. **Trace identity:** event-for-event equality with `run_episode`'s `trace`, ignoring the added fields.
3. **Forced:** every forced outcome has reward exactly 0.0 and `learning_signal` False, for both agents.
4. **Mask invariants:** `CONTINUE` allowed <=> Tutor mask non-empty; invalid actions raise before the simulator.
5. **Hidden information:** `assert_no_hidden_information` on every view, outcome, log event and `info`; `info`
   has no `attempts`.
6. **Seeds:** each split accepts its range and rejects the others; `seed=None` is rejected.
7. **Streak:** `carry_streak=False` gives streak 0 in every Assessor view; `True` matches the harness.
8. The existing suite still passes (`python -m pytest tests -q`).

## 12. Usage example (10 lines)

```python
from src.agents.assessor import RuleAssessor
from src.agents.tutor_training import build_tutor
from src.multiagent.env import MultiAgentEnv
from src.multiagent.loop import run_joint_episode

env = MultiAgentEnv()
tutor = build_tutor("learned", "outputs/phase2/tutor/policies/baseline_1200.json")
rows = [run_joint_episode(env, RuleAssessor(), tutor, profile=p, seed=1_000_000, split="test")
        for p in ("beginner", "intermediate")]
views, info = env.reset(profile="beginner", seed=1_000_001, split="test")
print(views["assessor"].allowed_actions, views["tutor"].acts_if, rows[0]["passed"])
```

## 13. Limits

- The Assessor and the Tutor were each trained against a **fixed** partner (`joint_training="pending_person4"`,
  TT:358). Nothing produced through this environment is a joint training result until Person 4 trains both.
- Behaviour identity is with `run_episode`, not with `scripts/assessor_harness.py` (F1).
- The Tutor has no memory (always `{}`), as in `run_episode`.
- All results come from a simulator, not real students; no claim about real learners.
- The environment contains no exploration, discounting or state keys; those belong to the trainer.

## 14. Open questions for the team

1. **Streak (F1):** should joint training use `carry_streak=False` (identical to `run_episode`) or `True`
   (identical to the Assessor harness)? Which one produced the frozen Assessor results? I have not checked.
2. **Tutor bootstrap (F2):** keep the `train_tutor` rule (no bootstrap if the next Assessor action is
   `TAKE_FINAL`, TT:341), or bootstrap from the next Tutor mask regardless? Person 4 decides.
3. **Seed upper bounds (section 8):** is test `[1e6, 2e6)` and validation `[2e6, 3e6)`, with `[1e5, 1e6)` unused?
4. **Log schema (F8):** is the superset in section 9 acceptable to Person 2 and Person 5?
5. **Tutor memory:** will Person 4 add Tutor-owned memory? If so, who stores it, the env or the agent?
6. **Observation fed to baselines (F10):** if `main` fails on the projection, do we give it the raw observation
   or drop it from joint runs?
7. **Strictness:** error when `"tutor"` is given with `TAKE_FINAL` (proposed), or ignore it? Should the env
   auto-fill a forced Tutor action?
8. **`info` scope (F6):** agree that per-question correctness is never exposed through the wrapper, even though a
   real learner would see practice feedback?
9. **Truncation:** when the simulator truncates at the step limit, both agents are `done`; is any special reward
   wanted? (None today.)

## 15. Implementation status (`src/multiagent/env.py`)

Implemented as designed: `AgentView`, `AgentOutcome`, `StepResult`, `MultiAgentEnv` with `reset`, `step`,
`agents`, `episode_meta`; `carry_streak` defaults to `False`; masks, forced handling, hidden-information
checks, split validation and the invariant `CONTINUE allowed <=> Tutor mask non-empty` are in. Also implemented: `src/multiagent/loop.py` with
`run_joint_episode(env, assessor, tutor, *, profile, seed, trace=None, split=None)` (same row and call pattern as
`run_episode`; `split` defaults to the split of the seed), `write_interaction_log(rows, path)` and `split_for_seed`;
and `scripts/run_multiagent_demo.py`, which writes `outputs/phase2/multiagent/interaction_log.jsonl` and
`demo_summary.json`, including an identical-to-`run_episode` flag per episode. Trace events always carry the
fields of section 9 (`LOG_FIELDS`), with `null` where a field does not apply. Still **not** written:
`iter_transitions` and `finalize_tutor_transition` (section 4), so the Tutor
bootstrap question (Q2) is still open.

Also added after the first version: `src/multiagent/metrics.py`, `scripts/evaluate_multiagent.py` (outcome metrics, paired
comparison, learning-curve convergence; its own smoke test is in `tests/test_multiagent_env.py`) and
`scripts/check_p3_docs.py`. Test counts and the number of equivalence comparisons are in
`outputs/phase2/multiagent/pytest_new_tests.txt`, `pytest_before_packaging.txt` and `equivalence_count.txt`.
All results come from a simulator, not real students; the agents were trained against fixed partners, and joint
training is Person 4's job.
