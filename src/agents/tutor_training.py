"""Tutor training and evaluation with the Assessor fixed (Person 2, final stage).

The Tutor learns a tabular Q table over `tutor_state_key` while the rule Assessor from
`src/agents/assessor.py` decides when the final assessment is taken. The update rule and the
epsilon schedule are the ones `src/rl/training.py` uses: they are read from that module's
signature at import time (`shared_hyperparameters`), never re-typed here.

Scope and honesty:
* Training uses a FIXED Assessor. Joint training with Person 4's trainer is still pending, so
  nothing here is a joint multi-agent result.
* Forced Tutor decisions (one action survives the authoritative mask) pay reward 0 and produce
  NO Q update. The mask, not the learned table, made those decisions.
* Every policy is scored on identical (profile, seed) cases, and the reward used for the
  reported episode return is always the shared `TutorRewardConfig`, whatever weights a policy
  was trained with.
"""
from __future__ import annotations

import inspect
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from src.agents.assessor import (
    CONTINUE, TAKE_FINAL, AssessorRewardConfig, RuleAssessor, assessor_actions,
    assessor_observation, assessor_reward, next_streak,
)
from src.agents.tutor import (
    TABLE, FirstEligibleTutor, RandomTutor, RuleTutor, TutorPolicy, TutorRewardConfig,
    tutor_actions, tutor_reward, tutor_state_key,
)
from src.common.constants import SKILL_IDS
from src.rl.adaptive import preference_priority
from src.rl.policy import QLearningPolicy, _tie_break_priority, observation_state_key
from src.rl.training import train_q_learning
from src.simulator import LearningEnv, PROFILE_NAMES
from src.simulator.config import FINAL_ACTION_ID

# ---------------------------------------------------------------- declared protocol constants
REPRESENTATIONS = ("baseline", "uncertainty", "rich")
RICHER = REPRESENTATIONS[1:]
TRAINING_SEEDS = (1200, 21200, 41200)
PILOT_START, PILOT_CASES = 3_000_000, 10        # pilot gate: disjoint from training, validation, test
VALIDATION_START, VALIDATION_CASES = 2_000_000, 30
TEST_START, TEST_CASES = 1_000_000, 300
DEFAULT_EPISODES = 2500
BASELINES = ("rule", "first", "random", "main")

_HYPERPARAMETER_NAMES = ("learning_rate", "discount_factor", "epsilon_start", "epsilon_end", "epsilon_decay")


def shared_hyperparameters() -> dict:
    """The tabular update and epsilon schedule declared by src/rl/training.py."""
    signature = inspect.signature(train_q_learning).parameters
    return {name: signature[name].default for name in _HYPERPARAMETER_NAMES}


def cases(seeds, profiles=PROFILE_NAMES):
    return [(profile, seed) for seed in seeds for profile in profiles]


def seeds_from(start, count):
    if start < 1_000_000 or count < 1:
        raise ValueError("Held-out case seeds must be >= 1,000,000")
    return range(start, start + count)


def observation_hash(obs: dict) -> str:
    """Stable hash of the public Tutor observation, for de-duplicating logged decisions."""
    from hashlib import sha256
    from src.agents.tutor import tutor_observation
    payload = json.dumps(tutor_observation(obs), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode()).hexdigest()


# ---------------------------------------------------------------- Tutor baselines

class MainPolicyTutor:
    """The supplied v1.3 main Q-policy used as a Tutor: greedy over the Tutor mask.

    The main policy can select FINAL001, so it is wrapped: the Tutor mask is applied first and
    the learned values are read through the main policy's own state key. This is a baseline, not
    the deployed Tutor.
    """

    representation = "main_policy"

    def __init__(self, policy: QLearningPolicy | None = None):
        self.policy = policy if policy is not None else QLearningPolicy.load()

    def choose(self, obs: dict) -> dict:
        acts = tutor_actions(obs)
        if not acts:
            return {"action": None, "forced": False, "mask_reason": "no_eligible_learning_action"}
        if len(acts) == 1:
            return {"action": acts[0], "forced": True,
                    "mask_reason": "only_one_action_survives_authoritative_mask"}
        key = observation_state_key(obs, self.policy.action_table, self.policy.feature_mode)
        row = self.policy.q_values.get(key, {})
        chosen = max(acts, key=lambda a: (row.get(a, 0.0),
                                          preference_priority(obs, TABLE[a]),
                                          _tie_break_priority(a, obs, TABLE)))
        return {"action": chosen, "forced": False, "mask_reason": None,
                "q_value": row.get(chosen, 0.0), "state_key": key}

    def __call__(self, obs: dict):
        return self.choose(obs)["action"]


_POLICY_CACHE: dict = {}


def build_tutor(kind: str, path=None):
    """Build a Tutor by kind: learned table or one of the four baselines.

    Stateless policies are cached per process so a parallel evaluation does not re-read the
    same JSON table for every chunk. RandomTutor is built per case (see `run_cases`) so its
    draws never depend on how the cases were chunked across workers.
    """
    key = (kind, str(path) if path is not None else None)
    if key in _POLICY_CACHE:
        return _POLICY_CACHE[key]
    if kind == "learned":
        if path is None:
            raise ValueError("A learned Tutor needs a policy path")
        policy = TutorPolicy.load(path)
    elif kind == "rule":
        policy = RuleTutor()
    elif kind == "first":
        policy = FirstEligibleTutor()
    elif kind == "random":
        policy = RandomTutor(seed=0)
    elif kind == "main":
        policy = MainPolicyTutor()
    else:
        raise ValueError(f"Unknown Tutor kind: {kind}")
    _POLICY_CACHE[key] = policy
    return policy


def choose(tutor, obs: dict) -> tuple:
    """Return (action, forced, decision) for one Tutor decision under the authoritative mask."""
    acts = tutor_actions(obs)
    if not acts:
        raise RuntimeError("The Tutor has no eligible learning action; the Assessor should have taken the final")
    if hasattr(tutor, "choose"):
        decision = dict(tutor.choose(obs))
        forced = bool(decision.get("forced", len(acts) == 1))
    else:
        decision = {"action": tutor(obs), "forced": len(acts) == 1}
        forced = len(acts) == 1
    action = decision["action"]
    if action not in acts:
        raise ValueError(f"Tutor selected {action!r}, which is outside the authoritative mask")
    return action, forced, decision


# ---------------------------------------------------------------- one episode

def run_episode(env, tutor, assessor=None, *, profile="beginner", seed=0,
                reward_config: TutorRewardConfig | None = None, assessor_config=None,
                trace=None):
    """Play one episode: the fixed Assessor owns timing, the Tutor owns the learning activity."""
    cfg = reward_config or TutorRewardConfig()
    acfg = assessor_config or AssessorRewardConfig()
    assessor = assessor if assessor is not None else RuleAssessor()
    observation, _ = env.reset(profile=profile, seed=seed)
    initial = observation
    row = dict(profile=profile, seed=seed, official=0, passed=0, exit=0, truncated=0,
               steps=0, assessor_decisions=0, tutor_decisions=0, voluntary=0, forced=0,
               repeats=0, tutor_return=0.0, mastery_gain=0.0, attempts=0)
    done = False
    while not done:
        state = assessor_observation(observation)
        allowed = assessor_actions(state)
        if not allowed:
            raise RuntimeError("An active learner has no Assessor action")
        step = int(observation["step_index"])
        forced_assessor = len(allowed) == 1
        takes_final = TAKE_FINAL in allowed and (forced_assessor or assessor(observation) == TAKE_FINAL)
        if takes_final:
            before = state
            observation, _, terminated, truncated, _ = env.step(FINAL_ACTION_ID)
            after = assessor_observation(observation,
                                         confident_continues=next_streak(before, TAKE_FINAL),
                                         done=terminated or truncated)
            reward = 0.0 if forced_assessor else assessor_reward(
                dict(observation=before, action=TAKE_FINAL, next_observation=after), acfg)
            row["assessor_decisions"] += 1
            row["steps"] += 1
            if trace is not None:
                trace(dict(agent="assessor", step=step, action=TAKE_FINAL, forced=forced_assessor,
                           reward=reward, reward_kind="assessor_reward",
                           simulator_action=FINAL_ACTION_ID, learning_signal=not forced_assessor))
        else:
            action, forced, decision = choose(tutor, observation)
            decision_observation = observation
            completed_lessons_before = set(observation["completed_lessons"])
            meta = TABLE[action]
            observation, _, terminated, truncated, info = env.step(action)
            signals = info["signals"]
            repeat = bool(signals.get("is_retake")) or int(signals.get("prior_visits", 0)) > 0 or (
                meta["action_type"] == "lesson" and meta["content_id"] in completed_lessons_before)
            reward = 0.0 if forced else tutor_reward({"forced": False, "signals": signals}, cfg)
            after = assessor_observation(
                observation, confident_continues=next_streak(state, CONTINUE),
                done=terminated or truncated)
            assessor_step_reward = 0.0 if forced_assessor else assessor_reward(
                dict(observation=state, action=CONTINUE, next_observation=after), acfg)
            row["assessor_decisions"] += 1
            row["tutor_decisions"] += 1
            row["forced"] += int(forced)
            row["voluntary"] += int(not forced)
            row["repeats"] += int(repeat)
            row["tutor_return"] += reward
            row["steps"] += 1
            if trace is not None:
                trace(dict(agent="assessor", step=step, action=CONTINUE, forced=forced_assessor,
                           reward=assessor_step_reward, reward_kind="assessor_reward",
                           simulator_action=action, learning_signal=not forced_assessor))
                trace(dict(agent="tutor", step=step, action=action, forced=forced, reward=reward,
                           reward_kind="tutor_reward", action_type=meta["action_type"],
                           skill_id=meta["skill_id"], repeat=bool(repeat),
                           state_key=decision.get("state_key"), observation=decision_observation,
                           observation_hash=observation_hash(decision_observation)))
        done = terminated or truncated
        row["truncated"] = int(truncated)
    final = observation.get("final_assessment")
    if final:
        row["official"] = int(final["mode"] == "official_final")
        row["passed"] = int(final["mode"] == "official_final" and bool(final["passed"]))
        row["exit"] = int(final["mode"] == "exit_evaluation")
    row["attempts"] = 60 - int(observation["attempts_remaining"])
    row["mastery_gain"] = 100.0 * mean(
        float(observation["skills"][sid]["mastery_estimate"]) - float(initial["skills"][sid]["mastery_estimate"])
        for sid in SKILL_IDS)
    return row


_NUMERIC = ("official", "exit", "truncated", "passed", "attempts", "mastery_gain", "repeats",
            "tutor_return", "voluntary", "forced", "steps", "tutor_decisions")


def _number(row, field):
    """Episode rows arrive as dicts in memory and as CSV strings when read back from disk."""
    value = row.get(field, 0)
    if isinstance(value, str):
        return float(value) if value not in ("", "None") else 0.0
    return float(value)


def episode_metrics(rows) -> dict:
    """Aggregate episode rows. Pass rate is over all episodes; repetition over Tutor decisions."""
    if not rows:
        raise ValueError("No episodes to summarise")
    official = sum(_number(r, "official") for r in rows)
    tutor_decisions = sum(_number(r, "tutor_decisions") for r in rows)
    return dict(
        n=len(rows), official=official, exit=sum(_number(r, "exit") for r in rows),
        truncated=sum(_number(r, "truncated") for r in rows),
        pass_rate=mean(_number(r, "passed") for r in rows),
        attempts=mean(_number(r, "attempts") for r in rows),
        mastery_gain=mean(_number(r, "mastery_gain") for r in rows),
        repetition_rate=(sum(_number(r, "repeats") for r in rows) / tutor_decisions) if tutor_decisions else None,
        tutor_return=mean(_number(r, "tutor_return") for r in rows),
        voluntary=mean(_number(r, "voluntary") for r in rows),
        forced=mean(_number(r, "forced") for r in rows),
        steps=mean(_number(r, "steps") for r in rows),
    )


# ---------------------------------------------------------------- training

def _assessor_takes_final(observation, assessor) -> bool:
    allowed = assessor_actions(assessor_observation(observation))
    if not allowed:
        return True
    return TAKE_FINAL in allowed and (len(allowed) == 1 or assessor(observation) == TAKE_FINAL)


def train_tutor(episodes: int = DEFAULT_EPISODES, seed: int = 1200, representation: str = "baseline",
                reward_config: TutorRewardConfig | None = None, assessor=None,
                hyperparameters: dict | None = None) -> tuple:
    """Train one Tutor fit against the fixed Assessor. Deterministic given the seed."""
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    if not 0 <= seed < 100_000 or seed + episodes > 100_000:
        raise ValueError("Training seeds must lie in [0, 100000).")
    if representation not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation: {representation}")
    hp = shared_hyperparameters()
    if hyperparameters:
        unknown = set(hyperparameters) - set(hp)
        if unknown:
            raise ValueError(f"Unknown hyperparameters: {sorted(unknown)}")
        hp.update(hyperparameters)
    cfg = reward_config or TutorRewardConfig()
    assessor = assessor if assessor is not None else RuleAssessor()
    env = LearningEnv(seed=seed, record_trajectory=False)
    q_values: dict = {}
    rng = random.Random(seed)
    epsilon = float(hp["epsilon_start"])
    episode_returns, curve = [], []
    voluntary = forced = updates = 0
    for index in range(episodes):
        profile = PROFILE_NAMES[index % len(PROFILE_NAMES)]
        observation, _ = env.reset(profile=profile, seed=seed + index)
        done = False
        total = 0.0
        while not done:
            if _assessor_takes_final(observation, assessor):
                observation, _, terminated, truncated, _ = env.step(FINAL_ACTION_ID)
                done = terminated or truncated
                continue
            acts = tutor_actions(observation)
            if not acts:
                raise RuntimeError("The Tutor has no eligible learning action; the Assessor should have taken the final")
            key = tutor_state_key(observation, representation)
            row = q_values.setdefault(key, {})
            if len(acts) == 1:
                # Forced: reward 0, no Q update. The mask made this decision.
                action, forced_now = acts[0], True
                forced += 1
            else:
                forced_now = False
                voluntary += 1
                if rng.random() < epsilon:
                    action = rng.choice(acts)
                else:
                    best = max(row.get(candidate, 0.0) for candidate in acts)
                    action = rng.choice([c for c in acts if row.get(c, 0.0) == best])
            next_observation, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if not forced_now:
                reward = tutor_reward({"forced": False, "signals": info["signals"]}, cfg)
                total += reward
                future = 0.0
                if not done and not _assessor_takes_final(next_observation, assessor):
                    following = tutor_actions(next_observation)
                    if following:
                        next_row = q_values.get(tutor_state_key(next_observation, representation), {})
                        future = max(next_row.get(candidate, 0.0) for candidate in following)
                target = reward if done else reward + float(hp["discount_factor"]) * future
                previous = row.get(action, 0.0)
                row[action] = previous + float(hp["learning_rate"]) * (target - previous)
                updates += 1
            observation = next_observation
        episode_returns.append(total)
        curve.append(dict(episode=index + 1, profile=profile, return_=total, epsilon=epsilon,
                          states=len(q_values)))
        epsilon = max(float(hp["epsilon_end"]), epsilon * float(hp["epsilon_decay"]))
    policy = TutorPolicy(q_values, cfg, training_metadata=dict(
        algorithm="tabular_q_learning", agent="tutor", representation=representation,
        seed=seed, episodes=episodes, profiles=list(PROFILE_NAMES),
        assessor="fixed_rule_assessor", joint_training="pending_person4",
        **{k: float(v) for k, v in hp.items()}), representation=representation)
    metrics = dict(episodes=episodes, states=len(q_values), rows=sum(len(r) for r in q_values.values()),
                   mean_return=mean(episode_returns), final_epsilon=epsilon,
                   voluntary=voluntary, forced=forced, q_updates=updates,
                   hyperparameters={k: float(v) for k, v in hp.items()})
    return policy, metrics, curve


def table_stats(policy: TutorPolicy) -> dict:
    """State growth and sparsity of one learned table."""
    rows = list(policy.q_values.values())
    tried = sum(len(r) for r in rows)
    all_actions = {a for r in rows for a in r}
    return dict(states=len(rows), rows=tried,
                actions_seen=len(all_actions),
                mean_tried_per_row=(tried / len(rows)) if rows else 0.0,
                negative_rows=sum(1 for r in rows if any(v < 0 for v in r.values())),
                empty_rows=sum(1 for r in rows if not r))


# ---------------------------------------------------------------- evaluation

def run_cases(kind: str, path, case_list, trace=None) -> list:
    env = LearningEnv(record_trajectory=False)
    rows = []
    for profile, seed in case_list:
        tutor = build_tutor(kind, path) if kind != "random" else RandomTutor(seed=seed)
        rows.append(run_episode(env, tutor, RuleAssessor(), profile=profile, seed=seed, trace=trace))
    return rows


def _job(args):
    kind, path, case_list = args
    return run_cases(kind, path, case_list)


def evaluate(specs: dict, seed_range, workers: int = 4, profiles=PROFILE_NAMES) -> list:
    """Score every policy in `specs` ({name: (kind, path)}) on identical cases."""
    from concurrent.futures import ProcessPoolExecutor
    case_list = cases(seed_range, profiles)
    chunks = [case_list[i:i + 12] for i in range(0, len(case_list), 12)]
    jobs = [(specs[name][0], specs[name][1], chunk) for name in specs for chunk in chunks]
    if workers <= 1:
        results = [_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_job, jobs))
    names = list(specs)
    rows = []
    per_name = {name: [] for name in names}
    cursor = 0
    for name in names:
        for _ in chunks:
            per_name[name].extend(results[cursor])
            cursor += 1
    for name in names:
        for row in per_name[name]:
            rows.append({"policy": name, **row})
    return rows


def summarise(rows, labels=None) -> dict:
    names = labels or sorted({r["policy"] for r in rows})
    return {name: episode_metrics([r for r in rows if r["policy"] == name]) for name in names}


def across_fits(summary: dict, labels) -> list:
    """Mean and sample SD over the three fits of each representation."""
    fields = ("pass_rate", "attempts", "mastery_gain", "repetition_rate", "tutor_return",
              "voluntary", "forced", "official")
    out = []
    for label in labels:
        group = [summary[f"{label}_{seed}"] for seed in TRAINING_SEEDS]
        row = dict(representation=label, fits=len(group))
        for field in fields:
            values = [g[field] for g in group]
            row[field + "_mean"] = mean(values)
            row[field + "_sd"] = (sum((v - mean(values)) ** 2 for v in values) / (len(values) - 1)) ** 0.5 if len(values) > 1 else 0.0
        out.append(row)
    return out


def fit_name(representation: str, seed: int) -> str:
    return f"{representation}_{seed}"
