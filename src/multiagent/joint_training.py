from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import random
from statistics import mean
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.agents.assessor import (
    CONTINUE,
    TAKE_FINAL,
    AssessorPolicy,
    AssessorRewardConfig,
    RuleAssessor,
    assessor_feature_vector,
    assessor_state_key,
)
from src.agents.tutor import (
    RuleTutor,
    TutorPolicy,
    TutorRewardConfig,
    tutor_feature_vector,
    tutor_state_key,
)
from src.common.constants import MAX_LEARNING_ACTIVITY_ATTEMPTS, SKILL_IDS
from src.multiagent import metrics
from src.multiagent.dqn import (
    ASSESSOR_ACTIONS,
    TUTOR_ACTIONS,
    AssessorDQNPolicy,
    DQNTrainerAgent,
    TutorDQNPolicy,
)
from src.multiagent.env import ASSESSOR, SPLITS, TUTOR, MultiAgentEnv
from src.multiagent.loop import run_joint_episode, write_interaction_log
from src.simulator import PROFILE_NAMES

COLORS = ["#1656a1", "#07957d", "#d88918", "#8259a6", "#b5412f", "#5f6b73"]
TABULAR_ALGORITHMS = ("q_learning", "sarsa")
ALL_ALGORITHMS = ("q_learning", "sarsa", "dqn")
CURVE_FIELDS = (
    "algorithm",
    "config_name",
    "seed",
    "episode",
    "profile",
    "assessor_return",
    "tutor_return",
    "passed",
    "official",
    "exit",
    "truncated",
    "attempts",
    "repeats",
    "steps",
    "mastery_gain",
    "assessor_decisions",
    "tutor_decisions",
    "assessor_updates",
    "tutor_updates",
    "assessor_epsilon",
    "tutor_epsilon",
    "assessor_states",
    "tutor_states",
)
LONG_CURVE_FIELDS = (
    "agent",
    "label",
    "algorithm",
    "config_name",
    "seed",
    "episode",
    "profile",
    "return",
    "steps",
    "epsilon",
    "states",
)
EPISODE_FIELDS = (
    "policy",
    "profile",
    "seed",
    "official",
    "passed",
    "exit",
    "truncated",
    "steps",
    "assessor_decisions",
    "tutor_decisions",
    "voluntary",
    "forced",
    "repeats",
    "attempts",
    "mastery_gain",
    "tutor_return",
    "assessor_return",
    "chosen_too_early",
    "forced_at_budget",
    "forced_other",
    "seconds",
)


def load_config(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in (
        "train_seeds",
        "episodes",
        "profiles",
        "assessor_reward_config",
        "tutor_reward_config",
        "tabular_defaults",
        "dqn_defaults",
    ):
        if key not in cfg:
            raise ValueError(f"Missing required config key: {key}")
    return cfg


def write_json(path: str | Path, payload: dict | list) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return target


def write_csv(path: str | Path, rows: list[dict], fieldnames: tuple[str, ...] | list[str] | None = None) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fieldnames:
        raise ValueError("Cannot write empty CSV without fieldnames")
    cols = list(fieldnames) if fieldnames is not None else list(rows[0].keys())
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    return target


def _epsilon_greedy(row: dict, allowed: list[str], epsilon: float, rng: random.Random) -> str:
    if len(allowed) == 1:
        return allowed[0]
    if rng.random() < epsilon:
        return rng.choice(allowed)
    best = max(row.get(a, 0.0) for a in allowed)
    tied = [a for a in allowed if row.get(a, 0.0) == best]
    return rng.choice(tied)


def _validate_train_range(seed: int, episodes: int) -> None:
    low, high = SPLITS["train"]
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    if seed < low or (high is not None and seed + episodes > high):
        raise ValueError(f"Training episodes [{seed}, {seed + episodes}) must lie in [{low}, {high})")


def _td_update(q_table: dict, key: str, action: str, target: float, learning_rate: float) -> None:
    row = q_table.setdefault(key, {})
    old = row.get(action, 0.0)
    row[action] = old + learning_rate * (target - old)


def train_joint_tabular(
    algorithm: str,
    *,
    episodes: int = 600,
    seed: int = 1200,
    hyperparameters: dict | None = None,
    assessor_config: AssessorRewardConfig | None = None,
    tutor_config: TutorRewardConfig | None = None,
    representation: str = "baseline",
    carry_streak: bool = True,
    profiles: tuple[str, ...] | list[str] = PROFILE_NAMES,
    config_name: str = "default",
    check_hidden: bool = True,
) -> tuple[AssessorPolicy, TutorPolicy, list[dict], dict]:
    if algorithm not in TABULAR_ALGORITHMS:
        raise ValueError(f"Unsupported tabular algorithm: {algorithm!r}")
    _validate_train_range(seed, episodes)
    hp = {
        "learning_rate": 0.15,
        "discount_factor": 0.98,
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
        "epsilon_decay": 0.992,
    }
    if hyperparameters:
        hp.update(hyperparameters)
    lr = float(hp["learning_rate"])
    gamma = float(hp["discount_factor"])
    eps_start = float(hp["epsilon_start"])
    eps_end = float(hp["epsilon_end"])
    eps_decay = float(hp["epsilon_decay"])

    acfg = assessor_config or AssessorRewardConfig()
    tcfg = tutor_config or TutorRewardConfig()
    env = MultiAgentEnv(
        assessor_config=acfg,
        tutor_config=tcfg,
        carry_streak=carry_streak,
        check_hidden=check_hidden,
    )
    a_q: dict[str, dict[str, float]] = {}
    t_q: dict[str, dict[str, float]] = {}
    a_rng = random.Random(seed)
    t_rng = random.Random(seed + 17)
    epsilon = eps_start
    curves: list[dict] = []
    total_a_updates = 0
    total_t_updates = 0
    total_forced_a = 0
    total_forced_t = 0

    for index in range(episodes):
        profile = profiles[index % len(profiles)]
        views, _ = env.reset(profile=profile, seed=seed + index, split="train")
        initial_obs = views[ASSESSOR].observation
        last_obs = initial_obs
        done = False
        pending_a = None
        pending_t = None
        a_ret = 0.0
        t_ret = 0.0
        a_decisions = 0
        t_decisions = 0
        a_updates_ep = 0
        t_updates_ep = 0
        repeats = 0
        steps = 0

        while not done:
            a_view = views[ASSESSOR]
            t_view = views[TUTOR]
            a_key = assessor_state_key(a_view.observation)
            a_act = _epsilon_greedy(a_q.get(a_key, {}), a_view.allowed_actions, epsilon, a_rng)

            if algorithm == "sarsa" and pending_a is not None:
                pa_key, pa_act, pa_reward = pending_a
                if len(a_view.allowed_actions) == 2:
                    next_val = a_q.get(a_key, {}).get(a_act, 0.0)
                    target_a = pa_reward + gamma * next_val
                else:
                    target_a = pa_reward
                _td_update(a_q, pa_key, pa_act, target_a, lr)
                a_updates_ep += 1
                total_a_updates += 1
                pending_a = None

            t_act = None
            t_key = None
            if a_act == CONTINUE:
                t_key = tutor_state_key(t_view.observation, representation)
                t_act = _epsilon_greedy(t_q.get(t_key, {}), t_view.allowed_actions, epsilon, t_rng)

            if pending_t is not None:
                pt_out, pt_key = pending_t
                can_boot = (
                    not pt_out.done
                    and a_act != TAKE_FINAL
                    and bool(pt_out.next_allowed_actions)
                )
                if can_boot:
                    if algorithm == "sarsa":
                        future_t = t_q.get(t_key, {}).get(t_act, 0.0)
                    else:
                        nt_key = tutor_state_key(pt_out.next_observation, representation)
                        nt_row = t_q.get(nt_key, {})
                        future_t = max(nt_row.get(cand, 0.0) for cand in pt_out.next_allowed_actions)
                    target_t = pt_out.reward + gamma * future_t
                else:
                    target_t = pt_out.reward
                _td_update(t_q, pt_key, pt_out.action, target_t, lr)
                t_updates_ep += 1
                total_t_updates += 1
                pending_t = None

            actions = {ASSESSOR: a_act}
            if a_act == CONTINUE:
                actions[TUTOR] = t_act
            result = env.step(actions)
            steps += 1
            a_out = result.outcomes[ASSESSOR]
            a_decisions += 1
            a_ret += a_out.reward

            if a_out.learning_signal:
                if algorithm == "q_learning":
                    if len(a_out.next_allowed_actions) == 2:
                        na_key = assessor_state_key(a_out.next_observation)
                        na_row = a_q.get(na_key, {})
                        future_a = max(na_row.get(cand, 0.0) for cand in a_out.next_allowed_actions)
                        target_a = a_out.reward + gamma * future_a
                    else:
                        target_a = a_out.reward
                    _td_update(a_q, a_key, a_act, target_a, lr)
                    a_updates_ep += 1
                    total_a_updates += 1
                else:
                    pending_a = (a_key, a_act, a_out.reward)
            else:
                total_forced_a += 1

            t_out = result.outcomes.get(TUTOR)
            if t_out is not None:
                t_decisions += 1
                t_ret += t_out.reward
                repeats += int(bool(result.info.get("repeat")))
                if t_out.learning_signal:
                    pending_t = (t_out, t_key)
                else:
                    total_forced_t += 1

            views = result.views
            done = result.done
            last_obs = a_out.next_observation

        if pending_a is not None:
            pa_key, pa_act, pa_reward = pending_a
            _td_update(a_q, pa_key, pa_act, pa_reward, lr)
            a_updates_ep += 1
            total_a_updates += 1

        if pending_t is not None:
            pt_out, pt_key = pending_t
            _td_update(t_q, pt_key, pt_out.action, pt_out.reward, lr)
            t_updates_ep += 1
            total_t_updates += 1

        final = last_obs.get("final_assessment")
        official = int(bool(final and final["mode"] == "official_final"))
        passed = int(bool(official and final["passed"]))
        exit_eval = int(bool(final and final["mode"] == "exit_evaluation"))
        attempts = MAX_LEARNING_ACTIVITY_ATTEMPTS - int(last_obs["attempts_remaining"])
        mastery_gain = 100.0 * mean(
            float(last_obs["skills"][sid]["mastery_estimate"])
            - float(initial_obs["skills"][sid]["mastery_estimate"])
            for sid in SKILL_IDS
        )

        curves.append(
            {
                "algorithm": algorithm,
                "config_name": config_name,
                "seed": seed,
                "episode": index + 1,
                "profile": profile,
                "assessor_return": round(a_ret, 6),
                "tutor_return": round(t_ret, 6),
                "passed": passed,
                "official": official,
                "exit": exit_eval,
                "truncated": int(result.truncated),
                "attempts": attempts,
                "repeats": repeats,
                "steps": steps,
                "mastery_gain": round(mastery_gain, 6),
                "assessor_decisions": a_decisions,
                "tutor_decisions": t_decisions,
                "assessor_updates": a_updates_ep,
                "tutor_updates": t_updates_ep,
                "assessor_epsilon": round(epsilon, 6),
                "tutor_epsilon": round(epsilon, 6),
                "assessor_states": len(a_q),
                "tutor_states": len(t_q),
            }
        )
        epsilon = max(eps_end, epsilon * eps_decay)

    common_meta = {
        "algorithm": f"tabular_{algorithm}",
        "config_name": config_name,
        "joint_training": True,
        "carry_streak": bool(carry_streak),
        "seed": seed,
        "episodes": episodes,
        "profiles": list(profiles),
        "learning_rate": lr,
        "discount_factor": gamma,
        "epsilon_start": eps_start,
        "epsilon_end": eps_end,
        "epsilon_decay": eps_decay,
    }
    a_policy = AssessorPolicy(
        a_q,
        reward_config=acfg,
        training_metadata={**common_meta, "agent": ASSESSOR, "partner": TUTOR, "source": "person4_joint"},
    )
    t_policy = TutorPolicy(
        t_q,
        reward_config=tcfg,
        training_metadata={
            **common_meta,
            "agent": TUTOR,
            "partner": ASSESSOR,
            "representation": representation,
            "source": "person4_joint",
        },
        representation=representation,
    )
    stats = {
        "algorithm": algorithm,
        "config_name": config_name,
        "seed": seed,
        "episodes": episodes,
        "assessor_states": len(a_q),
        "tutor_states": len(t_q),
        "assessor_updates": total_a_updates,
        "tutor_updates": total_t_updates,
        "assessor_forced_skipped": total_forced_a,
        "tutor_forced_skipped": total_forced_t,
        "mean_assessor_return": mean(r["assessor_return"] for r in curves),
        "mean_tutor_return": mean(r["tutor_return"] for r in curves),
        "train_pass_rate": mean(r["passed"] for r in curves),
        "final_epsilon": epsilon,
    }
    return a_policy, t_policy, curves, stats


def train_joint_dqn(
    *,
    episodes: int = 450,
    seed: int = 1200,
    hyperparameters: dict | None = None,
    assessor_config: AssessorRewardConfig | None = None,
    tutor_config: TutorRewardConfig | None = None,
    representation: str = "baseline",
    carry_streak: bool = True,
    profiles: tuple[str, ...] | list[str] = PROFILE_NAMES,
    config_name: str = "default",
    check_hidden: bool = True,
) -> tuple[AssessorDQNPolicy, TutorDQNPolicy, list[dict], dict]:
    _validate_train_range(seed, episodes)
    hp = {
        "learning_rate": 0.001,
        "discount_factor": 0.98,
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
        "epsilon_decay": 0.99,
        "hidden_sizes": [64, 64],
        "batch_size": 32,
        "buffer_capacity": 8000,
        "target_update_steps": 150,
        "min_replay_size": 128,
        "double_dqn": True,
    }
    if hyperparameters:
        hp.update(hyperparameters)
    lr = float(hp["learning_rate"])
    gamma = float(hp["discount_factor"])
    eps_start = float(hp["epsilon_start"])
    eps_end = float(hp["epsilon_end"])
    eps_decay = float(hp["epsilon_decay"])
    hidden = tuple(int(h) for h in hp["hidden_sizes"])

    acfg = assessor_config or AssessorRewardConfig()
    tcfg = tutor_config or TutorRewardConfig()
    env = MultiAgentEnv(
        assessor_config=acfg,
        tutor_config=tcfg,
        carry_streak=carry_streak,
        check_hidden=check_hidden,
    )
    sample_views, _ = env.reset(profile=profiles[0], seed=seed, split="train")
    a_dim = len(assessor_feature_vector(sample_views[ASSESSOR].observation))
    t_dim = len(tutor_feature_vector(sample_views[TUTOR].observation, representation))

    a_agent = DQNTrainerAgent(
        input_dim=a_dim,
        action_list=ASSESSOR_ACTIONS,
        hidden_sizes=hidden,
        learning_rate=lr,
        discount_factor=gamma,
        batch_size=int(hp["batch_size"]),
        buffer_capacity=int(hp["buffer_capacity"]),
        target_update_steps=int(hp["target_update_steps"]),
        min_replay_size=int(hp["min_replay_size"]),
        double_dqn=bool(hp["double_dqn"]),
        seed=seed,
    )
    t_agent = DQNTrainerAgent(
        input_dim=t_dim,
        action_list=TUTOR_ACTIONS,
        hidden_sizes=hidden,
        learning_rate=lr,
        discount_factor=gamma,
        batch_size=int(hp["batch_size"]),
        buffer_capacity=int(hp["buffer_capacity"]),
        target_update_steps=int(hp["target_update_steps"]),
        min_replay_size=int(hp["min_replay_size"]),
        double_dqn=bool(hp["double_dqn"]),
        seed=seed + 31,
    )

    a_rng = random.Random(seed)
    t_rng = random.Random(seed + 17)
    epsilon = eps_start
    curves: list[dict] = []
    seen_a_states: set[str] = set()
    seen_t_states: set[str] = set()

    for index in range(episodes):
        profile = profiles[index % len(profiles)]
        views, _ = env.reset(profile=profile, seed=seed + index, split="train")
        initial_obs = views[ASSESSOR].observation
        last_obs = initial_obs
        done = False
        pending_t = None
        a_ret = 0.0
        t_ret = 0.0
        a_decisions = 0
        t_decisions = 0
        a_updates_ep = 0
        t_updates_ep = 0
        repeats = 0
        steps = 0

        while not done:
            a_view = views[ASSESSOR]
            t_view = views[TUTOR]
            seen_a_states.add(assessor_state_key(a_view.observation))
            a_feat = assessor_feature_vector(a_view.observation)
            a_act = a_agent.select_action(a_feat, a_view.allowed_actions, epsilon, a_rng)

            if pending_t is not None:
                pt_out, pt_feat = pending_t
                can_boot = (
                    not pt_out.done
                    and a_act != TAKE_FINAL
                    and bool(pt_out.next_allowed_actions)
                )
                pt_next_feat = tutor_feature_vector(pt_out.next_observation, representation)
                t_agent.observe(
                    pt_feat,
                    pt_out.action,
                    pt_out.reward,
                    pt_next_feat,
                    pt_out.next_allowed_actions,
                    bootstrap=can_boot,
                )
                if t_agent.update() is not None:
                    t_updates_ep += 1
                pending_t = None

            actions = {ASSESSOR: a_act}
            t_feat = None
            if a_act == CONTINUE:
                seen_t_states.add(tutor_state_key(t_view.observation, representation))
                t_feat = tutor_feature_vector(t_view.observation, representation)
                actions[TUTOR] = t_agent.select_action(t_feat, t_view.allowed_actions, epsilon, t_rng)

            result = env.step(actions)
            steps += 1
            a_out = result.outcomes[ASSESSOR]
            a_decisions += 1
            a_ret += a_out.reward

            if a_out.learning_signal:
                a_next_feat = assessor_feature_vector(a_out.next_observation)
                a_agent.observe(
                    a_feat,
                    a_act,
                    a_out.reward,
                    a_next_feat,
                    a_out.next_allowed_actions,
                    bootstrap=(len(a_out.next_allowed_actions) == 2),
                )
                if a_agent.update() is not None:
                    a_updates_ep += 1

            t_out = result.outcomes.get(TUTOR)
            if t_out is not None:
                t_decisions += 1
                t_ret += t_out.reward
                repeats += int(bool(result.info.get("repeat")))
                if t_out.learning_signal:
                    pending_t = (t_out, t_feat)

            views = result.views
            done = result.done
            last_obs = a_out.next_observation

        if pending_t is not None:
            pt_out, pt_feat = pending_t
            pt_next_feat = tutor_feature_vector(pt_out.next_observation, representation)
            t_agent.observe(
                pt_feat,
                pt_out.action,
                pt_out.reward,
                pt_next_feat,
                [],
                bootstrap=False,
            )
            if t_agent.update() is not None:
                t_updates_ep += 1

        final = last_obs.get("final_assessment")
        official = int(bool(final and final["mode"] == "official_final"))
        passed = int(bool(official and final["passed"]))
        exit_eval = int(bool(final and final["mode"] == "exit_evaluation"))
        attempts = MAX_LEARNING_ACTIVITY_ATTEMPTS - int(last_obs["attempts_remaining"])
        mastery_gain = 100.0 * mean(
            float(last_obs["skills"][sid]["mastery_estimate"])
            - float(initial_obs["skills"][sid]["mastery_estimate"])
            for sid in SKILL_IDS
        )

        curves.append(
            {
                "algorithm": "dqn",
                "config_name": config_name,
                "seed": seed,
                "episode": index + 1,
                "profile": profile,
                "assessor_return": round(a_ret, 6),
                "tutor_return": round(t_ret, 6),
                "passed": passed,
                "official": official,
                "exit": exit_eval,
                "truncated": int(result.truncated),
                "attempts": attempts,
                "repeats": repeats,
                "steps": steps,
                "mastery_gain": round(mastery_gain, 6),
                "assessor_decisions": a_decisions,
                "tutor_decisions": t_decisions,
                "assessor_updates": a_updates_ep,
                "tutor_updates": t_updates_ep,
                "assessor_epsilon": round(epsilon, 6),
                "tutor_epsilon": round(epsilon, 6),
                "assessor_states": len(seen_a_states),
                "tutor_states": len(seen_t_states),
            }
        )
        epsilon = max(eps_end, epsilon * eps_decay)

    common_meta = {
        "algorithm": "double_dqn" if bool(hp["double_dqn"]) else "dqn",
        "config_name": config_name,
        "joint_training": True,
        "carry_streak": bool(carry_streak),
        "seed": seed,
        "episodes": episodes,
        "profiles": list(profiles),
        "learning_rate": lr,
        "discount_factor": gamma,
        "epsilon_start": eps_start,
        "epsilon_end": eps_end,
        "epsilon_decay": eps_decay,
        "hidden_sizes": list(hidden),
        "batch_size": int(hp["batch_size"]),
        "buffer_capacity": int(hp["buffer_capacity"]),
        "target_update_steps": int(hp["target_update_steps"]),
        "min_replay_size": int(hp["min_replay_size"]),
        "double_dqn": bool(hp["double_dqn"]),
    }
    a_policy = AssessorDQNPolicy(
        a_agent.online.clone(),
        reward_config=acfg,
        training_metadata={**common_meta, "agent": ASSESSOR, "partner": TUTOR, "source": "person4_joint"},
    )
    t_policy = TutorDQNPolicy(
        t_agent.online.clone(),
        reward_config=tcfg,
        training_metadata={
            **common_meta,
            "agent": TUTOR,
            "partner": ASSESSOR,
            "representation": representation,
            "source": "person4_joint",
        },
        representation=representation,
        actions=TUTOR_ACTIONS,
    )
    stats = {
        "algorithm": "dqn",
        "config_name": config_name,
        "seed": seed,
        "episodes": episodes,
        "assessor_states": len(seen_a_states),
        "tutor_states": len(seen_t_states),
        "assessor_updates": a_agent.updates,
        "tutor_updates": t_agent.updates,
        "mean_assessor_return": mean(r["assessor_return"] for r in curves),
        "mean_tutor_return": mean(r["tutor_return"] for r in curves),
        "train_pass_rate": mean(r["passed"] for r in curves),
        "final_epsilon": epsilon,
    }
    return a_policy, t_policy, curves, stats


def evaluate_pair(
    name: str,
    assessor,
    tutor,
    *,
    profiles: list[str] | tuple[str, ...],
    seeds: list[int] | tuple[int, ...] | range,
    assessor_config: AssessorRewardConfig | None = None,
    tutor_config: TutorRewardConfig | None = None,
    carry_streak: bool = True,
    check_hidden: bool = True,
) -> list[dict]:
    env = MultiAgentEnv(
        assessor_config=assessor_config,
        tutor_config=tutor_config,
        carry_streak=carry_streak,
        check_hidden=check_hidden,
    )
    rows: list[dict] = []
    for profile in profiles:
        for seed in seeds:
            events: list[dict] = []
            last: dict = {}

            def on_step(views, result):
                out = result.outcomes[ASSESSOR]
                if out.action == TAKE_FINAL:
                    last["state"] = views[ASSESSOR].observation
                    last["forced"] = out.forced

            t0 = time.perf_counter()
            row = run_joint_episode(
                env,
                assessor,
                tutor,
                profile=profile,
                seed=int(seed),
                trace=events.append,
                on_step=on_step,
            )
            elapsed = time.perf_counter() - t0
            flags = metrics.premature_flags(
                last.get("state"),
                last.get("forced", False),
                bool(row["official"]),
            )
            a_return = sum(e["reward"] for e in events if e["agent"] == ASSESSOR)
            rows.append(
                {
                    **row,
                    "policy": name,
                    "assessor_return": round(a_return, 6),
                    "seconds": round(elapsed, 6),
                    **flags,
                }
            )
    return rows


def summarise_episodes(rows: list[dict], policy_names: list[str], profiles: list[str]) -> list[dict]:
    out = []
    for name in policy_names:
        for profile in [*profiles, "all"]:
            group = [r for r in rows if r["policy"] == name and (profile == "all" or r["profile"] == profile)]
            out.append({"policy": name, "profile": profile, **metrics.summarise(group)})
    return out


def compute_paired_comparisons(
    rows: list[dict],
    pairs: list[tuple[str, str]],
    profiles: list[str],
    resamples: int = 2000,
    seed: int = 42,
) -> list[dict]:
    passed = defaultdict(dict)
    for r in rows:
        passed[r["policy"]][(r["profile"], int(r["seed"]))] = int(r["passed"])
    out = []
    for a, b in pairs:
        if a not in passed or b not in passed:
            continue
        for profile in [*profiles, "all"]:
            pa = {k: v for k, v in passed[a].items() if profile == "all" or k[0] == profile}
            pb = {k: v for k, v in passed[b].items() if profile == "all" or k[0] == profile}
            out.append(
                {
                    "policy_a": a,
                    "policy_b": b,
                    "profile": profile,
                    **metrics.paired_comparison(pa, pb, resamples, seed),
                }
            )
    return out


def to_long_curves(curves: list[dict]) -> list[dict]:
    long_rows: list[dict] = []
    for r in curves:
        label = f"{r['algorithm']}_{r['config_name']}_{r['seed']}"
        long_rows.append(
            {
                "agent": ASSESSOR,
                "label": label,
                "algorithm": r["algorithm"],
                "config_name": r["config_name"],
                "seed": r["seed"],
                "episode": r["episode"],
                "profile": r["profile"],
                "return": r["assessor_return"],
                "steps": r["steps"],
                "epsilon": r["assessor_epsilon"],
                "states": r["assessor_states"],
            }
        )
        long_rows.append(
            {
                "agent": TUTOR,
                "label": label,
                "algorithm": r["algorithm"],
                "config_name": r["config_name"],
                "seed": r["seed"],
                "episode": r["episode"],
                "profile": r["profile"],
                "return": r["tutor_return"],
                "steps": r["steps"],
                "epsilon": r["tutor_epsilon"],
                "states": r["tutor_states"],
            }
        )
    return long_rows


def analyse_convergence(curves: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for r in curves:
        grouped[(r["algorithm"], r["config_name"], int(r["seed"]))].append(r)
    rows = []
    for (alg, cfg_name, seed), items in sorted(grouped.items()):
        items.sort(key=lambda x: int(x["episode"]))
        episodes = [int(x["episode"]) for x in items]
        for agent, col in ((ASSESSOR, "assessor_return"), (TUTOR, "tutor_return")):
            vals = [float(x[col]) for x in items]
            info = metrics.analyse_curve(episodes, vals)
            rows.append(
                {
                    "algorithm": alg,
                    "config_name": cfg_name,
                    "seed": seed,
                    "agent": agent,
                    "n_episodes": info["n_episodes"],
                    "window": info["window"],
                    "final_ma": round(info["final_ma"], 6),
                    "convergence_episode": info["convergence_episode"],
                    "settled": info["settled"],
                }
            )
    return rows


def generate_interaction_logs(
    named_pairs: list[tuple[str, object, object]],
    *,
    profiles: list[str],
    start_seed: int,
    episodes_per_profile: int,
    output_dir: Path,
    assessor_config: AssessorRewardConfig | None = None,
    tutor_config: TutorRewardConfig | None = None,
    carry_streak: bool = True,
) -> tuple[Path, Path]:
    env = MultiAgentEnv(
        assessor_config=assessor_config,
        tutor_config=tutor_config,
        carry_streak=carry_streak,
        check_hidden=True,
    )
    all_events: list[dict] = []
    episode_summaries: list[dict] = []
    for label, assessor, tutor in named_pairs:
        for p_idx, profile in enumerate(profiles):
            for offset in range(episodes_per_profile):
                seed = start_seed + p_idx * 10 + offset
                ep_events: list[dict] = []
                row = run_joint_episode(
                    env,
                    assessor,
                    tutor,
                    profile=profile,
                    seed=seed,
                    trace=ep_events.append,
                )
                tagged = [
                    {
                        "policy_pair": label,
                        "episode_id": f"{label}_{p_idx}_{seed}",
                        "seed": seed,
                        **ev,
                    }
                    for ev in ep_events
                ]
                all_events.extend(tagged)
                episode_summaries.append(
                    {
                        "policy_pair": label,
                        "profile": profile,
                        "seed": seed,
                        "passed": bool(row["passed"]),
                        "official": bool(row["official"]),
                        "exit": bool(row["exit"]),
                        "attempts": row["attempts"],
                        "assessor_decisions": row["assessor_decisions"],
                        "tutor_decisions": row["tutor_decisions"],
                        "repeats": row["repeats"],
                        "events_recorded": len(ep_events),
                        "first_decision": ep_events[0] if ep_events else None,
                        "last_decision": ep_events[-1] if ep_events else None,
                    }
                )
    log_path = write_interaction_log(all_events, output_dir / "interaction_log.jsonl")
    summary_payload = {
        "schema": "multiagent-interaction-summary/1",
        "note": "All results come from a simulator, not real students.",
        "total_events": len(all_events),
        "total_episodes": len(episode_summaries),
        "assessor_events": sum(1 for e in all_events if e["agent"] == ASSESSOR),
        "tutor_events": sum(1 for e in all_events if e["agent"] == TUTOR),
        "forced_events": sum(1 for e in all_events if e["forced"]),
        "voluntary_events": sum(1 for e in all_events if not e["forced"]),
        "fields": list(all_events[0].keys()) if all_events else [],
        "episodes": episode_summaries,
    }
    summary_path = write_json(output_dir / "interaction_log_summary.json", summary_payload)
    return log_path, summary_path


def selection_key(summary_row: dict) -> tuple:
    pass_rate = summary_row["pass_rate"] if summary_row["pass_rate"] is not None else -1.0
    early = summary_row["chosen_too_early_rate"] if summary_row["chosen_too_early_rate"] is not None else 1.0
    forced = summary_row["forced_at_budget_rate"] if summary_row["forced_at_budget_rate"] is not None else 1.0
    rep = summary_row["repetition_rate"] if summary_row["repetition_rate"] is not None else 1.0
    attempts = summary_row["mean_attempts"] if summary_row["mean_attempts"] is not None else 999.0
    return (pass_rate, -early, -forced, -rep, -attempts)


def plot_learning_curves(curves: list[dict], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in curves:
        label = f"{r['algorithm']} ({r['config_name']})"
        grouped[label][int(r["episode"])].append(r)

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.5), sharex=False)
    for idx, (label, ep_map) in enumerate(sorted(grouped.items())):
        color = COLORS[idx % len(COLORS)]
        episodes = sorted(ep_map.keys())
        a_mean = np.asarray([mean(x["assessor_return"] for x in ep_map[e]) for e in episodes], dtype=float)
        t_mean = np.asarray([mean(x["tutor_return"] for x in ep_map[e]) for e in episodes], dtype=float)
        window = max(1, min(len(episodes), max(5, len(episodes) // 15)))
        a_ma = metrics.moving_average(a_mean.tolist(), window)
        t_ma = metrics.moving_average(t_mean.tolist(), window)
        ep_ma = episodes[window - 1 :]

        axes[0].plot(episodes, a_mean, color=color, alpha=0.18, linewidth=0.8)
        axes[0].plot(ep_ma, a_ma, color=color, linewidth=2.0, label=label)
        axes[1].plot(episodes, t_mean, color=color, alpha=0.18, linewidth=0.8)
        axes[1].plot(ep_ma, t_ma, color=color, linewidth=2.0, label=label)

    axes[0].set_title("Assessor Return per Episode (Seed Mean + Moving Average)")
    axes[0].set_ylabel("Assessor Return")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)

    axes[1].set_title("Tutor Return per Episode (Seed Mean + Moving Average)")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Tutor Return")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_algorithm_comparison(summary_rows: list[dict], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overall = [r for r in summary_rows if r["profile"] == "all"]
    if not overall:
        return output_path
    labels = [r["policy"] for r in overall]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))

    pass_vals = [100.0 * (r["pass_rate"] or 0.0) for r in overall]
    err_lo = [100.0 * ((r["pass_rate"] or 0.0) - (r["pass_ci_low"] or 0.0)) for r in overall]
    err_hi = [100.0 * ((r["pass_ci_high"] or 0.0) - (r["pass_rate"] or 0.0)) for r in overall]
    bar_colors = [COLORS[i % len(COLORS)] for i in range(len(labels))]
    axes[0].bar(x, pass_vals, yerr=[err_lo, err_hi], capsize=4, color=bar_colors)
    axes[0].set_ylim(0, 105)
    axes[0].set_title("Official Pass Rate (%) with 95% Wilson CI")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    attempts = [float(r["mean_attempts"] or 0.0) for r in overall]
    axes[1].bar(x, attempts, color=bar_colors)
    axes[1].set_title("Mean Counted Attempts")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    repeats = [100.0 * (r["repetition_rate"] or 0.0) for r in overall]
    axes[2].bar(x, repeats, color=bar_colors)
    axes[2].set_title("Tutor Repetition Rate (%)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_tuning_results(tuning_rows: list[dict], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not tuning_rows:
        return output_path
    ordered = sorted(tuning_rows, key=lambda r: (r["algorithm"], -(r["pass_rate"] or 0.0)))
    labels = [f"{r['algorithm']}:{r['config_name']}" for r in ordered]
    pass_vals = [100.0 * (r["pass_rate"] or 0.0) for r in ordered]
    alg_colors = {alg: COLORS[i % len(COLORS)] for i, alg in enumerate(ALL_ALGORITHMS)}
    colors = [alg_colors.get(r["algorithm"], COLORS[-1]) for r in ordered]

    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(labels))
    ax.bar(x, pass_vals, color=colors)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Validation Pass Rate (%)")
    ax.set_title("Hyperparameter Tuning on Validation Split")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _train_worker(job: dict) -> dict:
    alg = job["algorithm"]
    acfg = AssessorRewardConfig(**job["assessor_reward_config"])
    tcfg = TutorRewardConfig(**job["tutor_reward_config"])
    if alg in TABULAR_ALGORITHMS:
        a_pol, t_pol, curves, stats = train_joint_tabular(
            alg,
            episodes=int(job["episodes"]),
            seed=int(job["seed"]),
            hyperparameters=job["hyperparameters"],
            assessor_config=acfg,
            tutor_config=tcfg,
            representation=job["representation"],
            carry_streak=bool(job["carry_streak"]),
            profiles=job["profiles"],
            config_name=job["config_name"],
            check_hidden=True,
        )
    else:
        a_pol, t_pol, curves, stats = train_joint_dqn(
            episodes=int(job["episodes"]),
            seed=int(job["seed"]),
            hyperparameters=job["hyperparameters"],
            assessor_config=acfg,
            tutor_config=tcfg,
            representation=job["representation"],
            carry_streak=bool(job["carry_streak"]),
            profiles=job["profiles"],
            config_name=job["config_name"],
            check_hidden=True,
        )
    out_dir = Path(job["policy_dir"])
    stem = f"{alg}_{job['config_name']}_{job['seed']}"
    a_path = a_pol.save(out_dir / f"assessor_{stem}.json")
    t_path = t_pol.save(out_dir / f"tutor_{stem}.json")
    result = {
        "algorithm": alg,
        "config_name": job["config_name"],
        "seed": int(job["seed"]),
        "assessor_path": str(a_path),
        "tutor_path": str(t_path),
        "curves": curves,
        "stats": stats,
    }
    if job.get("val_seeds"):
        val_rows = evaluate_pair(
            stem,
            a_pol,
            t_pol,
            profiles=job["profiles"],
            seeds=job["val_seeds"],
            assessor_config=acfg,
            tutor_config=tcfg,
            carry_streak=bool(job["carry_streak"]),
        )
        result["val_summary"] = metrics.summarise(val_rows)
    return result


def load_saved_pair(algorithm: str, assessor_path: str | Path, tutor_path: str | Path):
    if algorithm in TABULAR_ALGORITHMS:
        return AssessorPolicy.load(assessor_path), TutorPolicy.load(tutor_path)
    return AssessorDQNPolicy.load(assessor_path), TutorDQNPolicy.load(tutor_path)


def _eval_worker(job: dict) -> list[dict]:
    acfg = AssessorRewardConfig(**job["assessor_reward_config"])
    tcfg = TutorRewardConfig(**job["tutor_reward_config"])
    kind = job["kind"]
    if kind == "rule":
        assessor, tutor = RuleAssessor(), RuleTutor()
    else:
        assessor, tutor = load_saved_pair(kind, job["assessor_path"], job["tutor_path"])
    return evaluate_pair(
        job["name"],
        assessor,
        tutor,
        profiles=job["profiles"],
        seeds=job["seeds"],
        assessor_config=acfg,
        tutor_config=tcfg,
        carry_streak=bool(job["carry_streak"]),
    )


def run_parallel_jobs(worker, jobs: list[dict], workers: int) -> list:
    if workers <= 1 or len(jobs) <= 1:
        return [worker(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        return list(pool.map(worker, jobs))
