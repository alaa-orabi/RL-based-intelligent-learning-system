"""Joint episode loop and interaction log for MultiAgentEnv (Person 3).

`run_joint_episode` reproduces `run_episode` (src/agents/tutor_training.py) on top of MultiAgentEnv: same
call pattern (the Assessor policy is called only when it has two actions; the Tutor goes through the existing
`choose` on every Tutor turn, forced or not, so stateful Tutors such as RandomTutor draw identically) and the
same returned row. See docs/phase2/MULTIAGENT_ENV.md sections 7, 9 and 10.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from src.agents.assessor import CONTINUE, TAKE_FINAL, observation_hash as assessor_hash
from src.agents.tutor import TABLE
from src.agents.tutor_training import choose, observation_hash as tutor_hash
from src.common.constants import MAX_LEARNING_ACTIVITY_ATTEMPTS, SKILL_IDS
from src.multiagent.env import ASSESSOR, SPLITS, TUTOR, MultiAgentEnv
from src.simulator.observation import assert_no_hidden_information

# Superset of both outputs/phase2/*/interaction_example.jsonl files; `None` where a field does not apply.
LOG_FIELDS = ("agent", "step", "action", "forced", "reward", "reward_kind", "simulator_action",
              "learning_signal", "observation_hash", "reason", "action_type", "skill_id", "repeat", "state_key")


def split_for_seed(seed: int) -> str:
    """Name of the split a seed belongs to (train < 100000, test from 1e6, validation from 2e6, pilot from 3e6)."""
    for name, (low, high) in SPLITS.items():
        if low <= seed and (high is None or seed < high):
            return name
    raise ValueError(f"Seed {seed} belongs to no split (train/test/validation/pilot)")


def _event(**fields) -> dict:
    return {key: fields.get(key) for key in LOG_FIELDS}


def run_joint_episode(env: MultiAgentEnv, assessor, tutor, *, profile: str = "beginner", seed: int = 0,
                      trace=None, split: str | None = None, on_step=None) -> dict:
    """Play one episode and return the same row as `run_episode`.

    `assessor(obs) -> action` is called only when both Assessor actions are allowed. `tutor` is any Tutor
    policy accepted by `tutor_training.choose` (object with `.choose`, or a callable). `trace(event)`
    receives one dict per agent decision (Assessor first, then Tutor). `split` defaults to the split of `seed`.
    `on_step(views_before, result)`, if given, is called after every `env.step` (used by the evaluation script).
    """
    views, _ = env.reset(profile=profile, seed=seed, split=split or split_for_seed(seed))
    initial = views[ASSESSOR].observation
    last = initial
    row = dict(profile=profile, seed=seed, official=0, passed=0, exit=0, truncated=0,
               steps=0, assessor_decisions=0, tutor_decisions=0, voluntary=0, forced=0,
               repeats=0, tutor_return=0.0, mastery_gain=0.0, attempts=0)
    done = False
    while not done:
        a_view, t_view = views[ASSESSOR], views[TUTOR]
        allowed = a_view.allowed_actions
        takes_final = TAKE_FINAL in allowed and (len(allowed) == 1 or assessor(a_view.observation) == TAKE_FINAL)
        actions, decision = {ASSESSOR: TAKE_FINAL if takes_final else CONTINUE}, {}
        if not takes_final:
            actions[TUTOR], _, decision = choose(tutor, t_view.observation)
        result = env.step(actions)
        if on_step is not None:
            on_step(views, result)
        a_out, info = result.outcomes[ASSESSOR], result.info
        row["assessor_decisions"] += 1
        row["steps"] += 1
        events = [_event(agent=ASSESSOR, step=a_out.step, action=a_out.action, forced=a_out.forced,
                         reward=a_out.reward, reward_kind="assessor_reward",
                         simulator_action=info["simulator_action"], learning_signal=a_out.learning_signal,
                         observation_hash=assessor_hash(a_view.observation), reason=info["reason"])]
        if TUTOR in result.outcomes:
            t_out = result.outcomes[TUTOR]
            meta = TABLE[t_out.action]
            row["tutor_decisions"] += 1
            row["forced"] += int(t_out.forced)
            row["voluntary"] += int(not t_out.forced)
            row["repeats"] += int(info["repeat"])
            row["tutor_return"] += t_out.reward
            events.append(_event(agent=TUTOR, step=t_out.step, action=t_out.action, forced=t_out.forced,
                                 reward=t_out.reward, reward_kind="tutor_reward",
                                 simulator_action=info["simulator_action"], learning_signal=t_out.learning_signal,
                                 observation_hash=tutor_hash(t_view.observation), action_type=meta["action_type"],
                                 skill_id=meta["skill_id"], repeat=bool(info["repeat"]),
                                 state_key=decision.get("state_key")))
        if trace is not None:
            for event in events:
                trace(event)
        views, done, last = result.views, result.done, a_out.next_observation
        row["truncated"] = int(result.truncated)
    final = last.get("final_assessment")
    if final:
        row["official"] = int(final["mode"] == "official_final")
        row["passed"] = int(final["mode"] == "official_final" and bool(final["passed"]))
        row["exit"] = int(final["mode"] == "exit_evaluation")
    row["attempts"] = MAX_LEARNING_ACTIVITY_ATTEMPTS - int(last["attempts_remaining"])
    row["mastery_gain"] = 100.0 * mean(
        float(last["skills"][sid]["mastery_estimate"]) - float(initial["skills"][sid]["mastery_estimate"])
        for sid in SKILL_IDS)
    return row


def write_interaction_log(rows, path) -> Path:
    """Write one JSON object per line (JSON Lines). Rows must carry no hidden information."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            assert_no_hidden_information(row)
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    return target
