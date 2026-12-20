"""Tests for src/multiagent (MultiAgentEnv + run_joint_episode) against run_episode (Person 3)."""
import json
from pathlib import Path

import pytest

from src.agents.assessor import CONTINUE, TAKE_FINAL, AssessorPolicy, RuleAssessor
from src.agents.tutor import RuleTutor
from src.agents.tutor_training import build_tutor, run_episode
from src.multiagent.env import ASSESSOR, TUTOR, MultiAgentEnv
from src.multiagent.loop import LOG_FIELDS, run_joint_episode, split_for_seed
from src.simulator import PROFILE_NAMES, LearningEnv

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(1_000_000, 1_000_020)
FLOAT_FIELDS = ("tutor_return", "mastery_gain")
KEY = ("agent", "step", "action", "forced", "reward")


def _learned_assessor():
    selection = json.loads((ROOT / "outputs/phase2/assessor_v2/selection.json").read_text(encoding="utf-8"))
    name = f"{selection['selected']}_{selection['representative_seed']}.json"
    return AssessorPolicy.load(ROOT / "outputs/phase2/assessor_v2/policies" / name)


def _learned_tutor():
    return build_tutor("learned", ROOT / "outputs/phase2/tutor/policies/baseline_1200.json")


COMBOS = {"rule": (RuleAssessor, RuleTutor), "learned": (_learned_assessor, _learned_tutor)}


def _trace(events):
    return [tuple(e[k] for k in KEY) for e in events]


def _play(profile, seed, assessor=None, tutor=None, env=None):
    events = []
    row = run_joint_episode(env or MultiAgentEnv(), assessor or RuleAssessor(), tutor or RuleTutor(),
                            profile=profile, seed=seed, trace=events.append)
    return row, events


@pytest.mark.parametrize("combo", sorted(COMBOS))
@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_joint_episode_equals_run_episode(combo, profile):
    assessor, tutor = (make() for make in COMBOS[combo])
    for seed in SEEDS:
        old_events, new_events = [], []
        old = run_episode(LearningEnv(record_trajectory=False), tutor, assessor, profile=profile, seed=seed,
                          trace=old_events.append)
        new = run_joint_episode(MultiAgentEnv(), assessor, tutor, profile=profile, seed=seed,
                                trace=new_events.append)
        where = f"{combo}/{profile}/{seed}"
        assert list(new) == list(old), where
        for field in old:
            if field in FLOAT_FIELDS:
                assert new[field] == pytest.approx(old[field], abs=1e-9), f"{where}: {field}"
            else:
                assert new[field] == old[field], f"{where}: {field}"
        assert _trace(new_events) == _trace(old_events), where


def test_forced_decisions_have_zero_reward_and_no_learning_signal():
    forced = {ASSESSOR: [], TUTOR: []}
    voluntary = {ASSESSOR: [], TUTOR: []}
    for profile in PROFILE_NAMES:
        _, events = _play(profile, 1_000_000)
        for event in events:
            (forced if event["forced"] else voluntary)[event["agent"]].append(event)
    for agent in (ASSESSOR, TUTOR):
        assert forced[agent], f"no forced {agent} decision found in the probe episodes"
        assert all(e["reward"] == 0.0 and e["learning_signal"] is False for e in forced[agent])
        assert all(e["learning_signal"] is True for e in voluntary[agent])


def test_action_outside_mask_raises_for_both_agents():
    env = MultiAgentEnv()
    views, _ = env.reset(profile="beginner", seed=1_000_000, split="test")
    tutor_mask = views[TUTOR].allowed_actions
    assert TAKE_FINAL not in views[ASSESSOR].allowed_actions and "FINAL001" not in tutor_mask
    with pytest.raises(ValueError, match=r"assessor.*TAKE_FINAL"):
        env.step({ASSESSOR: TAKE_FINAL})
    with pytest.raises(ValueError, match=r"assessor.*NOPE"):
        env.step({ASSESSOR: "NOPE", TUTOR: tutor_mask[0]})
    with pytest.raises(ValueError, match=r"tutor.*FINAL001"):
        env.step({ASSESSOR: CONTINUE, TUTOR: "FINAL001"})
    with pytest.raises(ValueError, match=r"tutor.*NOPE"):
        env.step({ASSESSOR: CONTINUE, TUTOR: "NOPE"})
    result = env.step({ASSESSOR: CONTINUE, TUTOR: tutor_mask[0]})   # rejected actions never reached the simulator
    assert result.info["step"] == 0 and not result.done


def test_seed_must_belong_to_the_declared_split():
    env = MultiAgentEnv()
    for seed, split in ((5, "test"), (1_000_000, "train"), (500_000, "train"), (1_000_000, "validation")):
        with pytest.raises(ValueError):
            env.reset(profile="beginner", seed=seed, split=split)
    assert [split_for_seed(s) for s in (7, 1_000_000, 2_000_000, 3_000_000)] == [
        "train", "test", "validation", "pilot"]


def test_no_hidden_data_in_anything_an_agent_or_the_log_sees():
    env, payloads = MultiAgentEnv(), []
    views, _ = env.reset(profile="intermediate", seed=1_000_003, split="test")
    tutor, assessor, done = RuleTutor(), RuleAssessor(), False
    while not done:
        payloads += [views[a].observation for a in (ASSESSOR, TUTOR)]
        action = assessor(views[ASSESSOR].observation)
        actions = {ASSESSOR: action}
        if action == CONTINUE:
            actions[TUTOR] = tutor(views[TUTOR].observation)
        result = env.step(actions)
        for outcome in result.outcomes.values():
            payloads += [outcome.observation, outcome.next_observation]
        payloads.append(result.info)
        views, done = result.views, result.done
    _, events = _play("intermediate", 1_000_003)
    text = json.dumps(payloads + events)
    assert len(payloads) > 10 and all(tuple(e) == LOG_FIELDS for e in events)
    for word in ("correct_answer", "explanation", "true_mastery", "question_correct", "submitted_answers"):
        assert word not in text, word
    assert "profile" not in text


def test_same_profile_and_seed_give_an_identical_trace():
    env = MultiAgentEnv()                      # the same object is reused, so reset must clear all state
    first = _play("advanced", 1_000_004, env=env)
    second = _play("advanced", 1_000_004, env=env)
    third = _play("advanced", 1_000_004)       # and a fresh object agrees too
    assert first == second == third
    assert first[1] != _play("advanced", 1_000_005)[1]


def test_take_final_ends_the_episode_and_the_tutor_is_not_asked():
    asked = []

    class SpyTutor(RuleTutor):
        def choose(self, obs):
            asked.append(int(obs["attempts_remaining"]))
            return super().choose(obs)

    events = []
    row = run_joint_episode(MultiAgentEnv(), lambda obs: TAKE_FINAL, SpyTutor(), profile="advanced",
                            seed=1_000_001, trace=events.append)
    last = events[-1]
    assert (last["agent"], last["action"], last["simulator_action"]) == (ASSESSOR, TAKE_FINAL, "FINAL001")
    assert not [e for e in events if e["agent"] == TUTOR and e["step"] == last["step"]]
    assert len(asked) == row["tutor_decisions"] == row["steps"] - 1       # one Tutor call per CONTINUE only
    assert row["official"] + row["exit"] == 1 and row["truncated"] == 0
    # The same thing at the environment level, step by step.
    env = MultiAgentEnv()
    views, _ = env.reset(profile="advanced", seed=1_000_001, split="test")
    tutor = RuleTutor()
    while TAKE_FINAL not in views[ASSESSOR].allowed_actions:
        views = env.step({ASSESSOR: CONTINUE, TUTOR: tutor(views[TUTOR].observation)}).views
    with pytest.raises(ValueError, match="Tutor does not act"):
        env.step({ASSESSOR: TAKE_FINAL, TUTOR: views[TUTOR].allowed_actions[0]})
    result = env.step({ASSESSOR: TAKE_FINAL})
    final = result.outcomes[ASSESSOR].next_observation["final_assessment"]
    assert result.done and result.terminated and set(result.outcomes) == {ASSESSOR}
    assert final["mode"] in ("official_final", "exit_evaluation")
    assert all(not view.allowed_actions for view in result.views.values())
    with pytest.raises(RuntimeError):
        env.step({ASSESSOR: CONTINUE, TUTOR: "x"})


@pytest.mark.parametrize("carry, expect_streak", [(None, False), (True, True)])
def test_assessor_streak_is_zero_by_default_like_run_episode(carry, expect_streak):
    """run_episode always shows the Assessor a streak of 0; carry_streak=True is the opt-in harness behaviour.

    The row-equivalence tests cannot see this setting (few learned-table states use a streak above 0), so it is
    checked directly on the observations the Assessor receives.
    """
    env = MultiAgentEnv() if carry is None else MultiAgentEnv(carry_streak=carry)   # None = the default
    streaks = []
    for profile in PROFILE_NAMES:
        views, _ = env.reset(profile=profile, seed=1_000_000, split="test")
        tutor, done = RuleTutor(), False
        while not done:
            streaks.append(views[ASSESSOR].observation["confident_continues"])
            actions = {ASSESSOR: CONTINUE, TUTOR: tutor(views[TUTOR].observation)} if CONTINUE in \
                views[ASSESSOR].allowed_actions else {ASSESSOR: TAKE_FINAL}
            result = env.step(actions)           # always CONTINUE when allowed, so a streak can build up
            views, done = result.views, result.done
    assert (max(streaks) > 0) is expect_streak


# ---------------------------------------------------------------- evaluation statistics (src/multiagent/metrics.py)
def _load_script(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_wilson_interval_matches_the_existing_evaluation_script():
    from src.multiagent.metrics import wilson_interval
    reference = _load_script("evaluate_policies").wilson_interval
    for successes, n in ((0, 1), (1, 1), (0, 30), (17, 30), (30, 30), (451, 900)):
        assert wilson_interval(successes, n) == pytest.approx(reference(successes, n), abs=1e-12)
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_mcnemar_exact_known_values():
    from src.multiagent.metrics import mcnemar_exact
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(5, 1) == pytest.approx(2 * 7 / 64)        # n = 6, tail = (1 + 6) / 2**6, two-sided
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 1024)


def test_moving_average_and_convergence_on_synthetic_curves():
    from src.multiagent.metrics import analyse_curve, convergence_index, moving_average
    assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]
    assert convergence_index([5, 3, 1.02, 1.0, 1.01]) == 2                 # 1.02 and 1.01 are within 5% of 1.01
    assert convergence_index([1.0, 0.0]) is None                           # final value 0: relative band undefined
    flat = analyse_curve(list(range(1, 101)), [10.0] * 100, window=10)
    assert (flat["convergence_episode"], flat["settled"], flat["final_ma"]) == (10, True, 10.0)
    ramp = analyse_curve(list(range(1, 101)), [float(i) for i in range(1, 101)], window=10)
    assert ramp["settled"] is False                                        # still rising: never stays in the band
    episodes = list(range(1, 41))
    late = analyse_curve(episodes, [0.0] * 30 + [100.0] * 10, window=1)    # jumps at episode 31
    assert late["convergence_episode"] == 31


def test_paired_comparison_is_deterministic_and_needs_identical_cases():
    from src.multiagent.metrics import paired_comparison
    a = {("beginner", s): int(s % 3 != 0) for s in range(60)}
    b = {("beginner", s): int(s % 4 != 0) for s in range(60)}
    first, second = paired_comparison(a, b, 2000, 7), paired_comparison(a, b, 2000, 7)
    assert first == second
    assert first["diff"] == pytest.approx(sum(a.values()) / 60 - sum(b.values()) / 60)
    assert first["diff_ci_low"] <= first["diff"] <= first["diff_ci_high"]
    assert first["only_a_passed"] - first["only_b_passed"] == sum(a.values()) - sum(b.values())
    with pytest.raises(ValueError, match="identical"):
        paired_comparison(a, {k: v for k, v in b.items() if k[1] < 59}, 100, 0)


def test_evaluation_script_smoke(tmp_path):
    import subprocess
    import sys
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/evaluate_multiagent.py"), "--episodes", "2", "--policy", "rule=rule,rule",
         "--policy", "first=rule,first", "--training-log", "tutor=outputs/phase2/tutor/training_curves.csv",
         "--output-dir", str(tmp_path)], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    for name in ("summary.csv", "summary.json", "episodes.csv", "results.md", "pass_rate.png", "learning_curves.png",
                 "paired_comparisons.csv", "convergence_summary.csv"):
        assert (tmp_path / name).stat().st_size > 0, name
    report = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "All results come from a simulator, not real students." in report
    assert len((tmp_path / "episodes.csv").read_text(encoding="utf-8").splitlines()) == 1 + 2 * 2 * 3
