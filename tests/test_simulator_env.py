"""Unit tests: actions, environment lifecycle, stopping, leakage (Person 3)."""
import json

import pytest

from src.api import get_exercises, get_lessons
from src.common.constants import MAX_LEARNING_ACTIVITY_ATTEMPTS, SKILL_IDS
from src.simulator import (
    FINAL_ACTION_ID, GapTargetingDemoPolicy, InvalidActionError, LearningEnv,
    RandomPolicy, assert_no_hidden_information, run_episode, validate_trajectory,
)
from src.simulator.actions import build_action_table


# ---------------------------------------------------------------- action space
def test_action_space_matches_contract_ids():
    table = build_action_table()
    lessons = [a for a in table if a.startswith("ACT-L-")]
    exercises = [a for a in table if a.startswith("ACT-E-")]
    assert len(lessons) == len(get_lessons()) == 9
    assert len(exercises) == len(get_exercises()) == 12
    assert FINAL_ACTION_ID in table
    assert not any(a.startswith("ACT-P-") for a in table)


def test_question_level_actions_are_optional():
    table = build_action_table(include_question_actions=True)
    assert len([a for a in table if a.startswith("ACT-P-")]) == 18


def test_action_table_has_no_answer_key():
    text = json.dumps(build_action_table(True))
    assert "correct_answer" not in text and "explanation" not in text


# ------------------------------------------------------------------- lifecycle
def test_reset_runs_diagnostic_and_returns_observation():
    env = LearningEnv(profile="intermediate", seed=3)
    obs, info = env.reset()
    assert obs["step_index"] == 0
    assert all(obs["skills"][s]["has_evidence"] for s in SKILL_IDS)
    assert obs["diagnostic_skill_scores"] is not None
    assert obs["attempts_used"] == 0  # the diagnostic does not consume the budget
    assert obs["eligible_actions"]
    assert info["num_actions"] == len(env.action_ids)


def test_step_before_reset_fails():
    with pytest.raises(RuntimeError):
        LearningEnv().step("ACT-L-LES001")


def test_unknown_and_ineligible_actions_are_rejected():
    env = LearningEnv(seed=1)
    obs, _ = env.reset()
    with pytest.raises(InvalidActionError):
        env.step("ACT-L-NOPE")
    assert FINAL_ACTION_ID not in obs["eligible_actions"]
    with pytest.raises(InvalidActionError):
        env.step(FINAL_ACTION_ID)  # final is locked at the start
    assert obs["step_index"] == 0


def test_lesson_step_updates_state_through_existing_api():
    env = LearningEnv(seed=1)
    obs, _ = env.reset()
    lesson = next(a for a in obs["eligible_actions"] if a.startswith("ACT-L-"))
    obs2, reward, terminated, truncated, info = env.step(lesson)
    assert reward == 0.0 and not terminated and not truncated
    assert lesson.replace("ACT-L-", "") in obs2["completed_lessons"]
    assert obs2["attempts_used"] == 1
    assert info["signals"]["budget_cost"] == 1
    assert info["signals"]["newly_completed"] is True
    # A completed lesson is only a passive review, so it is no longer an action.
    assert lesson not in obs2["eligible_actions"]


def test_exercise_step_scores_each_question_and_costs_budget_per_question():
    env = LearningEnv(seed=2)
    obs, _ = env.reset()
    lesson = "ACT-L-LES001"
    assert lesson in obs["eligible_actions"]
    obs, *_ = env.step(lesson)
    assert "ACT-E-EX001" in obs["eligible_actions"]
    obs, _, _, _, info = env.step("ACT-E-EX001")  # EX001 has two practice questions
    assert len(info["attempts"]) == 2
    assert info["signals"]["budget_cost"] == 2
    assert "EX001" in obs["completed_exercises"]
    assert all(a["question_correct"] is not None for a in info["attempts"])


def test_attempt_ids_are_unique_within_an_episode():
    env = LearningEnv(profile="advanced", seed=5)
    traj = run_episode(env, GapTargetingDemoPolicy(env.action_table))
    ids = [traj["diagnostic"]["attempt_id"]]
    for step in traj["steps"]:
        ids.extend(a["attempt_id"] for a in step["attempts"])
    assert len(ids) == len(set(ids))


def test_exercise_is_not_offered_before_its_lesson():
    env = LearningEnv(seed=1)
    obs, _ = env.reset()
    assert not any(a.startswith("ACT-E-") for a in obs["eligible_actions"])


def test_prerequisites_block_conditionals_lessons_for_weak_variables():
    # Hidden mastery near zero -> diagnostic shows weak variables -> no conditionals lesson.
    env = LearningEnv(seed=1)
    obs, _ = env.reset(true_mastery_override={s: 0.02 for s in SKILL_IDS})
    assert "ACT-L-LES004" not in obs["eligible_actions"]
    assert "ACT-L-LES007" not in obs["eligible_actions"]


# ----------------------------------------------------------------- reset/seeds
def test_reset_gives_clean_state():
    env = LearningEnv(profile="advanced", seed=9)
    obs, _ = env.reset()
    env.step(obs["eligible_actions"][0])
    obs2, _ = env.reset()
    assert obs2["completed_lessons"] == [] and obs2["step_index"] == 0
    assert obs2["attempts_used"] == 0
    assert len(env.get_trajectory()["steps"]) == 0


def test_same_seed_reproduces_identical_trajectory():
    def episode():
        env = LearningEnv()
        return run_episode(env, RandomPolicy(seed=3), profile="intermediate", seed=21)
    assert episode() == episode()


def test_different_seeds_give_different_learners():
    env = LearningEnv()
    env.reset(profile="beginner", seed=1)
    a = env.debug_true_mastery()
    env.reset(profile="beginner", seed=2)
    assert a != env.debug_true_mastery()


def test_reset_without_seed_is_reproducible_across_environments():
    e1, e2 = LearningEnv(seed=100), LearningEnv(seed=100)
    for _ in range(3):
        e1.reset(); e2.reset()
        assert e1.debug_true_mastery() == e2.debug_true_mastery()


# ------------------------------------------------------------------- stopping
def test_episode_terminates_and_respects_budget():
    env = LearningEnv(profile="beginner", seed=0)
    traj = run_episode(env, RandomPolicy(seed=0), seed=0)
    outcome = traj["outcome"]
    assert outcome["terminated"] and not outcome["truncated"]
    assert outcome["attempts_used"] <= MAX_LEARNING_ACTIVITY_ATTEMPTS
    assert outcome["termination_reason"] in {
        "course_completed", "final_failed", "exit_evaluation_completed", "no_eligible_actions"}


def test_course_completed_when_final_passed_officially():
    env = LearningEnv(profile="advanced", seed=0)
    traj = run_episode(env, GapTargetingDemoPolicy(env.action_table), seed=0)
    assert traj["outcome"]["termination_reason"] == "course_completed"
    assert traj["outcome"]["course_completed"] is True
    assert traj["outcome"]["final_assessment"]["passed"] is True


def test_budget_exhaustion_leads_to_single_exit_evaluation():
    # Always retake the first available exercise to burn the budget.
    env = LearningEnv(profile="beginner", seed=0)
    obs, _ = env.reset()
    done = False
    seen_exit = False
    while not done:
        non_final = [a for a in obs["eligible_actions"] if a != FINAL_ACTION_ID]
        if obs["eligible_actions"] == [FINAL_ACTION_ID]:
            assert obs["learning_status"] == "terminated"
            seen_exit = True
        action = non_final[-1] if non_final else FINAL_ACTION_ID
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    assert seen_exit
    assert info["termination_reason"] == "exit_evaluation_completed"
    assert obs["final_assessment"]["mode"] == "exit_evaluation"
    assert env.get_trajectory()["outcome"]["course_completed"] is False


def test_max_steps_truncates_episode():
    env = LearningEnv(profile="advanced", seed=0, max_steps=2)
    obs, _ = env.reset()
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(obs["eligible_actions"][0])
        done = terminated or truncated
    assert truncated and info["termination_reason"] == "max_steps_reached"
    assert env.get_trajectory()["outcome"]["num_steps"] == 2


def test_step_after_finish_requires_reset():
    env = LearningEnv(profile="advanced", seed=0, max_steps=1)
    obs, _ = env.reset()
    env.step(obs["eligible_actions"][0])
    with pytest.raises(RuntimeError):
        env.step("ACT-L-LES001")


def _burn_budget(env, override):
    """Retake the last eligible non-final action until the episode ends."""
    obs, _ = env.reset(true_mastery_override=override)
    done = False
    while not done:
        non_final = [a for a in obs["eligible_actions"] if a != FINAL_ACTION_ID]
        action = non_final[-1] if non_final else FINAL_ACTION_ID
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return env.get_trajectory()["outcome"]


def test_termination_does_not_depend_on_hidden_mastery():
    # Same action rule, opposite hidden ability: the stopping outcome is decided
    # only by the real learner state (budget / final), never by true mastery.
    weak = _burn_budget(LearningEnv(seed=1), {s: 0.05 for s in SKILL_IDS})
    strong = _burn_budget(LearningEnv(seed=1), {s: 0.95 for s in SKILL_IDS})
    for outcome in (weak, strong):
        assert outcome["attempts_used"] == MAX_LEARNING_ACTIVITY_ATTEMPTS
        assert outcome["termination_reason"] == "exit_evaluation_completed"


# ---------------------------------------------------------------- leakage guard
def test_observations_and_info_contain_no_hidden_information():
    env = LearningEnv(profile="intermediate", seed=4)
    obs, info = env.reset()
    assert_no_hidden_information(obs)
    assert_no_hidden_information(info)
    done = False
    policy = RandomPolicy(seed=4)
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        assert_no_hidden_information(obs)
        assert_no_hidden_information(info)
        done = terminated or truncated


def test_true_mastery_values_do_not_appear_in_agent_data():
    env = LearningEnv(profile="intermediate", seed=4)
    traj = run_episode(env, RandomPolicy(seed=4), seed=4)
    text = json.dumps(traj)
    assert "true_mastery" not in text and "hidden_debug" not in text
    assert "correct_answer" not in text and "explanation" not in text


def test_final_assessment_has_no_per_question_correctness():
    env = LearningEnv(profile="advanced", seed=0)
    traj = run_episode(env, GapTargetingDemoPolicy(env.action_table), seed=0)
    final_steps = [s for s in traj["steps"] if s["action_type"] == "final"]
    assert final_steps
    for step in final_steps:
        assert step["attempts"][0]["question_correct"] is None
        assert "question_results" not in json.dumps(step)


def test_leakage_guard_detects_forbidden_keys():
    with pytest.raises(AssertionError):
        assert_no_hidden_information({"a": [{"true_mastery": {"loops": 0.3}}]})
    with pytest.raises(AssertionError):
        assert_no_hidden_information({"x": {"correct_answer": "1"}})


def test_hidden_debug_only_when_explicitly_requested():
    env = LearningEnv(profile="advanced", seed=0, max_steps=3)
    obs, _ = env.reset()
    env.step(obs["eligible_actions"][0])
    assert "hidden_debug" not in env.get_trajectory()
    assert "hidden_debug" in env.get_trajectory(include_hidden=True)


def test_trajectory_validates_for_all_profiles():
    env = LearningEnv()
    for profile in ("beginner", "intermediate", "advanced"):
        traj = run_episode(env, RandomPolicy(seed=1), profile=profile, seed=1)
        validate_trajectory(traj)
