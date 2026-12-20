"""Regression tests for exact scoring, replay order, and the end of the guided path."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.pages.assessment_demo import submit_assessment_attempt
from app.student_flow import complete_lesson, next_recommendation, submit_exercise
from app.ui.state_manager import create_new_demo_learner
from src.api import get_assessment_questions, get_internal_question, initialize_learner_state, score_answer, score_assessment_by_id
from src.final_eval.two_student_demo import DEMO_PROFILE, STUDENT_A_MASTERY, STUDENT_B_MASTERY, run_student
from src.rl import QLearningPolicy, recommend_next_activity
from src.simulator import LearningEnv


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def policy():
    return QLearningPolicy.load(ROOT / "outputs/main_policy.json")


def test_string_outputs_and_numeric_outputs_have_distinct_rules():
    text = get_internal_question("PR002")
    assert score_answer(text, " 53 ")["correct"]
    assert not score_answer(text, "53.0")["correct"]
    assert not score_answer(get_internal_question("PR012"), "small  positive")["correct"]
    assert score_answer(get_internal_question("FN009"), "6.0")["correct"]
    del text["output_type"]
    assert not score_answer(text, "53.0")["correct"]


def test_wrong_case_cannot_turn_a_failed_final_into_a_pass():
    questions = get_assessment_questions("FINAL001", student_view=False)
    correct_ids = {"FN002", "FN006", "FN007", "FN008", "FN009", "FN010", "FN012"}
    answers = {q["question_id"]: q["correct_answer"] for q in questions if q["question_id"] in correct_ids}
    for response, earned, passed in (("PYPYPY", 16, False), ("pypypy", 18, True)):
        result = score_assessment_by_id("FINAL001", {**answers, "FN003": response})
        assert result["total_earned_points"] == earned
        assert result["total_max_points"] == 23
        assert result["passed"] is passed


@pytest.mark.parametrize(("mastery", "seed"), [(STUDENT_A_MASTERY, 0), (STUDENT_B_MASTERY, 11)])
def test_demo_matches_every_simulator_decision_and_score(tmp_path, policy, mastery, seed):
    demo = run_student("REPLAY", mastery, seed, policy, base_dir=tmp_path)
    env = LearningEnv()
    observation, _ = env.reset(profile=DEMO_PROFILE, seed=seed, true_mastery_override=mastery)
    trace = []
    while True:
        action = policy(observation)
        observation, _, terminated, truncated, info = env.step(action)
        trace.append((action, info["signals"]["score"], observation["attempts_used"]))
        if terminated or truncated:
            break
    assert trace == [(p["action_id"], p["score"], p["attempts_used"]) for p in demo["path"]]
    assert demo["final"]["score"] == env.get_trajectory()["outcome"]["final_assessment"]["score"]


def test_last_budget_unit_only_generates_and_applies_one_answer(tmp_path):
    state, path, _ = create_new_demo_learner("LAST-QUESTION", base_dir=tmp_path)
    state = complete_lesson(state, "LES001", path)
    for _ in range(58):
        state = submit_assessment_attempt(state, "PRAC001", {"PR001": "Integer"}, path)["state"]
    events = []

    def answer(assessment_id):
        events.append(assessment_id)
        return {"PR001": "Integer"}

    result = submit_exercise(state, "EX001", None, path, answer_provider=answer,
                             on_practice_submitted=events.append)
    assert events == ["PRAC001", "variables_types"]
    assert result["questions_submitted"] == 1
    assert result["state"]["learning_attempt_count"] == 60


@pytest.mark.parametrize(("mode", "passed"), [
    ("official_final", True), ("official_final", False), ("exit_evaluation", True),
])
def test_recommendation_stops_after_a_recorded_final(policy, mode, passed):
    state = initialize_learner_state("FINISHED")
    state["final_assessment"] = {"mode": mode, "passed": passed}
    state["course_completed"] = mode == "official_final" and passed
    assert recommend_next_activity(state, policy) is None
    assert next_recommendation(state, policy) is None


def test_home_shows_the_recorded_result_in_place_of_a_recommendation(tmp_path, monkeypatch, policy):
    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    demo = run_student("HOME-FINAL", STUDENT_A_MASTERY, 7, policy, base_dir=tmp_path)
    home = AppTest.from_file(str(ROOT / "app/main.py"))
    home.session_state["selected_learner_id"] = "HOME-FINAL"
    home.run(timeout=30)
    assert not home.exception
    cards = [element.value for element in home.markdown]
    score = f"{100 * demo['final']['score']:.1f}%"
    assert any("Learning path finished" in card and score in card for card in cards)
    assert not any("Recommended Next Activity" in card for card in cards)
