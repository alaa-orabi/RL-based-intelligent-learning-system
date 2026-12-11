"""Person 6: student application flow, final verification, results table, demo."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.student_flow import (  # noqa: E402
    current_stage,
    diagnostic_completed,
    diagnostic_gaps,
    diagnostic_result,
    exercise_assessment_ids,
    exercise_questions,
    next_recommendation,
    perform_recommendation,
    submit_diagnostic,
    validate_goals,
)
from app.ui.state_manager import (  # noqa: E402
    compute_learner_snapshot,
    create_new_demo_learner,
    get_active_learner_state,
)
from src.api import get_exercises, get_lessons, get_topics, load_learner_state  # noqa: E402
from src.common.constants import DIAGNOSTIC_ASSESSMENT_ID, FINAL_ASSESSMENT_ID  # noqa: E402
from src.final_eval.results_table import (  # noqa: E402
    build_results_table,
    check_same_cases,
    load_episodes,
    summarise,
)
from src.final_eval.two_student_demo import (  # noqa: E402
    STUDENT_A_MASTERY,
    STUDENT_B_MASTERY,
    first_divergence,
    run_student,
    run_two_student_demo,
)
from src.rl import QLearningPolicy  # noqa: E402
from src.simulator.profiles import get_profile  # noqa: E402
from src.simulator.student import SimulatedStudent  # noqa: E402

MAIN_POLICY = ROOT / "outputs" / "main_policy.json"
EPISODES_CSV = ROOT / "outputs" / "evaluation" / "episodes.csv"


@pytest.fixture(scope="module")
def policy():
    return QLearningPolicy.load(MAIN_POLICY)


def _all_text(at) -> str:
    parts = []
    for attr in ("markdown", "caption", "text", "info", "warning", "error", "success"):
        parts.extend(str(el.value) for el in getattr(at, attr, []))
    return "\n".join(parts)


# --------------------------------------------------------------------------- flow logic
def test_goal_validation_rejects_free_text():
    assert validate_goals(["loops"]) == ["loops"]
    assert validate_goals(None) == []
    with pytest.raises(ValueError):
        validate_goals(["Loops please"])


def test_exercise_maps_to_its_practice_assessments():
    for exercise in get_exercises():
        ids = exercise_assessment_ids(exercise["exercise_id"])
        assert len(ids) == len(exercise["question_ids"])
        questions = exercise_questions(exercise["exercise_id"])
        assert all("correct_answer" not in q and "explanation" not in q for q in questions)


def test_diagnostic_gaps_use_per_skill_scores():
    diagnostic = {"score": 0.6, "skill_scores": {"variables_types": 1.0, "conditionals": 0.5, "loops": 0.0}}
    assert diagnostic_gaps(diagnostic) == ["loops", "conditionals"]
    assert diagnostic_gaps(None) == []


def test_stages_follow_the_flow(tmp_path, policy):
    state, path, _ = create_new_demo_learner("P6-STAGE", base_dir=tmp_path)
    assert current_stage(state) == "diagnostic"
    student = SimulatedStudent(get_profile("intermediate"), 3)
    state = submit_diagnostic(state, student.answer_assessment(DIAGNOSTIC_ASSESSMENT_ID), path)["state"]
    assert diagnostic_completed(state) and current_stage(state) == "learning"
    assert diagnostic_result(state)["skill_scores"]
    with pytest.raises(ValueError):
        submit_diagnostic(state, {}, path)  # single attempt
    assert next_recommendation(state, policy) is not None


def test_goal_selection_changes_recommendation_when_possible(tmp_path, policy):
    """After the variables lessons, a 'conditionals' goal must pick a conditionals activity."""
    state, path, _ = create_new_demo_learner("P6-GOAL", base_dir=tmp_path)
    student = SimulatedStudent(get_profile("advanced"), 1)
    state = submit_diagnostic(state, student.answer_assessment(DIAGNOSTIC_ASSESSMENT_ID), path)["state"]
    for _ in range(12):
        rec = next_recommendation(state, policy, ["conditionals"])
        if rec["skill_id"] == "conditionals":
            break
        state = perform_recommendation(state, rec, path, student.answer_assessment)["state"]
    assert rec["skill_id"] == "conditionals"
    assert "goal" in rec["explanation"]


@pytest.mark.parametrize("goal", [["variables_types"], ["conditionals"], ["loops"]])
def test_single_skill_goal_still_reaches_official_final(tmp_path, policy, goal):
    """A narrow goal must not trap the learner in goal-skill retakes until the budget ends."""
    from src.simulator.profiles import PROFILES, sample_true_mastery

    completed = 0
    for seed in range(6):
        mastery = sample_true_mastery(PROFILES["intermediate"], seed)
        result = run_student(f"P6-G{seed}", mastery, seed, policy, goal, base_dir=tmp_path)
        assert result["final"] is not None
        completed += result["final"]["mode"] == "official_final"
    assert completed >= 5


def test_all_skills_goal_equals_no_goal(tmp_path, policy):
    from src.common.constants import SKILL_IDS

    with_all = run_student("P6-ALL", STUDENT_A_MASTERY, 7, policy, list(SKILL_IDS), base_dir=tmp_path)
    without = run_student("P6-NONE", STUDENT_A_MASTERY, 7, policy, None, base_dir=tmp_path)
    assert [p["action_id"] for p in with_all["path"]] == [p["action_id"] for p in without["path"]]


# --------------------------------------------------------------------------- final verification
def test_final_result_appears_in_person2_progress_view(tmp_path, monkeypatch, policy):
    """Full app flow to the final; the result must show in Person 2's summary and dashboard."""
    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    result = run_student("P6-FINAL", STUDENT_A_MASTERY, 7, policy, base_dir=tmp_path)
    assert result["path"][-1]["action_id"] == FINAL_ASSESSMENT_ID
    assert result["final"] is not None

    persisted = load_learner_state(Path(result["state_path"]))
    assert persisted["final_assessment"]["score"] == pytest.approx(result["final"]["score"])

    snapshot = compute_learner_snapshot("P6-FINAL", base_dir=tmp_path)
    summary_final = snapshot["summary"]["final_assessment"]
    assert summary_final is not None
    assert summary_final["score"] == pytest.approx(result["final"]["score"])
    assert summary_final["passed"] == result["final"]["passed"]
    assert snapshot["summary"]["course_completed"] == result["course_completed"]

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "pages" / "progress_dashboard.py"))
    at.session_state["selected_learner_id"] = "P6-FINAL"
    at.run(timeout=30)
    assert not at.exception
    text = _all_text(at)
    assert f"{summary_final['percentage']:.1f}%" in text


# --------------------------------------------------------------------------- two-student demo
def test_two_student_demo_same_score_different_gaps_different_paths(tmp_path, policy):
    result = run_two_student_demo(policy, base_dir=tmp_path)
    a, b = result["students"]
    assert result["same_diagnostic_score"]
    assert a["diagnostic"]["score"] == pytest.approx(b["diagnostic"]["score"])
    assert result["different_skill_profiles"]
    assert a["gaps_after_diagnostic"] != b["gaps_after_diagnostic"]
    assert result["first_divergence_step"] is not None
    for student in (a, b):
        assert student["final"] is not None
        assert student["attempts_used"] <= 60
        assert Path(student["state_path"]).exists()


def test_demo_is_reproducible(tmp_path, policy):
    first = run_student("P6-R1", STUDENT_B_MASTERY, 11, policy, base_dir=tmp_path)
    second = run_student("P6-R2", STUDENT_B_MASTERY, 11, policy, base_dir=tmp_path)
    assert [p["action_id"] for p in first["path"]] == [p["action_id"] for p in second["path"]]


def test_first_divergence():
    a = [{"action_id": x} for x in ("L1", "L2", "E1")]
    assert first_divergence(a, a) is None
    assert first_divergence(a, [{"action_id": x} for x in ("L1", "E9", "E1")]) == 2
    assert first_divergence(a, a[:2]) == 3


# --------------------------------------------------------------------------- results table
def _row(policy, seed, completed, steps=10, attempts=20, score=0.8, reason=None):
    return {"policy": policy, "profile": "beginner", "seed": seed, "course_completed": completed,
            "final_score": score, "final_mode": "official_final", "attempts_used": attempts,
            "num_steps": steps,
            "termination_reason": reason or ("course_completed" if completed else "final_failed")}


def test_activities_to_goal_counts_only_learners_who_reached_it():
    rows = [_row("p", 1, True, steps=11, attempts=20), _row("p", 2, False, steps=31, attempts=60)]
    summary = summarise(rows)
    assert summary["goal_completion_rate"] == 0.5
    assert summary["mean_activities_to_goal"] == 10  # 11 steps minus the final
    assert summary["mean_attempts_to_goal"] == 20
    assert summary["mean_attempts_all"] == 40


def test_check_same_cases_rejects_unfair_comparison():
    with pytest.raises(ValueError):
        check_same_cases([_row("a", 1, True), _row("b", 2, True)])
    with pytest.raises(ValueError):
        check_same_cases([_row("a", 1, True, attempts=61)])


@pytest.mark.skipif(not EPISODES_CSV.exists(), reason="evaluation episodes not generated")
def test_results_table_matches_person5_pass_rates():
    import csv

    rows = load_episodes(EPISODES_CSV)
    meta = check_same_cases(rows)
    assert len(meta["policies"]) == 4
    table = {(r["policy"], r["profile"]): r for r in build_results_table(rows)}
    with (EPISODES_CSV.parent / "summary.csv").open(encoding="utf-8") as handle:
        for ref in csv.DictReader(handle):
            mine = table[(ref["policy"], ref["profile"])]
            assert mine["goal_completion_rate"] == pytest.approx(float(ref["pass_rate"]))
            assert mine["mean_final_score"] == pytest.approx(float(ref["mean_final_score"]))


# --------------------------------------------------------------------------- UI pages
def test_student_app_page_diagnostic_then_lesson(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    create_new_demo_learner("P6-UI", base_dir=tmp_path)
    at = AppTest.from_file(str(ROOT / "app" / "pages" / "student_app.py"))
    at.session_state["selected_learner_id"] = "P6-UI"
    at.run(timeout=30)
    assert not at.exception
    assert "Diagnostic assessment" in _all_text(at)

    at.radio(key="p6::P6-UI::diag_form::DG001").set_value("String")
    next(b for b in at.button if b.label == "Submit diagnostic").click().run(timeout=30)
    assert not at.exception
    state, _, _ = get_active_learner_state("P6-UI", base_dir=tmp_path)
    assert diagnostic_completed(state)
    text = _all_text(at)
    assert "Recommended next activity" in text
    assert "Diagnostic submitted" in text

    # With no lesson completed yet, only lessons are eligible, so the screen is a lesson.
    lesson_button = next(b for b in at.button if b.label == "I finished this lesson")
    lesson_button.click().run(timeout=30)
    assert not at.exception
    state, _, _ = get_active_learner_state("P6-UI", base_dir=tmp_path)
    assert len(state["completed_lessons"]) == 1
    assert state["learning_attempt_count"] == 1
    assert "Lesson completed" in _all_text(at)


def test_results_page_renders_and_runs_demo(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    at = AppTest.from_file(str(ROOT / "app" / "pages" / "results_and_demo.py")).run(timeout=30)
    assert not at.exception
    next(b for b in at.button if b.label == "Run two-student demo").click().run(timeout=60)
    assert not at.exception
    assert "Paths diverge at step" in [m.label for m in at.metric]


def test_home_navigates_to_student_app(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    at = AppTest.from_file(str(ROOT / "app" / "main.py")).run(timeout=30)
    assert not at.exception
    assert any(b.label == "Start Learning" for b in at.button)
    at = at.switch_page("pages/student_app.py").run(timeout=30)
    assert not at.exception
    assert "Student Learning App" in _all_text(at)
