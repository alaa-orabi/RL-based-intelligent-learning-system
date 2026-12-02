"""Progress summary correctness and zero-evidence display."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.content.content_bank import get_topics, get_lessons, get_exercises  # noqa: E402
from src.learner.state import initialize_learner_state, update_learner_state  # noqa: E402
from src.progress.summary import generate_progress_summary  # noqa: E402


def test_zero_evidence_summary_does_not_label_prior_as_developing():
    state = initialize_learner_state("PROGRESS")
    summary = generate_progress_summary(state, get_topics(), get_lessons(), get_exercises(), [])
    assert summary["evidence_based_overall_mastery"] is None
    assert all(item["display_status"] == "Not yet assessed" for item in summary["skill_progress"])
    assert len(summary["knowledge_gaps"]) == 3


def test_summary_updates_after_lesson_and_exercise_completion():
    state = initialize_learner_state("PROGRESS")
    state = update_learner_state(state, "LES001", "ATT-PROGRESS-0001", "lesson")
    state = update_learner_state(state, "EX001", "ATT-PROGRESS-0002", "practice", {"skill_scores": {"variables_types": 0.8}})
    summary = generate_progress_summary(state, get_topics(), get_lessons(), get_exercises(), [
        {"activity_id": "ACT-L-LES002", "activity_type": "lesson"}
    ])
    assert summary["completed_lessons"] == 1
    assert summary["completed_exercises"] == 1
    assert summary["unlocked_activities"] == ["ACT-L-LES002"]
    assert summary["skill_progress"][0]["has_evidence"] is True


def test_terminated_summary_contains_required_exit_messages():
    state = initialize_learner_state("PROGRESS")
    state["learning_status"] = "terminated"
    state["learning_attempt_count"] = 60
    summary = generate_progress_summary(state, get_topics(), get_lessons(), get_exercises(), [])
    assert summary["termination_message"] == "Learning terminated"
    assert summary["termination_detail"] == "Activity budget exhausted"
    assert summary["budget_message"] == "60 / 60 learning attempts used"
    assert summary["course_completion_message"] == "Course completion: Incomplete"
    assert summary["exit_evaluation"] == "Available"


def test_streamlit_demo_modules_are_importable_without_eager_streamlit_dependency():
    from app.main import build_activity_catalog
    from app.pages.progress_dashboard import render_progress_dashboard
    activities = build_activity_catalog(get_lessons(), get_exercises())
    assert len(activities) == 24
    try:
        render_progress_dashboard(None)
    except TypeError as exc:
        assert "progress_summary" in str(exc)
    else:
        raise AssertionError("Invalid progress summary should raise TypeError")


def test_dashboard_renders_with_streamlit_interface(monkeypatch):
    import sys
    import types
    from app.pages.progress_dashboard import render_progress_dashboard

    class Column:
        def metric(self, *args, **kwargs):
            return None

    fake = types.ModuleType("streamlit")
    for name in ("title", "caption", "metric", "subheader", "write", "progress", "error", "warning", "success", "info"):
        setattr(fake, name, lambda *args, **kwargs: None)
    fake.columns = lambda count: [Column() for _ in range(count)]
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    state = initialize_learner_state("DASH")
    summary = generate_progress_summary(state, get_topics(), get_lessons(), get_exercises(), [])
    render_progress_dashboard(summary)


def test_summary_preserves_distinct_lesson_and_exercise_ids():
    from src.learner.eligibility import get_eligible_activities

    state = initialize_learner_state("PROGRESS-REGRESSION")

    state = update_learner_state(
        state,
        "LES001",
        "ATT-PROGRESS-REGRESSION-0001",
        "lesson",
    )

    topics = get_topics()
    lessons = get_lessons()
    exercises = get_exercises()

    lesson = next(
        item for item in lessons
        if item["lesson_id"] == "LES001"
    )

    exercise = next(
        item for item in exercises
        if item["exercise_id"] == "EX001"
    )

    eligible = get_eligible_activities(
        [lesson, exercise],
        state,
        lessons=lessons,
    )

    assert len(eligible) == 2

    summary = generate_progress_summary(
        state,
        topics,
        lessons,
        exercises,
        eligible,
    )

    unlocked = summary["unlocked_activities"]

    assert unlocked.count("LES001") == 1
    assert unlocked.count("EX001") == 1
    assert len(unlocked) == len(set(unlocked))
    assert len(unlocked) == 2


def test_terminated_summary_distinguishes_exit_evaluation_from_official_final_unlock():
    from app.main import build_activity_catalog
    from src.learner.eligibility import get_eligible_activities

    state = initialize_learner_state("TERM-SUM")
    state["learning_status"] = "terminated"
    state["learning_attempt_count"] = 60
    state["termination_reason"] = "activity_budget_exhausted"

    lessons = get_lessons()
    exercises = get_exercises()
    eligible = get_eligible_activities(build_activity_catalog(lessons, exercises), state, lessons=lessons)
    summary = generate_progress_summary(state, get_topics(), lessons, exercises, eligible)

    assert summary["final_unlocked"] is False
    assert summary["exit_evaluation_available"] is True
    assert summary["exit_evaluation"] == "Available"


def test_all_streamlit_pages_render_without_exception():
    from streamlit.testing.v1 import AppTest

    for page_rel in ("app/main.py", "app/pages/progress_dashboard.py", "app/pages/assessment_demo.py"):
        at = AppTest.from_file(str(ROOT / page_rel)).run(timeout=15)
        assert not at.exception, page_rel
