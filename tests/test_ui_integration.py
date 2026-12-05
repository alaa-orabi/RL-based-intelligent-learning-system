"""Phase 5: Cross-page dynamic UI integration and mandatory acceptance scenarios."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.pages.assessment_demo import (  # noqa: E402
    complete_eligible_lesson,
    submit_assessment_attempt,
)
from app.pages.progress_dashboard import classify_attempt_history  # noqa: E402
from app.ui.state_manager import (  # noqa: E402
    commit_learner_state,
    compute_learner_snapshot,
    create_new_demo_learner,
    get_active_learner_state,
)
from src.api import (  # noqa: E402
    generate_attempt_id,
    get_exercises,
    get_internal_question,
    get_lessons,
    get_student_questions,
    get_topics,
    update_learner_state,
)
from src.common.constants import SKILL_IDS  # noqa: E402


def _all_rendered_text(at) -> str:
    parts = []
    for attr in ("markdown", "caption", "text", "info", "warning", "error", "success"):
        parts.extend(str(el.value) for el in getattr(at, attr, []))
    return "\n".join(parts)


def test_scenario_a_new_learner_shows_not_yet_assessed_and_locked_final(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    create_new_demo_learner("NEW-UI-01", base_dir=tmp_path)

    snap = compute_learner_snapshot("NEW-UI-01", base_dir=tmp_path)
    summary = snap["summary"]
    assert summary["overall_mastery_has_evidence"] is False
    assert summary["evidence_based_overall_mastery"] is None
    assert summary["completed_learning_activities"] == 0
    assert summary["activity_budget"]["used"] == 0
    assert len(summary["knowledge_gaps"]) == 3
    assert summary["final_unlocked"] is False

    # Home page reflects dynamic curriculum counts and zero-evidence learner.
    at_home = AppTest.from_file(str(ROOT / "app" / "main.py")).run(timeout=15)
    assert not at_home.exception
    home_txt = _all_rendered_text(at_home)
    assert str(len(get_topics())) in home_txt
    assert str(len(get_lessons())) in home_txt
    assert str(len(get_exercises())) in home_txt
    assert str(len(get_student_questions("diagnostic"))) in home_txt
    assert "Not yet assessed" in home_txt
    assert "Recommended Next Activity" in home_txt


def test_scenario_b_and_e_assessment_updates_standalone_dashboard_and_survives_restart(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    state, state_path, _ = create_new_demo_learner("SCEN-B", base_dir=tmp_path)

    # Complete LES001 and submit PRAC001 correctly -> updates mastery, gaps, budget.
    state = complete_eligible_lesson(state, "LES001", state_path)
    q1 = get_internal_question("PR001")
    outcome = submit_assessment_attempt(
        state, "PRAC001", {"PR001": q1["correct_answer"]}, state_path
    )
    assert outcome["score_result"]["percentage"] == 100.0
    vt_delta = next(d for d in outcome["mastery_deltas"] if d["skill_id"] == "variables_types")
    assert vt_delta["before_has_evidence"] is False
    assert vt_delta["after_has_evidence"] is True
    assert vt_delta["after_pct"] > 50.0
    assert vt_delta["delta_pp"] > 0.0

    # Simulate app restart: fresh AppTest loads persisted SCEN-B on Progress Dashboard.
    at_dash = AppTest.from_file(str(ROOT / "app" / "pages" / "progress_dashboard.py")).run(timeout=15)
    assert not at_dash.exception
    sb_select = next(s for s in at_dash.selectbox if (s.key or "").startswith("sidebar_learner_select"))
    sb_select.set_value("SCEN-B").run(timeout=15)
    assert not at_dash.exception

    dash_txt = _all_rendered_text(at_dash)
    assert "SCEN-B" in dash_txt
    assert "66.7%" in dash_txt  # (1 + 1) / (1 + 1 + 1) = 66.7%
    assert len(at_dash.dataframe) == 1
    hist_df = at_dash.dataframe[0].value
    assert "PRAC001" in hist_df["Assessment ID"].tolist()
    assert any("Identify the Data Type" in title for title in hist_df["Activity Title"].tolist())


def test_scenario_c_incorrect_answer_lowers_mastery_on_dashboard(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    state, state_path, _ = create_new_demo_learner("SCEN-C", base_dir=tmp_path)
    state = complete_eligible_lesson(state, "LES001", state_path)

    outcome = submit_assessment_attempt(
        state, "PRAC001", {"PR001": "WrongAnswer"}, state_path
    )
    assert outcome["score_result"]["percentage"] == 0.0
    vt_delta = next(d for d in outcome["mastery_deltas"] if d["skill_id"] == "variables_types")
    assert vt_delta["after_pct"] < 50.0
    assert vt_delta["delta_pp"] < 0.0
    assert vt_delta["after_status"] == "Weak"

    at_dash = AppTest.from_file(str(ROOT / "app" / "pages" / "progress_dashboard.py")).run(timeout=15)
    sb_select = next(s for s in at_dash.selectbox if (s.key or "").startswith("sidebar_learner_select"))
    sb_select.set_value("SCEN-C").run(timeout=15)
    assert not at_dash.exception
    dash_txt = _all_rendered_text(at_dash)
    assert "33.3%" in dash_txt
    assert "Weak" in dash_txt


def test_scenario_d_learner_switching_and_cross_page_selection_persistence(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))

    at_home = AppTest.from_file(str(ROOT / "app" / "main.py")).run(timeout=15)
    sb_select = next(s for s in at_home.selectbox if (s.key or "").startswith("sidebar_learner_select"))
    sb_select.set_value("STU002").run(timeout=15)
    assert at_home.session_state["selected_learner_id"] == "STU002"
    home_txt_2 = _all_rendered_text(at_home)
    assert "STU002" in home_txt_2
    assert "20.0%" in home_txt_2  # STU002 overall evidenced mastery (30+20+10)/3

    # Switch back to STU001 — isolated zero-evidence state.
    sb_select2 = next(s for s in at_home.selectbox if (s.key or "").startswith("sidebar_learner_select"))
    sb_select2.set_value("STU001").run(timeout=15)
    assert at_home.session_state["selected_learner_id"] == "STU001"
    home_txt_1 = _all_rendered_text(at_home)
    assert "STU001 has not started yet" in home_txt_1


def test_scenario_f_official_final_and_termination_exit_evaluation_on_dashboard(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))

    # 1) Complete official final cleanly.
    s_fin, p_fin, _ = create_new_demo_learner("SCEN-FIN", base_dir=tmp_path)
    for skill in SKILL_IDS:
        for lesson in [le for le in get_lessons() if le["skill_id"] == skill]:
            s_fin = complete_eligible_lesson(s_fin, lesson["lesson_id"], p_fin)
        for ex in [ex for ex in get_exercises() if ex["skill_id"] == skill][:2]:
            for qid in ex["question_ids"]:
                prac_id = f"PRAC{int(qid[2:]):03d}"
                s_fin = submit_assessment_attempt(
                    s_fin, prac_id, {qid: get_internal_question(qid)["correct_answer"]}, p_fin
                )["state"]
    final_ans = {f"FN{i:03d}": get_internal_question(f"FN{i:03d}")["correct_answer"] for i in range(1, 13)}
    fin_out = submit_assessment_attempt(s_fin, "FINAL001", final_ans, p_fin)
    assert fin_out["state"]["course_completed"] is True

    # 2) Terminated learner with passing exit evaluation.
    s_term, p_term, _ = create_new_demo_learner("SCEN-TERM", base_dir=tmp_path)
    s_term = complete_eligible_lesson(s_term, "LES001", p_term)
    for _ in range(59):
        s_term = submit_assessment_attempt(s_term, "PRAC001", {"PR001": "Wrong"}, p_term)["state"]
    assert s_term["learning_status"] == "terminated"
    exit_out = submit_assessment_attempt(
        s_term, "FINAL001", final_ans, p_term, assessment_mode="exit_evaluation"
    )
    assert exit_out["state"]["course_completed"] is False

    at_dash = AppTest.from_file(str(ROOT / "app" / "pages" / "progress_dashboard.py")).run(timeout=15)
    sb = next(s for s in at_dash.selectbox if (s.key or "").startswith("sidebar_learner_select"))
    sb.set_value("SCEN-FIN").run(timeout=15)
    assert "Official course completion achieved." in _all_rendered_text(at_dash)

    sb2 = next(s for s in at_dash.selectbox if (s.key or "").startswith("sidebar_learner_select"))
    sb2.set_value("SCEN-TERM").run(timeout=15)
    term_txt = _all_rendered_text(at_dash)
    assert "Learning terminated" in term_txt
    assert "Exit evaluation only" in term_txt
    assert "Course completion: Incomplete" in term_txt


def test_rerun_after_submission_does_not_duplicate_attempts(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    create_new_demo_learner("RERUN-UI", base_dir=tmp_path)

    at = AppTest.from_file(str(ROOT / "app" / "pages" / "assessment_demo.py")).run(timeout=15)
    sb = next(s for s in at.selectbox if (s.key or "").startswith("sidebar_learner_select"))
    sb.set_value("RERUN-UI").run(timeout=15)

    q1 = next(r for r in at.radio if (r.key or "").endswith("_DG001"))
    q1.set_value("String")
    submit_btn = next(b for b in at.button if "Submit & Score" in b.label)
    submit_btn.click().run(timeout=15)
    assert not at.exception

    # Rerunning the page after submission must keep DIAG001 single-attempt (1 attempt in history).
    at.run(timeout=15)
    assert not at.exception
    state_after, _, _ = get_active_learner_state("RERUN-UI", base_dir=tmp_path)
    assert len(state_after["attempt_history"]) == 1
    assert state_after["learning_attempt_count"] == 0  # diagnostic does not consume budget


def test_step_by_step_navigation_preserves_answers_and_retake_does_not_inflate_completion(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    state, state_path, _ = create_new_demo_learner("STEP-UI", base_dir=tmp_path)
    state = complete_eligible_lesson(state, "LES001", state_path)

    # Complete EX001 via PRAC001 + PRAC002, then retake PRAC001.
    q1 = get_internal_question("PR001")
    q2 = get_internal_question("PR002")
    s1 = submit_assessment_attempt(state, "PRAC001", {"PR001": q1["correct_answer"]}, state_path)["state"]
    s2 = submit_assessment_attempt(s1, "PRAC002", {"PR002": q2["correct_answer"]}, state_path)["state"]
    assert s2["completed_exercises"] == ["EX001"]
    s3 = submit_assessment_attempt(s2, "PRAC001", {"PR001": "Wrong"}, state_path)["state"]
    assert s3["completed_exercises"] == ["EX001"]
    assert s3["learning_attempt_count"] == 4  # 1 lesson + 3 practice attempts

    # Step-by-step navigation on DIAG001 preserves answer before submit without scoring.
    at = AppTest.from_file(str(ROOT / "app" / "pages" / "assessment_demo.py")).run(timeout=15)
    sb = next(s for s in at.selectbox if (s.key or "").startswith("sidebar_learner_select"))
    sb.set_value("STEP-UI").run(timeout=15)
    nav_radio = next(r for r in at.radio if (r.key or "").startswith("nav_mode::STEP-UI::DIAG001"))
    nav_radio.set_value("Step-by-Step").run(timeout=15)
    q1_radio = next(r for r in at.radio if (r.key or "").endswith("_DG001"))
    q1_radio.set_value("String")
    next_btn = next(b for b in at.button if b.label == "Next Question")
    next_btn.click().run(timeout=15)
    assert not at.exception
    assert "Question 2 of 9" in _all_rendered_text(at)
    # Navigating did NOT submit or consume attempts.
    still_state, _, _ = get_active_learner_state("STEP-UI", base_dir=tmp_path)
    assert still_state["learning_attempt_count"] == 4


def test_history_classification_scoped_filters_and_persisted_feedback_after_restart(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    state, state_path, _ = create_new_demo_learner("HIST-CLS", base_dir=tmp_path)
    state = complete_eligible_lesson(state, "LES001", state_path)

    q1 = get_internal_question("PR001")
    q2 = get_internal_question("PR002")
    s1 = submit_assessment_attempt(state, "PRAC001", {"PR001": q1["correct_answer"]}, state_path)["state"]
    s2 = submit_assessment_attempt(s1, "PRAC002", {"PR002": q2["correct_answer"]}, state_path)["state"]
    s3 = submit_assessment_attempt(s2, "PRAC001", {"PR001": "Wrong"}, state_path)["state"]

    # Unit verification of authoritative completion_attempt_id classification:
    # attempt 1: LES001 -> First Completion
    # attempt 2: PRAC001 (partial EX001) -> Attempt Only (NOT completed!)
    # attempt 3: PRAC002 (completes EX001) -> First Completion
    # attempt 4: PRAC001 retake -> Practice Retake
    cls_map = classify_attempt_history(s3)
    att_ids = [item["attempt_id"] for item in s3["attempt_history"]]
    assert [cls_map[aid] for aid in att_ids] == [
        "First Completion",
        "Attempt Only",
        "First Completion",
        "Practice Retake",
    ]

    # Verify standalone Progress Dashboard shows exact labels & learner-scoped filter keys.
    at_dash = AppTest.from_file(str(ROOT / "app" / "pages" / "progress_dashboard.py")).run(timeout=15)
    sb = next(s for s in at_dash.selectbox if (s.key or "").startswith("sidebar_learner_select"))
    sb.set_value("HIST-CLS").run(timeout=15)
    assert not at_dash.exception
    hist_df = at_dash.dataframe[0].value
    assert list(hist_df.sort_values("Attempt #")["Completion"]) == [
        "First Completion",
        "Attempt Only",
        "First Completion",
        "Practice Retake",
    ]
    filter_keys = {s.key for s in at_dash.selectbox if s.key}
    assert "hist_type::HIST-CLS" in filter_keys
    assert "hist_skill::HIST-CLS" in filter_keys
    assert "hist_act::HIST-CLS" in filter_keys
    assert "hist_sort::HIST-CLS" in filter_keys

    # Switching learner switches filter widget keys cleanly without leaking old filter selections.
    sb2 = next(s for s in at_dash.selectbox if (s.key or "").startswith("sidebar_learner_select"))
    sb2.set_value("STU002").run(timeout=15)
    assert not at_dash.exception
    filter_keys_2 = {s.key for s in at_dash.selectbox if s.key}
    assert "hist_type::STU002" in filter_keys_2

    # Fresh AppTest on assessment_demo recovers persisted verified feedback after simulated restart!
    at_demo = AppTest.from_file(str(ROOT / "app" / "pages" / "assessment_demo.py")).run(timeout=15)
    sb_demo = next(s for s in at_demo.selectbox if (s.key or "").startswith("sidebar_learner_select"))
    sb_demo.set_value("HIST-CLS").run(timeout=15)
    assert not at_demo.exception
    demo_text = _all_rendered_text(at_demo)
    assert "Recovered verified submission" in demo_text
    assert "PRAC001" in demo_text
    assert "No assessment submitted" not in demo_text
    # Persisted skill card displays genuine mastery_status (not 'Not yet assessed' when evidenced).
    assert "Developing" in demo_text


def test_pre_completion_practice_retake_classified_correctly(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    state, state_path, _ = create_new_demo_learner("PRE-RETAKE", base_dir=tmp_path)
    state = complete_eligible_lesson(state, "LES001", state_path)

    # Retake PRAC001 BEFORE EX001 is completed (PRAC002 not yet submitted).
    q1 = get_internal_question("PR001")
    q2 = get_internal_question("PR002")
    s1 = submit_assessment_attempt(state, "PRAC001", {"PR001": "Wrong"}, state_path)["state"]
    assert s1["completed_exercises"] == []
    s2 = submit_assessment_attempt(s1, "PRAC001", {"PR001": q1["correct_answer"]}, state_path)["state"]
    assert s2["completed_exercises"] == []
    assert s2["learning_attempt_count"] == 3  # 1 lesson + 2 PRAC001 submissions

    # Pre-completion classification must show Attempt Only then Practice Retake.
    cls_before = classify_attempt_history(s2)
    att_ids_before = [item["attempt_id"] for item in s2["attempt_history"]]
    assert [cls_before[aid] for aid in att_ids_before] == [
        "First Completion",
        "Attempt Only",
        "Practice Retake",
    ]

    # Now submit PRAC002 to complete EX001 cleanly once.
    s3 = submit_assessment_attempt(s2, "PRAC002", {"PR002": q2["correct_answer"]}, state_path)["state"]
    assert s3["completed_exercises"] == ["EX001"]
    assert s3["learning_attempt_count"] == 4

    at_dash = AppTest.from_file(str(ROOT / "app" / "pages" / "progress_dashboard.py")).run(timeout=15)
    sb = next(s for s in at_dash.selectbox if (s.key or "").startswith("sidebar_learner_select"))
    sb.set_value("PRE-RETAKE").run(timeout=15)
    assert not at_dash.exception
    hist_df = at_dash.dataframe[0].value.sort_values("Attempt #")
    assert list(hist_df["Completion"]) == [
        "First Completion",
        "Attempt Only",
        "Practice Retake",
        "First Completion",
    ]


def test_cross_page_navigation_home_assessment_dashboard_home_preserves_state_and_isolation(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    create_new_demo_learner("NAV-DEMO", base_dir=tmp_path)

    # 1. Start on Home, select NAV-DEMO.
    at = AppTest.from_file(str(ROOT / "app" / "main.py")).run(timeout=15)
    assert not at.exception
    sb_home = next(s for s in at.selectbox if (s.key or "").startswith("sidebar_learner_select"))
    sb_home.set_value("NAV-DEMO").run(timeout=15)
    assert at.session_state["selected_learner_id"] == "NAV-DEMO"

    # 2. Navigate Home -> Assessment & Scoring Demo (learner stays NAV-DEMO, 0 attempts spent).
    at = at.switch_page("pages/assessment_demo.py").run(timeout=15)
    assert not at.exception
    assert at.session_state["selected_learner_id"] == "NAV-DEMO"
    pre_state, _, _ = get_active_learner_state("NAV-DEMO", base_dir=tmp_path)
    assert pre_state["learning_attempt_count"] == 0
    assert len(pre_state["attempt_history"]) == 0

    # Answer DIAG001 question DG001 correctly and submit inside the UI.
    q1 = next(r for r in at.radio if (r.key or "").endswith("_DG001"))
    q1.set_value("String")
    submit_btn = next(b for b in at.button if "Submit & Score" in b.label)
    submit_btn.click().run(timeout=15)
    assert not at.exception

    # 3. Navigate Assessment Demo -> Learner Progress Dashboard (immediately reflects DIAG001).
    at = at.switch_page("pages/progress_dashboard.py").run(timeout=15)
    assert not at.exception
    assert at.session_state["selected_learner_id"] == "NAV-DEMO"
    dash_txt = _all_rendered_text(at)
    assert "NAV-DEMO" in dash_txt
    assert len(at.dataframe) == 1
    assert "DIAG001" in at.dataframe[0].value["Activity ID"].tolist()

    # Check isolation: switch to STU001 on dashboard -> zero evidence, no NAV-DEMO leakage.
    sb_dash = next(s for s in at.selectbox if (s.key or "").startswith("sidebar_learner_select"))
    sb_dash.set_value("STU001").run(timeout=15)
    assert not at.exception
    stu_txt = _all_rendered_text(at)
    assert "No learning history recorded" in stu_txt

    # Switch back to NAV-DEMO and verify nothing reset, then navigate back -> Home.
    sb_dash2 = next(s for s in at.selectbox if (s.key or "").startswith("sidebar_learner_select"))
    sb_dash2.set_value("NAV-DEMO").run(timeout=15)
    at = at.switch_page("main.py").run(timeout=15)
    assert not at.exception
    assert at.session_state["selected_learner_id"] == "NAV-DEMO"
    home_after_txt = _all_rendered_text(at)
    assert "NAV-DEMO has not started yet" not in home_after_txt

    post_state, _, _ = get_active_learner_state("NAV-DEMO", base_dir=tmp_path)
    assert len(post_state["attempt_history"]) == 1
    assert post_state["learning_attempt_count"] == 0  # diagnostic + navigation consumed 0 budget
