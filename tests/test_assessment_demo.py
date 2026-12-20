"""Regression tests for Fix 1: Assessment & Scoring Demo page."""

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.pages.assessment_demo import (  # noqa: E402
    complete_eligible_lesson,
    get_eligible_assessment_options,
    get_safe_student_questions,
    load_or_initialize_demo_state,
    reset_demo_state,
    submit_assessment_attempt,
)
from src.common.constants import SKILL_IDS  # noqa: E402
from src.common.schemas import DuplicateAttemptError  # noqa: E402
from src.content.content_bank import get_exercises, get_internal_question, get_lessons  # noqa: E402


def test_student_views_in_demo_omit_answer_keys():
    for assessment_id in ("DIAG001", "PRAC001", "FINAL001"):
        questions = get_safe_student_questions(assessment_id)
        assert questions
        for q in questions:
            assert "correct_answer" not in q
            assert "explanation" not in q


def test_demo_diagnostic_scoring_updates_state_persists_and_prevents_duplicates(
    tmp_path,
):
    state, state_path = load_or_initialize_demo_state("DEMO-T1", base_dir=tmp_path)

    # Diagnostic supports MCQ, numeric, and code_trace questions.
    diag_questions = get_safe_student_questions("DIAG001")
    assert {q["question_type"] for q in diag_questions} == {
        "mcq",
        "numeric",
        "code_trace",
    }

    answers = {
        q["question_id"]: get_internal_question(q["question_id"])["correct_answer"]
        for q in diag_questions
    }
    outcome = submit_assessment_attempt(state, "DIAG001", answers, state_path)

    assert outcome["attempt_id"].startswith("ATT-DEMO-T1-")
    assert outcome["score_result"]["normalized_score"] == 1.0
    assert outcome["feedback"]["mode"] == "per_question"
    assert len(outcome["feedback"]["items"]) == 9
    assert all(item["correct"] is True for item in outcome["feedback"]["items"])

    updated = outcome["state"]
    assert updated["persistence"]["persisted"] is True
    for skill in SKILL_IDS:
        assert updated["skills"][skill]["has_evidence"] is True
        assert updated["skills"][skill]["mastery"] > 0.5
    assert outcome["summary"]["evidence_based_overall_mastery"] is not None

    # Diagnostic is single-attempt: cannot submit again.
    with pytest.raises(ValueError, match="not currently eligible"):
        submit_assessment_attempt(updated, "DIAG001", answers, state_path)


def test_demo_lesson_practice_and_final_aggregate_feedback_flow(tmp_path):
    state, state_path = load_or_initialize_demo_state("DEMO-T2", base_dir=tmp_path)

    # Initially practice is locked until LES001 is completed.
    initial_ids = {item["assessment_id"] for item in get_eligible_assessment_options(state)}
    assert "DIAG001" in initial_ids
    assert "PRAC001" not in initial_ids

    # Complete diagnostic with full marks (Beta mastery = 2/3 = 0.667; still < 0.70).
    diag_answers = {
        f"DG{i:03d}": get_internal_question(f"DG{i:03d}")["correct_answer"]
        for i in range(1, 10)
    }
    state = submit_assessment_attempt(state, "DIAG001", diag_answers, state_path)["state"]

    # Complete each skill's lessons + 2 exercises in prerequisite order to unlock next topic & final.
    lessons_by_skill = {
        skill: [le for le in get_lessons() if le["skill_id"] == skill]
        for skill in SKILL_IDS
    }
    exercises_by_skill = {
        skill: [ex for ex in get_exercises() if ex["skill_id"] == skill][:2]
        for skill in SKILL_IDS
    }

    for skill in SKILL_IDS:
        for lesson in lessons_by_skill[skill]:
            state = complete_eligible_lesson(state, lesson["lesson_id"], state_path)
        for ex in exercises_by_skill[skill]:
            for qid in ex["question_ids"]:
                prac_id = f"PRAC{int(qid[2:]):03d}"
                ans = {qid: get_internal_question(qid)["correct_answer"]}
                state = submit_assessment_attempt(state, prac_id, ans, state_path)["state"]

    assert "PRAC001" in {item["assessment_id"] for item in get_eligible_assessment_options(state)}
    assert "FINAL001" in {item["assessment_id"] for item in get_eligible_assessment_options(state)}

    final_answers = {
        f"FN{i:03d}": get_internal_question(f"FN{i:03d}")["correct_answer"]
        for i in range(1, 13)
    }
    final_outcome = submit_assessment_attempt(state, "FINAL001", final_answers, state_path)
    assert final_outcome["feedback"]["mode"] == "aggregate_only"
    agg = final_outcome["feedback"]["summary"]
    assert agg["passed"] is True
    assert agg["completion"] is True
    assert "correct_answer" not in agg
    assert "explanation" not in agg


def test_demo_duplicate_attempt_id_raises_without_state_change(tmp_path):
    state, state_path = load_or_initialize_demo_state("DEMO-DUP", base_dir=tmp_path)
    state = complete_eligible_lesson(state, "LES001", state_path)
    existing_attempt_id = state["attempt_history"][0]["attempt_id"]
    with pytest.raises(DuplicateAttemptError):
        submit_assessment_attempt(
            state,
            "PRAC001",
            {"PR001": "Integer"},
            state_path,
            attempt_id=existing_attempt_id,
        )


def test_streamlit_assessment_demo_ui_renders_and_scores(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PLS_DEMO_STATE_DIR", str(tmp_path))
    reset_demo_state("DEMO001", base_dir=tmp_path)

    at_main = AppTest.from_file(str(ROOT / "app" / "main.py")).run(timeout=15)
    assert not at_main.exception

    at = AppTest.from_file(str(ROOT / "app" / "pages" / "assessment_demo.py")).run(timeout=15)
    assert not at.exception

    # Before submission, internal explanations must not appear anywhere on screen.
    rendered_text = "\n".join(el.value for el in list(at.markdown) + list(at.caption) + list(at.text))
    assert "'Nada' is text in quotes" not in rendered_text

    # Fill the first 3 diagnostic questions by key and submit.
    q1_radio = next(r for r in at.radio if (r.key or "").endswith("_DG001"))
    q2_input = next(t for t in at.text_input if (t.key or "").endswith("_DG002"))
    q3_radio = next(r for r in at.radio if (r.key or "").endswith("_DG003"))
    q1_radio.set_value("String")
    q2_input.set_value("8")
    q3_radio.set_value("my_name")
    submit_btn = next(b for b in at.button if "Submit & Score" in b.label)
    submit_btn.click().run(timeout=15)

    assert not at.exception
    success_msgs = [el.value for el in at.success]
    assert any("Scored and persisted attempt" in msg for msg in success_msgs)
    assert any("DG001" in msg and "Correct!" in msg for msg in success_msgs)
