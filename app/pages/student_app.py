"""Person 6: Student Learning App.

Guided screens for one learner:
  1. Goal selection   2. Diagnostic   3. Recommendation
  4. Lesson / Exercise (repeat 3-4)   5. Final assessment

All logic lives in `app/student_flow.py`; this file only renders screens.
Every submission is persisted through Person 1/2's API, so the results appear
in the Learner Progress Dashboard immediately.
"""

from __future__ import annotations

import html
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st  # noqa: E402

from app.pages.assessment_demo import get_safe_student_questions  # noqa: E402
from app.student_flow import (  # noqa: E402
    GOAL_OPTIONS,
    POLICY_OPTIONS,
    SKILL_LABELS,
    current_stage,
    diagnostic_gaps,
    diagnostic_result,
    exercise_questions,
    get_exercise,
    get_lesson,
    load_policy,
    next_recommendation,
    perform_recommendation,
    submit_diagnostic,
    topic_title,
)
from app.ui.state_manager import render_shared_sidebar  # noqa: E402
from app.ui.theme import (  # noqa: E402
    inject_global_styles,
    render_kpi_grid,
    render_page_header,
    render_section_header,
    status_badge_html,
)
from src.common.constants import (  # noqa: E402
    DIAGNOSTIC_ASSESSMENT_ID,
    FINAL_ASSESSMENT_ID,
    MAX_LEARNING_ACTIVITY_ATTEMPTS,
    SKILL_IDS,
)
from src.api import get_feedback  # noqa: E402
from src.common.schemas import (  # noqa: E402
    DuplicateActivityError,
    DuplicateAttemptError,
    SubmissionNotVerifiedError,
)

STAGES = ("Goal", "Diagnostic", "Learn", "Final")


# --------------------------------------------------------------------------- helpers
def _key(learner_id: str, name: str) -> str:
    return f"p6::{learner_id}::{name}"


def _render_stepper(active: int) -> None:
    parts = []
    for index, label in enumerate(STAGES):
        tone = "success" if index < active else ("accent" if index == active else "neutral")
        parts.append(status_badge_html(f"{index + 1}. {label}", tone))
    st.markdown(" &nbsp;→&nbsp; ".join(parts), unsafe_allow_html=True)


def _question_input(question: dict, form_key: str):
    """Render one student-safe question and return the typed answer."""
    st.markdown(f"**{html.escape(question['question_id'])}.** {html.escape(question['question_text'])}")
    if question.get("code_snippet"):
        st.code(question["code_snippet"], language="python")
    widget_key = f"{form_key}::{question['question_id']}"
    if question["question_type"] == "mcq":
        return st.radio("Choose one", question["options"], index=None, key=widget_key,
                        label_visibility="collapsed")
    return st.text_input("Your answer", key=widget_key, label_visibility="collapsed",
                         placeholder="Type the value or output")


def _answers_form(questions: list[dict], form_key: str, submit_label: str) -> dict | None:
    with st.form(form_key):
        answers = {q["question_id"]: _question_input(q, form_key) for q in questions}
        submitted = st.form_submit_button(submit_label, type="primary")
    if not submitted:
        return None
    return {qid: ("" if value is None else value) for qid, value in answers.items()}


def _skill_scores_line(skill_scores: dict) -> str:
    return " · ".join(
        f"{SKILL_LABELS.get(skill, skill)}: {float(skill_scores.get(skill, 0.0)) * 100:.0f}%"
        for skill in SKILL_IDS if skill in skill_scores
    )


def _show_last_result(learner_id: str) -> None:
    last = st.session_state.pop(_key(learner_id, "last_result"), None)
    if not last:
        return
    kind = last["kind"]
    if kind == "lesson":
        st.success(f"Lesson completed: {last['title']}.")
    elif kind in ("exercise", "challenge", "checkpoint"):
        st.success(
            f"{kind.title()} submitted: {last['title']} · score {last['score'] * 100:.0f}%"
        )
        for item in last.get("feedback", []):
            mark = "✅" if item.get("correct") else "❌"
            st.markdown(f"{mark} **{item['question_id']}**")
    elif kind == "diagnostic":
        st.success(f"Diagnostic submitted · overall {last['score'] * 100:.1f}%")


def _record_recommendation(learner_id: str, recommendation: dict, policy_label: str, score) -> None:
    log = st.session_state.setdefault(_key(learner_id, "log"), [])
    log.append({
        "#": len(log) + 1,
        "activity": recommendation["action_id"],
        "type": recommendation["action_type"],
        "skill": SKILL_LABELS.get(recommendation["skill_id"], "All skills"),
        "policy": policy_label,
        "score": "-" if score is None else f"{score * 100:.0f}%",
    })


# --------------------------------------------------------------------------- screens
def _render_goal_screen(learner_id: str) -> tuple[list[str], str]:
    render_section_header("1. Your learning goal", "Pick the skills you want to focus on and the recommender to use.")
    col_goal, col_policy = st.columns([2, 1])
    with col_goal:
        labels = st.multiselect(
            "Learning goal (skills)",
            options=list(GOAL_OPTIONS),
            default=st.session_state.get(_key(learner_id, "goal_default"), list(GOAL_OPTIONS)),
            key=_key(learner_id, "goal_labels"),
            help="Recommendations first cover the lessons and exercises of these skills that you "
                 "have not done yet, then the rest of the course. Prerequisites and the 60-attempt "
                 "budget still apply, and the final always covers all skills.",
        )
    with col_policy:
        policy_label = st.selectbox("Recommender", list(POLICY_OPTIONS), key=_key(learner_id, "policy"))
    goals = [GOAL_OPTIONS[label] for label in labels]
    return goals, policy_label


def _render_diagnostic_screen(state: dict, state_path: Path) -> None:
    render_section_header(
        "2. Diagnostic assessment",
        "9 short questions (3 per skill) estimate your starting level. Single attempt.",
    )
    questions = get_safe_student_questions(DIAGNOSTIC_ASSESSMENT_ID)
    answers = _answers_form(questions, _key(state["learner_id"], "diag_form"), "Submit diagnostic")
    if answers is None:
        return
    try:
        outcome = submit_diagnostic(state, answers, state_path)
    except (ValueError, DuplicateAttemptError, DuplicateActivityError) as exc:
        st.error(str(exc))
        return
    st.session_state[_key(state["learner_id"], "last_result")] = {
        "kind": "diagnostic", "score": outcome["score_result"]["normalized_score"],
    }
    st.rerun()


def _render_diagnostic_summary(state: dict) -> None:
    diagnostic = diagnostic_result(state)
    if not diagnostic:
        return
    attempt = next(
        (a for a in state["attempt_history"] if a.get("assessment_id") == "DIAG001"), {}
    )
    snapshot = attempt.get("mastery_after", {})
    from src.content.settings import curriculum_settings

    threshold = curriculum_settings()["mastery_threshold"]
    gaps = (
        [s for s, v in snapshot.items() if v is None or v < threshold]
        if snapshot
        else diagnostic_gaps(diagnostic, threshold)
    )
    gap_text = ", ".join(SKILL_LABELS[g] for g in gaps) if gaps else "none"
    st.markdown(
        f"**Diagnostic:** {diagnostic['score'] * 100:.1f}% overall · "
        f"{_skill_scores_line(diagnostic['skill_scores'])}  \n**Starting gaps:** {gap_text}"
    )


def _render_activity_screen(
    state: dict,
    state_path: Path,
    recommendation: dict,
    policy_label: str,
) -> None:
    learner_id = state["learner_id"]
    kind = recommendation["action_type"]
    form_key = _key(
        learner_id,
        f"form::{recommendation['action_id']}::{state['learning_attempt_count']}",
    )

    def run(answers: dict | None) -> None:
        try:
            result = perform_recommendation(
                state, recommendation, state_path, answers=answers
            )
        except (ValueError, DuplicateAttemptError, DuplicateActivityError) as exc:
            st.error(str(exc))
            return
        _record_recommendation(
            learner_id, recommendation, policy_label, result["score"]
        )
        payload = {
            "kind": result["kind"],
            "title": recommendation["title"],
            "score": result["score"],
        }
        if result["kind"] == "exercise":
            # Per-question feedback from the verified, persisted submissions of this exercise.
            new_state = result["state"]
            count = int(result.get("questions_submitted", 0))
            attempts = new_state["attempt_history"][-count:] if count else []
            feedback = []
            for attempt in attempts:
                for qid in attempt.get("submitted_answers") or {}:
                    try:
                        verified = get_feedback(
                            learner_id,
                            attempt["assessment_id"],
                            attempt["attempt_id"],
                            qid,
                            new_state,
                        )
                        feedback.append(
                            {"question_id": qid, "correct": verified["correct"]}
                        )
                    except (ValueError, KeyError, SubmissionNotVerifiedError):
                        continue  # display only; never block the learning flow
            payload["feedback"] = feedback
        st.session_state[_key(learner_id, "last_result")] = payload
        st.rerun()

    if kind == "lesson":
        lesson = get_lesson(recommendation["content_id"])
        render_section_header(
            f"Lesson · {lesson['title']}",
            f"{topic_title(lesson['skill_id'])} · about {lesson['estimated_minutes']} min",
        )
        st.markdown(
            "**You will learn to:** " + "; ".join(lesson["learning_objectives"])
        )
        st.write(lesson["content"])
        for example in lesson.get("examples", []):
            st.code(example["code"], language="python")
            st.caption(example.get("explanation", ""))
        if st.button("I finished this lesson", type="primary", key=f"{form_key}::done"):
            run(None)
    elif kind in ("challenge", "checkpoint"):
        from src.assessment.assessment_manager import get_assessment_questions

        st.subheader(recommendation["title"])
        questions = get_assessment_questions(
            recommendation["content_id"], student_view=True
        )
        answers = _answers_form(questions, form_key, f"Submit {kind}")
        if answers is not None:
            run(answers)
    elif kind in ("exercise", "practice_question"):
        exercise = get_exercise(recommendation["content_id"])
        retake = exercise["exercise_id"] in state.get("completed_exercises", [])
        render_section_header(
            f"Exercise · {exercise['title']}" + (" (practice again)" if retake else ""),
            f"{topic_title(exercise['skill_id'])} · {exercise['description']}",
        )
        answers = _answers_form(
            exercise_questions(exercise["exercise_id"]), form_key, "Submit exercise"
        )
        if answers is not None:
            run(answers)
    elif kind == "final":
        exit_mode = recommendation.get("assessment_mode") == "exit_evaluation"
        render_section_header(
            "5. Exit evaluation" if exit_mode else "5. Final assessment",
            "12 questions (4 per skill). Pass mark 70%. Single attempt; feedback is aggregate only.",
        )
        if exit_mode:
            st.warning(
                "Learning budget used up before the final unlocked. Passing the exit evaluation "
                "does not grant official course completion."
            )
        answers = _answers_form(
            get_safe_student_questions(FINAL_ASSESSMENT_ID),
            form_key,
            "Submit final assessment",
        )
        if answers is not None:
            run(answers)


def _render_finished(state: dict) -> None:
    final = state["final_assessment"]
    render_section_header("Final result", "Stored in your learner record and shown in the Progress Dashboard.")
    tone = "success" if final["passed"] else "danger"
    label = "Passed" if final["passed"] else "Not passed"
    st.markdown(status_badge_html(label, tone), unsafe_allow_html=True)
    render_kpi_grid([
        {"label": "Final score", "value": f"{final['percentage']:.1f}%", "sub": f"pass mark {final['threshold'] * 100:.0f}%"},
        {"label": "Mode", "value": final["mode"].replace("_", " "), "sub": "official final or exit evaluation"},
        {"label": "Course completed", "value": "Yes" if state.get("course_completed") else "No", "sub": "LO-01"},
        {"label": "Attempts used", "value": f"{state['learning_attempt_count']} / {MAX_LEARNING_ACTIVITY_ATTEMPTS}", "sub": "learning budget"},
    ])


def _render_history(state: dict) -> None:
    learner_id = state["learner_id"]
    with st.expander("Stored attempts (learner record)", expanded=False):
        rows = [
            {
                "attempt": a["attempt_id"],
                "activity": a["activity_id"],
                "assessment": a.get("assessment_id") or "-",
                "type": a["activity_type"],
                "skills": _skill_scores_line(a.get("skill_scores") or {}) or "-",
            }
            for a in state.get("attempt_history", [])
        ]
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch")
        else:
            st.caption("No attempts yet.")
    log = st.session_state.get(_key(learner_id, "log"))
    if log:
        with st.expander("Recommendations followed in this session", expanded=False):
            st.dataframe(log, hide_index=True, width="stretch")


def render_student_app() -> None:
    st.set_page_config(page_title="Student Learning App", page_icon="🎓", layout="wide")
    inject_global_styles()
    snapshot = render_shared_sidebar("student")
    state = snapshot["state"]
    state_path = snapshot["state_path"]
    learner_id = state["learner_id"]

    render_page_header(
        "Student Learning App",
        "Choose a goal and a starting point, then follow your recommendations through the final assessment.",
        eyebrow="Python Fundamentals",
    )
    from src.learner.privacy import NOTICE

    st.caption(NOTICE)
    _show_last_result(learner_id)

    stage = current_stage(state)
    _render_stepper({"diagnostic": 1, "learning": 2, "finished": 4}[stage])
    from app.ui.state_manager import commit_learner_state
    from src.learner.context import begin_default, with_context

    st.session_state.setdefault(
        _key(learner_id, "goal_default"),
        [
            label
            for label, sid in GOAL_OPTIONS.items()
            if sid in state.get("goals", list(SKILL_IDS))
        ],
    )
    goals, policy_label = _render_goal_screen(learner_id)
    with st.expander("Learning preferences"):
        saved = state.get("preferences", {})
        with st.form(_key(learner_id, "preferences")):
            paces = ["no preference", "quick", "steady"]
            formats = ["no preference", "practice", "reading"]
            pace = st.selectbox(
                "Preferred pace",
                paces,
                index=paces.index(saved.get("pace", "no preference")),
            )
            format_preference = st.selectbox(
                "Preferred activity",
                formats,
                index=formats.index(saved.get("format", "no preference")),
            )
            if st.form_submit_button("Save goals and preferences"):
                commit_learner_state(
                    with_context(state, goals, pace, format_preference), state_path
                )
                st.rerun()
    state = with_context(
        state,
        goals,
        saved.get("pace", "no preference"),
        saved.get("format", "no preference"),
    )

    if stage == "diagnostic":
        if st.button(
            "Begin with a default baseline", key=_key(learner_id, "default_baseline")
        ):
            commit_learner_state(begin_default(state), state_path)
            st.rerun()
        _render_diagnostic_screen(state, state_path)
        _render_history(state)
        return

    if state.get("onboarding") == "default":
        st.caption(
            "Default baseline selected. Each skill is marked Not yet assessed until scored evidence is available."
        )
    else:
        _render_diagnostic_summary(state)

    if stage == "finished":
        _render_finished(state)
        if st.button(
            "Open Learner Progress Dashboard", type="primary", key="p6_open_dashboard"
        ):
            st.switch_page("pages/progress_dashboard.py")
        _render_history(state)
        return

    policy, error = load_policy(policy_label)
    if policy is None:
        st.error(f"The recommender could not be loaded: {error}")
        return

    render_kpi_grid(
        [
            {
                "label": "Attempts used",
                "value": f"{state['learning_attempt_count']} / {MAX_LEARNING_ACTIVITY_ATTEMPTS}",
                "sub": "learning budget",
            },
            {
                "label": "Lessons done",
                "value": str(len(state.get("completed_lessons", []))),
                "sub": "of 9",
            },
            {
                "label": "Exercises done",
                "value": str(len(state.get("completed_exercises", []))),
                "sub": "of 12",
            },
            {
                "label": "Status",
                "value": state.get("learning_status", "active").title(),
                "sub": "learner",
            },
        ]
    )

    recommendation = next_recommendation(state, policy, goals)
    render_section_header(
        "3. Recommended next activity",
        f"Chosen by the {policy_label.lower()} from activities you are allowed to do now.",
    )
    if recommendation is None:
        st.info("No activity is available right now.")
        _render_history(state)
        return
    skill = SKILL_LABELS.get(recommendation["skill_id"], "All skills")
    st.markdown(
        f"**{html.escape(recommendation['title'])}** · {recommendation['action_type']} · {skill} "
        f"(`{recommendation['action_id']}`)"
    )
    if recommendation.get("recommended_by_educator"):
        st.info("Recommended by educator")
    from app.ui.recommendation import show_reason_panels

    show_reason_panels(recommendation, state)

    _render_activity_screen(state, state_path, recommendation, policy_label)
    _render_history(state)


render_student_app()
