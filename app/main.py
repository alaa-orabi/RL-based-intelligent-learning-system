"""Home page entry point for the Personalized Learning System."""

from __future__ import annotations

import html
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.pages.progress_dashboard import render_progress_dashboard  # noqa: E402
from app.ui.state_manager import (  # noqa: E402
    build_full_activity_catalog,
    compute_learner_snapshot,
    render_shared_sidebar,
)
from app.ui.theme import (  # noqa: E402
    PALETTE,
    inject_global_styles,
    mastery_badge_html,
    render_empty_state,
    render_kpi_grid,
    render_section_header,
    status_badge_html,
)
from src.content.settings import curriculum_settings
from src.api import (  # noqa: E402
    check_eligibility,
    get_exercises,
    get_learning_outcome,
    get_lessons,
    get_student_questions,
    get_topics,
)
from src.common.constants import (  # noqa: E402
    ALLOW_DIAGNOSTIC_RETAKE,
    ALLOW_FINAL_RETAKE,
    ALLOW_LESSON_REVIEWS,
    ALLOW_PRACTICE_RETAKES,
    FINAL_ASSESSMENT_UNLOCK_MODE,
    FINAL_FEEDBACK_MODE,
    FINAL_PASS_THRESHOLD,
    MASTERY_EVIDENCE_WEIGHT,
    MASTERY_PRIOR_ALPHA,
    MASTERY_PRIOR_BETA,
    MASTERY_THRESHOLD_DEVELOPING,
    MASTERY_THRESHOLD_PROFICIENT,
    MASTERY_THRESHOLD_WEAK,
    MAX_LEARNING_ACTIVITY_ATTEMPTS,
    MINIMUM_PRACTICE_PER_SKILL,
    PREREQUISITE_MASTERY_THRESHOLD,
)
from src.learner.state import final_completed  # noqa: E402
from src.rl import load_policy_safely, recommend_next_activity  # noqa: E402
from src.rl.policy import DEFAULT_POLICY_PATH  # noqa: E402


def build_activity_catalog(lessons: list[dict], exercises: list[dict]) -> list[dict]:
    """Return the canonical activity catalog (preserved for compatibility)."""
    return build_full_activity_catalog(lessons, exercises)


def show_progress_demo() -> None:
    """Compatibility wrapper rendering the active learner's progress dashboard."""
    import streamlit as st

    st.set_page_config(page_title="Learner Progress Dashboard", page_icon="📊", layout="wide")
    inject_global_styles()
    snapshot = render_shared_sidebar("progress")
    render_progress_dashboard(snapshot["summary"])


def _final_status_label(summary: dict) -> str:
    final = summary.get("final_assessment")
    if final:
        mode_name = (
            "Exit evaluation"
            if final.get("mode") == "exit_evaluation"
            else "Official Final"
        )
        outcome = "Passed" if final.get("passed") else "Not Passed"
        return f"{mode_name}: {outcome} ({final.get('percentage', 0.0):.1f}%)"
    if summary.get("final_unlocked"):
        return "Official Final Unlocked"
    if summary.get("exit_evaluation_available"):
        return "Exit Evaluation Available"
    return "Locked"


def _topic_status_badge(
    topic_completed: bool,
    any_lesson_eligible: bool,
    has_evidence: bool,
) -> tuple[str, str]:
    if topic_completed:
        return "Completed", "success"
    if any_lesson_eligible and has_evidence:
        return "Available", "accent"
    if any_lesson_eligible:
        return "Available · Not yet assessed", "neutral"
    return "Locked (Prerequisites)", "warning"


def main() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="Personalized Learning System",
        page_icon="🎓",
        layout="wide",
    )
    inject_global_styles()

    snapshot = render_shared_sidebar("home")
    state = snapshot["state"]
    summary = snapshot["summary"]
    topics = snapshot["topics"]
    lessons = snapshot["lessons"]
    exercises = snapshot["exercises"]
    outcome = snapshot["learning_outcome"]

    # Section 1 — Hero Section
    domain_name = outcome.get("domain", "Python Fundamentals")
    st.markdown(
        f"""
        <div class="pls-hero">
            <div class="pls-hero-eyebrow">{html.escape(domain_name)} · Adaptive Q-learning recommendations</div>
            <h1 class="pls-hero-title">Personalized Learning Path Recommendation</h1>
            <p class="pls-hero-subtitle">
                Through Adaptive Decision-Making — an interactive curriculum, diagnostic &amp; practice
                scoring engine, Bayesian skill-mastery tracker, knowledge-gap analyzer, and
                prerequisite-aware progress system.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_col0, nav_col1, nav_col2, nav_col3, _ = st.columns([1.5, 1.4, 1.4, 1.5, 0.6])
    with nav_col0:
        if st.button(
            "Start Learning", type="primary", width="stretch", key="hero_start_learning"
        ):
            st.switch_page("pages/student_app.py")
    with nav_col3:
        if st.button("Results & Demo", width="stretch", key="hero_results_demo"):
            st.switch_page("pages/results_and_demo.py")
    with nav_col1:
        if st.button("Start Assessment", width="stretch", key="hero_start_assessment"):
            st.switch_page("pages/assessment_demo.py")
    with nav_col2:
        if st.button("View My Progress", width="stretch", key="hero_view_progress"):
            st.switch_page("pages/progress_dashboard.py")

    phase2_col0, phase2_col1, _ = st.columns([1.5, 1.4, 3.5])
    with phase2_col0:
        if st.button("Phase 2: Two-Agent Demo", width="stretch", key="hero_multiagent_demo"):
            st.switch_page("pages/multiagent_demo.py")
    with phase2_col1:
        if st.button("Phase 2: Results", width="stretch", key="hero_phase2_results"):
            st.switch_page("pages/phase2_results.py")

    # Section 2 — Dynamic Curriculum Statistics
    render_section_header(
        "Curriculum & Assessment Bank",
        "All counts are loaded dynamically from the validated curriculum and assessment content bank.",
    )
    diag_qs = get_student_questions("diagnostic")
    prac_qs = get_student_questions("practice")
    final_qs = get_student_questions("final")
    render_kpi_grid(
        [
            {"label": "Topics", "value": len(topics), "sub": "Related skill modules"},
            {"label": "Lessons", "value": len(lessons), "sub": "Prerequisite-gated"},
            {
                "label": "Exercises",
                "value": len(exercises),
                "sub": "Tagged practice sets",
            },
            {
                "label": "Diagnostic Questions",
                "value": len(diag_qs),
                "sub": "Initial baseline",
            },
            {
                "label": "Practice Questions",
                "value": len(prac_qs),
                "sub": "Skill remediation",
            },
            {
                "label": "Final Questions",
                "value": len(final_qs),
                "sub": "Outcome evaluation",
            },
        ],
        columns_per_row=3,
    )

    # Section 3 — Interactive Curriculum Roadmap
    render_section_header(
        "Interactive Curriculum Roadmap",
        f"Live topic completion, prerequisites, and eligibility for learner {state['learner_id']}.",
    )
    completed_lessons = set(state.get("completed_lessons", []))
    completed_exercises = set(state.get("completed_exercises", []))
    skill_progress_map = {item["skill_id"]: item for item in summary["skill_progress"]}
    max_topic_diff = max((int(t.get("difficulty", 1)) for t in topics), default=1)

    for idx, topic in enumerate(topics, start=1):
        skill_id = topic["skill_id"]
        topic_lessons = [le for le in lessons if le["topic_id"] == topic["topic_id"]]
        topic_exercises = [
            ex for ex in exercises if ex["topic_id"] == topic["topic_id"]
        ]
        skill_info = skill_progress_map.get(skill_id, {})

        done_lessons = sum(
            1 for le in topic_lessons if le["lesson_id"] in completed_lessons
        )
        done_exercises = sum(
            1 for ex in topic_exercises if ex["exercise_id"] in completed_exercises
        )
        total_items = len(topic_lessons) + len(topic_exercises)
        completion_pct = (
            ((done_lessons + done_exercises) / total_items * 100.0)
            if total_items
            else 0.0
        )

        any_lesson_eligible = any(
            check_eligibility(
                {**le, "activity_id": le["lesson_id"], "activity_type": "lesson"},
                state,
                curriculum_settings()["prerequisites"],
                lessons,
                {},
            )
            for le in topic_lessons
        )
        topic_completed = (
            total_items > 0 and (done_lessons + done_exercises) == total_items
        )
        badge_label, badge_tone = _topic_status_badge(
            topic_completed, any_lesson_eligible, bool(skill_info.get("has_evidence"))
        )

        prereq_list = topic.get("prerequisites") or []
        prereq_text = ", ".join(prereq_list) if prereq_list else "None (Entry Topic)"
        mastery_text = (
            f"{skill_info.get('percentage', 0.0):.1f}%"
            if skill_info.get("has_evidence")
            else "Not yet assessed"
        )
        m_badge = mastery_badge_html(skill_info.get("mastery_status"))
        s_badge = status_badge_html(badge_label, badge_tone)

        st.markdown(
            f"""
            <div class="pls-card">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                    <div>
                        <strong style="font-size:1.05rem;color:{PALETTE["primary"]};">
                            {idx:02d}. {html.escape(topic["name"])}
                        </strong>
                        <span style="color:{PALETTE["secondary_text"]};font-size:0.85rem;margin-left:0.5rem;">
                            Difficulty {topic["difficulty"]}/{max_topic_diff} · Skill: <code>{html.escape(skill_id)}</code>
                        </span>
                    </div>
                    <div>{s_badge} {m_badge}</div>
                </div>
                <p style="margin:0.45rem 0;color:{PALETTE["secondary_text"]};font-size:0.9rem;">
                    {html.escape(topic["description"])}
                </p>
                <div style="font-size:0.84rem;color:{PALETTE["primary_text"]};">
                    <strong>Prerequisites:</strong> {html.escape(prereq_text)} &nbsp;|&nbsp;
                    <strong>Mastery:</strong> {html.escape(mastery_text)} &nbsp;|&nbsp;
                    <strong>Lessons:</strong> {done_lessons}/{len(topic_lessons)} &nbsp;|&nbsp;
                    <strong>Exercises:</strong> {done_exercises}/{len(topic_exercises)} &nbsp;|&nbsp;
                    <strong>Topic Completion:</strong> {completion_pct:.0f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander(f"Inspect {topic['name']} lessons & exercises"):
            c_l, c_e = st.columns(2)
            with c_l:
                st.markdown("**Lessons**")
                for le in topic_lessons:
                    lid = le["lesson_id"]
                    is_done = lid in completed_lessons
                    is_elig = check_eligibility(
                        {**le, "activity_id": lid, "activity_type": "lesson"},
                        state,
                        curriculum_settings()["prerequisites"],
                        lessons,
                        {},
                    )
                    tag = (
                        "Completed (Reviewable)"
                        if is_done
                        else ("Available" if is_elig else "Locked")
                    )
                    st.write(
                        f"- **{lid}** — {le['title']} (`Diff {le['difficulty']}`) · *{tag}*"
                    )
            with c_e:
                st.markdown("**Exercises**")
                for ex in topic_exercises:
                    eid = ex["exercise_id"]
                    is_done = eid in completed_exercises
                    is_elig = check_eligibility(
                        {**ex, "activity_id": eid, "activity_type": "practice"},
                        state,
                        curriculum_settings()["prerequisites"],
                        lessons,
                        {},
                    )
                    tag = (
                        "Completed (Retakable)"
                        if is_done
                        else (
                            "Available" if is_elig else "Locked (Complete Lesson First)"
                        )
                    )
                    st.write(
                        f"- **{eid}** — {ex['title']} (`{len(ex.get('question_ids', []))} Qs`) · *{tag}*"
                    )

    # Section 4 — Learning Workflow
    render_section_header(
        "Learning Workflow",
        "Learner evidence feeds the adaptive recommendation policy and subsequent decisions.",
    )
    st.markdown(
        """
        <div class="pls-workflow">
            <div class="pls-workflow-step">1. Diagnostic Assessment</div>
            <span class="pls-workflow-arrow">→</span>
            <div class="pls-workflow-step">2. Learner Modeling</div>
            <span class="pls-workflow-arrow">→</span>
            <div class="pls-workflow-step">3. Lessons</div>
            <span class="pls-workflow-arrow">→</span>
            <div class="pls-workflow-step">4. Practice</div>
            <span class="pls-workflow-arrow">→</span>
            <div class="pls-workflow-step">5. Progress Evaluation</div>
            <span class="pls-workflow-arrow">→</span>
            <div class="pls-workflow-step">6. Final Assessment</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "Integration scope note: Content, scoring, mastery estimation, knowledge-gap detection, "
        "prerequisite eligibility, persistence, progress tracking, and the trained Q-learning "
        "recommendation policy are connected in this application."
    )

    # Section 5 — Policy recommendation
    if final_completed(state):
        render_section_header("Learning path finished", _final_status_label(summary))
    else:
        render_section_header(
            "Recommended Next Activity",
            "Selected by the trained Q-learning policy from activities currently allowed by prerequisites and budget.",
        )
        if DEFAULT_POLICY_PATH.exists():
            policy, policy_error = load_policy_safely(DEFAULT_POLICY_PATH)
            if policy is None:
                st.error(f"The trained policy could not be loaded: {policy_error}")
            else:
                recommendation = recommend_next_activity(state, policy)
                if recommendation is None:
                    st.info(
                        "No learning activity is currently eligible for this learner."
                    )
                else:
                    skill_label = html.escape(recommendation["skill_id"] or "Course")
                    st.markdown(
                        f"**{html.escape(recommendation['title'])}** "
                        f"(`{html.escape(recommendation['action_id'])}`) · "
                        f"{skill_label}"
                    )
                    st.caption(recommendation["explanation"])
        else:
            st.error(
                "The trained policy file is missing. Run "
                "`python scripts/train_rl_policy.py` to generate `outputs/main_policy.json`."
            )

    # Section 6 — Current Learner Overview
    render_section_header(
        "Current Learner Overview",
        f"Synchronized summary for {summary['learner_id']} ({snapshot['source_label']}).",
    )
    if (
        not summary.get("overall_mastery_has_evidence")
        and summary.get("completed_activities", 0) == 0
    ):
        render_empty_state(
            f"{summary['learner_id']} has not started yet",
            "No mastery evidence or completed activities recorded yet. Open Assessment & Scoring Demo to begin with DIAG001 or Lesson 1.",
        )

    overall_display = (
        f"{summary['evidence_based_overall_mastery'] * 100:.1f}%"
        if summary.get("overall_mastery_has_evidence")
        else "Not yet assessed"
    )
    budget = summary["activity_budget"]
    render_kpi_grid(
        [
            {
                "label": "Learner ID",
                "value": summary["learner_id"],
                "sub": snapshot["source_label"],
            },
            {
                "label": "Learning Status",
                "value": summary["learning_status"].title(),
                "sub": f"Schema v{summary.get('schema_version', '1.3.0')}",
            },
            {
                "label": "Overall Mastery",
                "value": overall_display,
                "sub": "Evidenced skills mean",
            },
            {
                "label": "Final Assessment",
                "value": _final_status_label(summary),
                "sub": f"Pass >= {int(FINAL_PASS_THRESHOLD * 100)}%",
            },
            {
                "label": "Completed Lessons",
                "value": f"{summary['completed_lessons']} / {summary['total_lessons']}",
            },
            {
                "label": "Completed Exercises",
                "value": f"{summary['completed_exercises']} / {summary['total_exercises']}",
            },
            {
                "label": "Attempts Used",
                "value": f"{budget['used']} / {budget['limit']}",
            },
            {
                "label": "Remaining Budget",
                "value": budget["remaining"],
                "sub": "Learning attempts left",
            },
        ],
        columns_per_row=4,
    )

    # Section 7 — System Rules (Collapsible Panels)
    render_section_header(
        "System Rules & Policy Constants",
        "Retrieved dynamically from curriculum data and constants.",
    )
    with st.expander("Learning Outcome (LO-01) & Measurement"):
        st.write(outcome["statement"])
        for b in outcome.get("observable_behaviours", []):
            st.write(f"- {b}")

    with st.expander("Mastery Model, Thresholds & Prerequisite Policy"):
        prior_mean = MASTERY_PRIOR_ALPHA / (MASTERY_PRIOR_ALPHA + MASTERY_PRIOR_BETA)
        st.markdown(
            f"""
            - **Beta Prior:** `alpha = {MASTERY_PRIOR_ALPHA}`, `beta = {MASTERY_PRIOR_BETA}` (initial prior mean `{prior_mean:.2f}` is displayed as **Not yet assessed** until evidence exists)
            - **Evidence Weight:** `{MASTERY_EVIDENCE_WEIGHT}` per scored activity
            - **Mastery Status Bands:** Weak `< {int(MASTERY_THRESHOLD_WEAK * 100)}%` · Developing `{int(MASTERY_THRESHOLD_WEAK * 100)}–{int(MASTERY_THRESHOLD_DEVELOPING * 100) - 1}%` · Proficient `{int(MASTERY_THRESHOLD_DEVELOPING * 100)}–{int(MASTERY_THRESHOLD_PROFICIENT * 100) - 1}%` · Mastered `>= {int(MASTERY_THRESHOLD_PROFICIENT * 100)}%`
            - **Prerequisite Mastery Threshold:** `{int(PREREQUISITE_MASTERY_THRESHOLD * 100)}%` with recorded evidence
            """
        )

    with st.expander("Activity Budget, Final Unlock & Retake Policies"):
        min_prac = ", ".join(
            f"`{k}`: {v}" for k, v in MINIMUM_PRACTICE_PER_SKILL.items()
        )
        st.markdown(
            f"""
            - **Learning Activity Budget:** `{MAX_LEARNING_ACTIVITY_ATTEMPTS}` counted attempts (first lesson completions + practice attempts/retakes)
            - **Final Unlock Mode:** `{FINAL_ASSESSMENT_UNLOCK_MODE}` — requires all `{len(lessons)}` lessons and minimum unique completed exercises per skill ({min_prac})
            - **Final Passing Threshold:** `{int(FINAL_PASS_THRESHOLD * 100)}%` (feedback mode: `{FINAL_FEEDBACK_MODE}`)
            - **Lesson Reviews Allowed:** `{ALLOW_LESSON_REVIEWS}` (passive, 0 budget cost)
            - **Practice Retakes Allowed:** `{ALLOW_PRACTICE_RETAKES}` (consumes 1 attempt, updates evidence, does not inflate unique completions)
            - **Diagnostic Retake Allowed:** `{ALLOW_DIAGNOSTIC_RETAKE}` · **Final Retake Allowed:** `{ALLOW_FINAL_RETAKE}`
            """
        )


if __name__ == "__main__":
    main()
