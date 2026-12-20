"""Fully dynamic Learner Progress Dashboard for Person 2 / Person 6 integration."""

from __future__ import annotations

import html
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.ui.state_manager import (  # noqa: E402
    build_full_activity_catalog,
    render_shared_sidebar,
)
from app.ui.theme import (  # noqa: E402
    PALETTE,
    inject_global_styles,
    mastery_badge_html,
    mastery_color_spec,
    render_empty_state,
    render_kpi_grid,
    render_page_header,
    render_section_header,
    status_badge_html,
)
from src.api import get_exercises, get_lessons, get_topics  # noqa: E402
from src.common.constants import (  # noqa: E402
    DIAGNOSTIC_ASSESSMENT_ID,
    FINAL_ASSESSMENT_ID,
    FINAL_ASSESSMENT_UNLOCK_MODE,
    FINAL_PASS_THRESHOLD,
    MASTERY_PRIOR_ALPHA,
    MASTERY_PRIOR_BETA,
    MAX_LEARNING_ACTIVITY_ATTEMPTS,
    MINIMUM_PRACTICE_PER_SKILL,
    PREREQUISITES,
    PREREQUISITE_MASTERY_THRESHOLD,
    SKILL_IDS,
)

_PRIOR_MASTERY_PCT = (
    MASTERY_PRIOR_ALPHA / (MASTERY_PRIOR_ALPHA + MASTERY_PRIOR_BETA)
) * 100.0


def classify_attempt_history(learner_state: dict) -> dict[str, str]:
    """Classify each attempt in ``attempt_history`` using ``completion_attempt_id`` and order.

    Returns a mapping ``{attempt_id: label}`` where label is one of:
    - ``"First Completion"``: matches ``activity_history[].completion_attempt_id``.
    - ``"Practice Retake"``: repeated submission of a practice assessment (even
      before its parent exercise is completed) or a subsequent attempt after the
      parent activity's first completion event.
    - ``"Attempt Only"``: first partial attempt before completion or while incomplete.
    """
    attempts = learner_state.get("attempt_history", [])
    activity_history = learner_state.get("activity_history", [])

    completion_by_attempt_id: dict[str, dict] = {}
    for entry in activity_history:
        if not isinstance(entry, dict):
            continue
        comp_attempt_id = entry.get("completion_attempt_id")
        if comp_attempt_id:
            completion_by_attempt_id[comp_attempt_id] = entry

    attempt_index_by_id: dict[str, int] = {
        att.get("attempt_id"): idx
        for idx, att in enumerate(attempts)
        if isinstance(att, dict) and att.get("attempt_id")
    }

    completion_index_by_activity: dict[str, int] = {}
    for entry in activity_history:
        if not isinstance(entry, dict):
            continue
        act_id = entry.get("activity_id")
        comp_attempt_id = entry.get("completion_attempt_id")
        if act_id and comp_attempt_id in attempt_index_by_id:
            completion_index_by_activity[act_id] = attempt_index_by_id[comp_attempt_id]

    classifications: dict[str, str] = {}
    seen_practice_assessments: set[str] = set()
    for idx, att in enumerate(attempts):
        if not isinstance(att, dict):
            continue
        att_id = att.get("attempt_id", "")
        act_id = att.get("activity_id", "")
        ass_id = att.get("assessment_id")
        act_type = att.get("activity_type")

        if att_id in completion_by_attempt_id:
            classifications[att_id] = "First Completion"
        elif (
            (act_type == "practice" and ass_id and ass_id in seen_practice_assessments)
            or (
                completion_index_by_activity.get(act_id) is not None
                and idx > completion_index_by_activity[act_id]
            )
        ):
            classifications[att_id] = "Practice Retake"
        else:
            classifications[att_id] = "Attempt Only"

        if act_type == "practice" and ass_id:
            seen_practice_assessments.add(ass_id)
    return classifications


def _render_minimal_dashboard(st, progress_summary: dict) -> None:
    """Fallback renderer compatible with minimal Streamlit test stubs."""
    st.title(progress_summary.get("curriculum_title", "Learning Progress"))
    st.caption(f"Learner: {progress_summary.get('learner_id', 'Unknown')}")

    if progress_summary.get("learning_status") == "terminated":
        st.error(progress_summary.get("termination_message", "Learning terminated"))
        st.warning(progress_summary.get("termination_detail", "Activity budget exhausted"))
        st.write(progress_summary.get("budget_message", ""))
        st.write(progress_summary.get("course_completion_message", "Course completion: Incomplete"))
        st.write(f"Exit evaluation: {progress_summary.get('exit_evaluation', 'Available')}")

    overall = progress_summary.get("evidence_based_overall_mastery")
    if overall is None:
        st.metric("Overall mastery", "Not yet assessed")
    else:
        st.metric("Overall mastery (evidenced skills)", f"{overall * 100:.1f}%")

    col1, col2, col3 = st.columns(3)
    col1.metric("Lessons completed", f"{progress_summary.get('completed_lessons', 0)} / {progress_summary.get('total_lessons', 0)}")
    col2.metric("Exercises completed", f"{progress_summary.get('completed_exercises', 0)} / {progress_summary.get('total_exercises', 0)}")
    budget = progress_summary.get("activity_budget", {})
    col3.metric("Learning attempts", f"{budget.get('used', 0)} / {budget.get('limit', MAX_LEARNING_ACTIVITY_ATTEMPTS)}")

    st.subheader("Skill progress")
    for skill in progress_summary.get("skill_progress", []):
        label = skill.get("display_status", "Not yet assessed")
        st.write(f"**{skill['skill_id']}** — {label}")
        if skill.get("has_evidence"):
            st.progress(max(0.0, min(1.0, float(skill.get("mastery", 0.0)))))
        else:
            st.caption("No mastery evidence recorded yet.")
        st.caption(
            f"Lessons: {skill.get('completed_lessons', 0)}/{skill.get('total_lessons', 0)} · "
            f"Exercises: {skill.get('completed_exercises', 0)}/{skill.get('total_exercises', 0)} · "
            f"Evidence: {skill.get('evidence_count', 0)}"
        )

    st.subheader("Knowledge gaps")
    gaps = progress_summary.get("knowledge_gaps", [])
    if gaps:
        for gap in gaps:
            st.write(
                f"- **{gap['skill_id']}** — {gap.get('status') or 'Not yet assessed'} "
                f"({gap.get('reason')}; {gap.get('severity')} priority)"
            )
    else:
        st.success("No knowledge gaps detected at the configured threshold.")

    st.subheader("Available activities")
    available = progress_summary.get("unlocked_activities", [])
    if available:
        st.write(", ".join(available))
    else:
        st.info("No activities are currently available.")

    st.subheader("Final assessment")
    final = progress_summary.get("final_assessment")
    if final is None:
        st.info("Not attempted")
    else:
        st.write(f"Score: {final.get('percentage', 0):.1f}%")
        st.write("Passed" if final.get("passed") else "Not passed")
        if final.get("mode") == "exit_evaluation":
            st.caption("Exit evaluation only; this does not confer official course completion.")
        elif final.get("course_completed"):
            st.success("Course completed.")


def _final_state_descriptor(progress_summary: dict) -> tuple[str, str]:
    final = progress_summary.get("final_assessment")
    if final:
        if final.get("mode") == "exit_evaluation":
            return "Exit Evaluation Completed", "warning"
        if final.get("passed"):
            return "Official Final Passed", "success"
        return "Official Final Failed", "danger"
    if progress_summary.get("learning_status") == "terminated":
        if progress_summary.get("exit_evaluation_available"):
            return "Exit Evaluation Available", "warning"
        return "Terminated", "danger"
    if progress_summary.get("final_unlocked"):
        return "Official Final Available", "accent"
    return "Official Final Locked", "neutral"


def _activity_title_lookup(lessons: list[dict], exercises: list[dict]) -> dict[str, tuple[str, str]]:
    """Map activity/assessment IDs to (human_title, skill_id)."""
    mapping: dict[str, tuple[str, str]] = {
        DIAGNOSTIC_ASSESSMENT_ID: ("Diagnostic Assessment", "all_skills"),
        FINAL_ASSESSMENT_ID: ("Final Assessment", "all_skills"),
    }
    for le in lessons:
        mapping[le["lesson_id"]] = (le["title"], le["skill_id"])
    for ex in exercises:
        mapping[ex["exercise_id"]] = (ex["title"], ex["skill_id"])
        for qid in ex.get("question_ids", []):
            prac_id = f"PRAC{int(qid[2:]):03d}"
            mapping[prac_id] = (f"{ex['title']} ({qid})", ex["skill_id"])
    return mapping


def render_progress_dashboard(
    progress_summary: dict,
    *,
    learner_state: dict | None = None,
    source_label: str | None = None,
) -> None:
    """Render the canonical dynamic progress dashboard.

    Preserves the single-argument ``render_progress_dashboard(progress_summary)``
    contract for Person 6 and unit-test stubs while enriching the display when
    full Streamlit widgets and optional ``learner_state`` are available.
    """
    if not isinstance(progress_summary, dict):
        raise TypeError("progress_summary must be a dictionary")
    import streamlit as st

    is_full_streamlit = (
        hasattr(st, "altair_chart")
        and hasattr(st, "markdown")
        and hasattr(st, "expander")
        and hasattr(st, "dataframe")
    )
    if not is_full_streamlit:
        _render_minimal_dashboard(st, progress_summary)
        return

    import altair as alt
    import pandas as pd

    topics = get_topics()
    lessons = get_lessons()
    exercises = get_exercises()
    topic_by_skill = {t["skill_id"]: t for t in topics}
    skill_progress = progress_summary.get("skill_progress", [])
    gaps = progress_summary.get("knowledge_gaps", [])
    gap_by_skill = {g["skill_id"]: g for g in gaps}
    budget = progress_summary.get("activity_budget", {})
    learning_status = progress_summary.get("learning_status", "active")
    final = progress_summary.get("final_assessment")
    final_label, final_tone = _final_state_descriptor(progress_summary)

    # Section 12 — Terminated Learner Experience Banner
    if learning_status == "terminated":
        st.error(
            f"**{progress_summary.get('termination_message', 'Learning terminated')}** — "
            f"{progress_summary.get('termination_detail', 'Activity budget exhausted')} "
            f"({progress_summary.get('budget_message', '')}). "
            f"{progress_summary.get('course_completion_message', 'Course completion: Incomplete')}. "
            f"Exit evaluation: {progress_summary.get('exit_evaluation', 'Available')}."
        )
        if learner_state and learner_state.get("terminated_at"):
            st.caption(
                f"Terminated at: `{learner_state.get('terminated_at')}` · "
                f"Reason: `{learner_state.get('termination_reason')}`"
            )

    # Section 2 — Dynamic KPI Cards
    assessed_skills = sum(1 for item in skill_progress if item.get("has_evidence"))
    total_skills = len(skill_progress)
    has_any_evidence = bool(progress_summary.get("overall_mastery_has_evidence"))
    overall_mean = progress_summary.get("overall_mastery")
    evidenced_mean = progress_summary.get("evidence_based_overall_mastery")

    overall_display = (
        f"{float(overall_mean) * 100:.1f}%"
        if has_any_evidence and overall_mean is not None
        else "Not yet assessed"
    )
    evidenced_display = (
        f"{float(evidenced_mean) * 100:.1f}%"
        if evidenced_mean is not None
        else "Not yet assessed"
    )
    completion_label = (
        "Completed"
        if progress_summary.get("course_completed")
        else (
            "Incomplete (Terminated)"
            if learning_status == "terminated"
            else "In Progress"
        )
    )

    render_kpi_grid(
        [
            {
                "label": "Overall Mastery",
                "value": overall_display,
                "sub": "Mean across curriculum skills"
                if has_any_evidence
                else f"Zero evidence yet (prior {_PRIOR_MASTERY_PCT:.0f}%)",
            },
            {
                "label": "Evidenced Mastery",
                "value": evidenced_display,
                "sub": f"{assessed_skills} / {total_skills} skills assessed",
            },
            {
                "label": "Lessons Completed",
                "value": f"{progress_summary.get('completed_lessons', 0)} / {progress_summary.get('total_lessons', 0)}",
                "sub": "Unique completed lessons",
            },
            {
                "label": "Exercises Completed",
                "value": f"{progress_summary.get('completed_exercises', 0)} / {progress_summary.get('total_exercises', 0)}",
                "sub": f"Min {sum(MINIMUM_PRACTICE_PER_SKILL.values())} required for final",
            },
            {
                "label": "Attempts Used",
                "value": f"{budget.get('used', 0)} / {budget.get('limit', MAX_LEARNING_ACTIVITY_ATTEMPTS)}",
                "sub": f"{budget.get('remaining', 0)} remaining",
            },
            {
                "label": "Active Knowledge Gaps",
                "value": len(gaps),
                "sub": "Skills below threshold or unassessed",
            },
            {
                "label": "Final Assessment",
                "value": final_label,
                "sub": f"Pass threshold {int(FINAL_PASS_THRESHOLD * 100)}%",
            },
            {
                "label": "Course Completion",
                "value": completion_label,
                "sub": f"Source: {source_label}"
                if source_label
                else f"Status: {learning_status.title()}",
            },
        ],
        columns_per_row=4,
    )

    # Section 3 — Interactive Skill Mastery Chart
    render_section_header(
        "Skill Mastery Overview",
        f"Horizontal mastery bars colored by backend mastery status with the {int(PREREQUISITE_MASTERY_THRESHOLD * 100)}% prerequisite threshold.",
    )
    if skill_progress:
        chart_rows = []
        for item in skill_progress:
            sid = item["skill_id"]
            topic = topic_by_skill.get(sid, {})
            label_name = topic.get("name", sid)
            has_ev = bool(item.get("has_evidence"))
            display_status = item.get("display_status", "Not yet assessed")
            pct = float(item.get("percentage", 0.0))
            chart_rows.append(
                {
                    "Skill": label_name,
                    "Skill ID": sid,
                    "Mastery (%)": round(pct, 1),
                    "Status": display_status,
                    "Evidence Count": int(item.get("evidence_count", 0)),
                    "Color": mastery_color_spec(display_status)["hex"],
                    "Note": f"{pct:.1f}%"
                    if has_ev
                    else f"Not yet assessed (Prior {_PRIOR_MASTERY_PCT:.1f}%)",
                }
            )
        df_skills = pd.DataFrame(chart_rows)
        bars = (
            alt.Chart(df_skills)
            .mark_bar(cornerRadiusEnd=5)
            .encode(
                x=alt.X("Mastery (%):Q", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("Skill:N", sort=None),
                color=alt.Color(
                    "Status:N",
                    scale=alt.Scale(
                        domain=[
                            "Not yet assessed",
                            "Weak",
                            "Developing",
                            "Proficient",
                            "Mastered",
                        ],
                        range=[
                            PALETTE["neutral"],
                            PALETTE["danger"],
                            PALETTE["warning"],
                            PALETTE["accent"],
                            PALETTE["success"],
                        ],
                    ),
                ),
                tooltip=["Skill", "Skill ID", "Note", "Status", "Evidence Count"],
            )
        )
        threshold_rule = (
            alt.Chart(
                pd.DataFrame({"Threshold": [PREREQUISITE_MASTERY_THRESHOLD * 100.0]})
            )
            .mark_rule(color=PALETTE["primary"], strokeDash=[5, 4], strokeWidth=2)
            .encode(x="Threshold:Q")
        )
        st.altair_chart(
            (bars + threshold_rule).properties(height=max(160, 58 * len(chart_rows))),
            width="stretch",
        )

    # Section 4 — Skill Detail Cards
    render_section_header(
        "Skill Detail Breakdown",
        "Dynamic skill cards generated from backend progress summary.",
    )
    if skill_progress:
        cols = st.columns(len(skill_progress))
        for col, item in zip(cols, skill_progress):
            sid = item["skill_id"]
            topic = topic_by_skill.get(sid, {})
            display_status = item.get("display_status", "Not yet assessed")
            has_ev = bool(item.get("has_evidence"))
            mastery_txt = (
                f"{item.get('percentage', 0.0):.1f}%" if has_ev else "Not yet assessed"
            )
            prereqs = PREREQUISITES.get(sid, [])
            prereq_txt = ", ".join(prereqs) if prereqs else "None"
            gap_info = gap_by_skill.get(sid)
            gap_txt = (
                f"{gap_info['severity'].title()} ({gap_info['reason']})"
                if gap_info
                else "No gap"
            )

            with col:
                st.markdown(
                    f"""
                    <div class="pls-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap;">
                            <strong>{html.escape(topic.get("name", sid))}</strong>
                            {mastery_badge_html(display_status)}
                        </div>
                        <div style="font-size:1.35rem;font-weight:700;margin:0.4rem 0;color:{PALETTE["primary"]};">
                            {html.escape(mastery_txt)}
                        </div>
                        <div style="font-size:0.83rem;color:{PALETTE["secondary_text"]};line-height:1.5;">
                            <strong>Evidence:</strong> {item.get("evidence_count", 0)}<br/>
                            <strong>Lessons:</strong> {item.get("completed_lessons", 0)} / {item.get("total_lessons", 0)}<br/>
                            <strong>Exercises:</strong> {item.get("completed_exercises", 0)} / {item.get("total_exercises", 0)}<br/>
                            <strong>Gap status:</strong> {html.escape(gap_txt)}<br/>
                            <strong>Prerequisites:</strong> {html.escape(prereq_txt)}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if learner_state and sid in learner_state.get("skills", {}):
                    s_raw = learner_state["skills"][sid]
                    with st.expander(f"Technical Beta params ({sid})"):
                        st.write(
                            f"alpha: `{s_raw['alpha']:.3f}` · beta: `{s_raw['beta']:.3f}` · has_evidence: `{s_raw['has_evidence']}`"
                        )

    # Section 5 — Curriculum Completion
    render_section_header(
        "Curriculum Completion",
        "Unique completed activities only (retakes and passive reviews never inflate unique counts).",
    )
    comp_rows = []
    for item in skill_progress:
        sid = item["skill_id"]
        t_name = topic_by_skill.get(sid, {}).get("name", sid)
        tot_l = item.get("total_lessons", 0)
        done_l = item.get("completed_lessons", 0)
        tot_e = item.get("total_exercises", 0)
        done_e = item.get("completed_exercises", 0)
        comp_rows.append(
            {
                "Topic": t_name,
                "Category": "Lessons",
                "Completion (%)": round((done_l / tot_l * 100.0) if tot_l else 0.0, 1),
            }
        )
        comp_rows.append(
            {
                "Topic": t_name,
                "Category": "Exercises",
                "Completion (%)": round((done_e / tot_e * 100.0) if tot_e else 0.0, 1),
            }
        )

    c_col1, c_col2 = st.columns([2, 1])
    with c_col1:
        if comp_rows:
            df_comp = pd.DataFrame(comp_rows)
            comp_chart = (
                alt.Chart(df_comp)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("Completion (%):Q", scale=alt.Scale(domain=[0, 100])),
                    y=alt.Y("Topic:N", sort=None),
                    yOffset="Category:N",
                    color=alt.Color(
                        "Category:N",
                        scale=alt.Scale(
                            domain=["Lessons", "Exercises"],
                            range=[PALETTE["accent"], PALETTE["success"]],
                        ),
                    ),
                    tooltip=["Topic", "Category", "Completion (%)"],
                )
                .properties(
                    height=190, title="Per-Topic Lesson & Exercise Completion (%)"
                )
            )
            st.altair_chart(comp_chart, width="stretch")
    with c_col2:
        min_required_ex = sum(MINIMUM_PRACTICE_PER_SKILL.values())
        st.metric(
            "Total Available Exercises",
            progress_summary.get("total_exercises", len(exercises)),
        )
        st.metric(
            "Unique Completed Exercises", progress_summary.get("completed_exercises", 0)
        )
        st.metric(
            "Minimum Required for Official Final",
            f"{min_required_ex} ({', '.join(f'{v}/skill' for v in set(MINIMUM_PRACTICE_PER_SKILL.values()))})",
        )
        st.caption(
            f"Overall core completion: {progress_summary.get('completed_learning_activities', 0)} / "
            f"{progress_summary.get('total_learning_activities', len(lessons) + len(exercises))} activities."
        )

    # Section 6 — Knowledge Gaps
    render_section_header(
        "Knowledge Gaps Analysis",
        "Weakest skills first, distinguishing zero evidence from weak performance.",
    )
    if not gaps:
        st.success("No knowledge gaps detected at the configured threshold.")
    else:
        gap_filter = st.radio(
            "Filter gaps",
            options=["All gaps", "High severity", "Medium severity", "No evidence"],
            horizontal=True,
            key=f"gap_filter::{progress_summary.get('learner_id', 'x')}",
        )
        filtered_gaps = [
            g
            for g in gaps
            if gap_filter == "All gaps"
            or (gap_filter == "High severity" and g.get("severity") == "high")
            or (gap_filter == "Medium severity" and g.get("severity") == "medium")
            or (gap_filter == "No evidence" and not g.get("has_evidence"))
        ]
        if not filtered_gaps:
            render_empty_state(
                "No gaps match this filter", f"0 gaps in category '{gap_filter}'."
            )
        else:
            for g in filtered_gaps:
                sid = g["skill_id"]
                t_name = topic_by_skill.get(sid, {}).get("name", sid)
                sev_tone = "danger" if g.get("severity") == "high" else "warning"
                ev_text = (
                    f"{g['mastery'] * 100:.1f}%"
                    if g.get("has_evidence")
                    else f"Not yet assessed (Prior {_PRIOR_MASTERY_PCT:.1f}%)"
                )
                st.markdown(
                    f"""
                    <div class="pls-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;">
                            <strong>{html.escape(t_name)} (<code>{html.escape(sid)}</code>)</strong>
                            <span>{status_badge_html(f"{g['severity'].upper()} PRIORITY", sev_tone)}
                            {mastery_badge_html(g.get("status"))}</span>
                        </div>
                        <div style="font-size:0.85rem;color:{PALETTE["secondary_text"]};margin-top:0.35rem;">
                            <strong>Mastery:</strong> {html.escape(ev_text)} ·
                            <strong>Evidence:</strong> {"Recorded" if g.get("has_evidence") else "None"} ·
                            <strong>Reason:</strong> {html.escape(g.get("reason", ""))}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Section 7 — Learning Activity Budget
    render_section_header(
        "Learning Activity Budget",
        "Tracks counted lesson completions and practice attempts/retakes.",
    )
    used = int(budget.get("used", 0))
    limit = int(budget.get("limit", MAX_LEARNING_ACTIVITY_ATTEMPTS))
    remaining = int(budget.get("remaining", max(0, limit - used)))
    pct_used = (used / limit * 100.0) if limit else 0.0

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Max Budget", limit)
    b2.metric("Used Attempts", used)
    b3.metric("Remaining", remaining)
    b4.metric("Consumed", f"{pct_used:.1f}%")
    st.progress(max(0.0, min(1.0, used / limit if limit else 0.0)))

    if learning_status == "terminated":
        if progress_summary.get("exit_evaluation_available"):
            st.error(
                "Budget exhausted and learning terminated. Exit Evaluation (FINAL001) is available once."
            )
        else:
            st.error("Budget exhausted and learning terminated.")
    elif used >= limit and progress_summary.get("final_unlocked"):
        st.warning(
            "Learning attempt budget is exhausted, but Official Final remains unlocked and available."
        )
    elif pct_used >= 80.0:
        st.warning(f"Budget approaching exhaustion ({remaining} attempts remaining).")
    else:
        st.info("Learning is active within budget limits.")

    # Section 8 — Final Assessment Readiness
    render_section_header(
        "Final Assessment Readiness",
        f"Unlock mode: {FINAL_ASSESSMENT_UNLOCK_MODE} (diagnostic completion and {int(PREREQUISITE_MASTERY_THRESHOLD * 100)}% mastery are not required).",
    )
    completed_lesson_ids = (
        set(learner_state.get("completed_lessons", [])) if learner_state else set()
    )
    completed_ex_ids = (
        set(learner_state.get("completed_exercises", [])) if learner_state else set()
    )
    all_lesson_ids = [le["lesson_id"] for le in lessons]
    remaining_lessons = (
        [lid for lid in all_lesson_ids if lid not in completed_lesson_ids]
        if learner_state
        else []
    )

    r1, r2 = st.columns(2)
    with r1:
        lessons_done = progress_summary.get("completed_lessons", 0)
        lessons_total = progress_summary.get("total_lessons", len(lessons))
        lessons_ok = lessons_done >= lessons_total
        st.write(
            f"**1. Required Lessons:** {lessons_done} / {lessons_total} {'✅' if lessons_ok else '⏳'}"
        )
        if learner_state and remaining_lessons:
            st.caption(f"Remaining lessons: {', '.join(remaining_lessons)}")
        st.write("**2. Distinct Completed Exercises per Skill:**")
        for sid in SKILL_IDS:
            req = MINIMUM_PRACTICE_PER_SKILL.get(sid, 0)
            if learner_state is not None:
                done_s = sum(
                    1
                    for ex in exercises
                    if ex["skill_id"] == sid and ex["exercise_id"] in completed_ex_ids
                )
            else:
                sp = next(
                    (item for item in skill_progress if item["skill_id"] == sid), {}
                )
                done_s = sp.get("completed_exercises", 0)
            st.write(f"- `{sid}`: {done_s} / {req} {'✅' if done_s >= req else '⏳'}")
    with r2:
        st.markdown(
            f"""
            <div class="pls-card">
                <div style="margin-bottom:0.4rem;"><strong>Current Final Status</strong></div>
                {status_badge_html(final_label, final_tone)}
                <p style="font-size:0.85rem;color:{PALETTE["secondary_text"]};margin-top:0.6rem;">
                    Official Final Unlocked: <strong>{progress_summary.get("final_unlocked", False)}</strong><br/>
                    Exit Evaluation Available: <strong>{progress_summary.get("exit_evaluation_available", False)}</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Section 11 — Final Assessment Result
    render_section_header(
        "Final Assessment Result",
        "Official final vs exit evaluation outcome (aggregate-only protection).",
    )
    if final is None:
        if progress_summary.get("final_unlocked"):
            st.info(
                "Official Final (FINAL001) is unlocked and ready to attempt in Assessment & Scoring Demo."
            )
        elif progress_summary.get("exit_evaluation_available"):
            st.warning(
                "Exit Evaluation (FINAL001) is available in Assessment & Scoring Demo."
            )
        else:
            st.info("Final assessment has not been attempted yet.")
    else:
        final_sub = None
        if learner_state:
            final_sub = next(
                (
                    rec
                    for rec in reversed(learner_state.get("submission_records", []))
                    if rec.get("assessment_id") == FINAL_ASSESSMENT_ID
                ),
                None,
            )
        f_res = (final_sub or {}).get("activity_result", {})
        earned_pts = f_res.get("total_earned_points")
        max_pts = f_res.get("total_max_points")
        pts_display = (
            f"{earned_pts:.0f} / {max_pts:.0f}"
            if earned_pts is not None and max_pts
            else "N/A"
        )
        mode_text = (
            "Exit Evaluation (Does Not Confer Completion)"
            if final.get("mode") == "exit_evaluation"
            else "Official Final"
        )

        render_kpi_grid(
            [
                {"label": "Mode", "value": mode_text},
                {
                    "label": "Percentage",
                    "value": f"{final.get('percentage', 0.0):.1f}%",
                    "sub": f"Pass >= {int(final.get('threshold', FINAL_PASS_THRESHOLD) * 100)}%",
                },
                {"label": "Points", "value": pts_display},
                {
                    "label": "Result",
                    "value": "Passed" if final.get("passed") else "Not Passed",
                    "sub": f"Course Completed: {final.get('course_completed', False)}",
                },
            ],
            columns_per_row=4,
        )
        if f_res.get("skill_scores"):
            st.markdown("**Final Per-Skill Scores**")
            sc_cols = st.columns(len(f_res["skill_scores"]))
            for col, (sid, val) in zip(sc_cols, f_res["skill_scores"].items()):
                col.metric(sid, f"{float(val) * 100:.1f}%")
        if final.get("mode") == "exit_evaluation":
            st.warning(
                "Exit evaluation only; passing does NOT confer official course completion."
            )
        elif final.get("course_completed"):
            st.success("Official course completion achieved.")

    # Section 9 & 10 — Learning Activity History & Analytics Over Time
    render_section_header(
        "Learning Activity History & Recorded Analytics",
        "Derived strictly from recorded attempt and activity history.",
    )
    if not learner_state or not learner_state.get("attempt_history"):
        render_empty_state(
            "No learning history recorded",
            "Complete lessons or submit assessments to populate the activity timeline and score analytics.",
        )
        return

    title_map = _activity_title_lookup(lessons, exercises)
    sub_by_attempt = {
        rec.get("attempt_id"): rec
        for rec in learner_state.get("submission_records", [])
        if rec.get("attempt_id")
    }
    completion_labels = classify_attempt_history(learner_state)

    rows = []
    for idx, att in enumerate(learner_state.get("attempt_history", []), start=1):
        act_id = att.get("activity_id", "")
        ass_id = att.get("assessment_id")
        att_id = att.get("attempt_id", "")
        lookup_key = ass_id or act_id
        human_title, mapped_skill = title_map.get(
            lookup_key, title_map.get(act_id, (act_id, "unknown"))
        )
        sub_rec = sub_by_attempt.get(att_id, {})
        act_res = sub_rec.get("activity_result", {})
        rec_score = act_res.get("percentage")
        if rec_score is None and att.get("skill_scores"):
            vals = list(att["skill_scores"].values())
            rec_score = (
                (sum(float(v) for v in vals) / len(vals)) * 100.0 if vals else None
            )
        rows.append(
            {
                "Attempt #": idx,
                "Timestamp": att.get("created_at") or "N/A",
                "Activity Title": human_title,
                "Activity ID": act_id,
                "Activity Type": att.get("activity_type", ""),
                "Assessment ID": ass_id or "—",
                "Attempt ID": att_id,
                "Skill": mapped_skill,
                "Score (%)": round(float(rec_score), 1)
                if rec_score is not None
                else None,
                "Status": att.get("status", "submitted"),
                "Completion": completion_labels.get(att_id, "Attempt Only"),
            }
        )

    learner_scope = progress_summary.get("learner_id") or learner_state.get(
        "learner_id", "default"
    )
    df_hist = pd.DataFrame(rows)
    hf1, hf2, hf3, hf4 = st.columns(4)
    f_type = hf1.selectbox(
        "Activity type",
        ["All"] + sorted(df_hist["Activity Type"].unique().tolist()),
        key=f"hist_type::{learner_scope}",
    )
    f_skill = hf2.selectbox(
        "Skill",
        ["All"] + sorted(df_hist["Skill"].unique().tolist()),
        key=f"hist_skill::{learner_scope}",
    )
    f_act = hf3.selectbox(
        "Activity ID",
        ["All"] + sorted(df_hist["Activity ID"].unique().tolist()),
        key=f"hist_act::{learner_scope}",
    )
    sort_order = hf4.selectbox(
        "Sort order",
        ["Newest first", "Oldest first"],
        key=f"hist_sort::{learner_scope}",
    )

    valid_dates = sorted(
        {str(r["Timestamp"])[:10] for r in rows if r["Timestamp"] != "N/A"}
    )
    date_filter = "All"
    if valid_dates:
        date_filter = st.selectbox(
            "Filter by date (UTC)",
            ["All"] + valid_dates,
            key=f"hist_date::{learner_scope}",
        )

    mask = pd.Series([True] * len(df_hist))
    if f_type != "All":
        mask &= df_hist["Activity Type"] == f_type
    if f_skill != "All":
        mask &= df_hist["Skill"] == f_skill
    if f_act != "All":
        mask &= df_hist["Activity ID"] == f_act
    if date_filter != "All":
        mask &= df_hist["Timestamp"].astype(str).str.startswith(date_filter)

    df_filtered = df_hist[mask].sort_values(
        by="Attempt #", ascending=(sort_order == "Oldest first")
    )
    if df_filtered.empty:
        render_empty_state(
            "No matching history entries",
            "Adjust history filters to view recorded attempts.",
        )
    else:
        st.dataframe(df_filtered, width="stretch", hide_index=True)

    # Section 10 — Genuine Recorded Analytics Over Time
    scored_rows = [r for r in rows if r["Score (%)"] is not None]
    if len(scored_rows) >= 1:
        df_scores = pd.DataFrame(scored_rows)
        perf_chart = (
            alt.Chart(df_scores)
            .mark_line(point=True, color=PALETTE["accent"])
            .encode(
                x=alt.X("Attempt #:O", title="Recorded Scored Attempt #"),
                y=alt.Y("Score (%):Q", scale=alt.Scale(domain=[0, 100])),
                tooltip=[
                    "Attempt #",
                    "Activity Title",
                    "Assessment ID",
                    "Score (%)",
                    "Timestamp",
                ],
            )
            .properties(
                height=220, title="Recorded Assessment Performance Over Attempts (%)"
            )
        )
        st.altair_chart(perf_chart, width="stretch")
    from src.progress.history import mastery_history

    points = mastery_history(learner_state)
    if points:
        chart = (
            alt.Chart(pd.DataFrame(points))
            .mark_line(point=True)
            .encode(
                x="Attempt:Q",
                y=alt.Y("Mastery:Q", scale=alt.Scale(domain=[0, 1])),
                color="Skill:N",
                tooltip=["Attempt", "Skill", alt.Tooltip("Mastery:Q", format=".1%")],
            )
        )
        st.altair_chart(
            chart.properties(height=230, title="Mastery over recorded attempts"),
            width="stretch",
        )
    else:
        st.caption(
            "Mastery history starts with the first scored snapshot on this version."
        )


def show_standalone_progress_page() -> None:
    """Entrypoint for the standalone Progress Dashboard multipage view."""
    import streamlit as st

    st.set_page_config(page_title="Learner Progress Dashboard", page_icon="📊", layout="wide")
    inject_global_styles()

    snapshot = render_shared_sidebar("progress")
    state = snapshot["state"]
    summary = snapshot["summary"]

    render_page_header(
        "Learner Progress Dashboard",
        f"Real-time skill mastery, curriculum completion, gaps, budget, and history for {summary['learner_id']}.",
        eyebrow=f"{summary.get('curriculum_title', 'Python Fundamentals')} · {snapshot['source_label']}",
    )

    h1, h2, h3 = st.columns([2.2, 1.2, 1.2])
    with h1:
        st.caption(
            f"Last activity: `{state.get('last_activity_at') or 'No recorded activity'}` · "
            f"Data source: **{snapshot['source_label']}**"
        )
    with h2:
        if st.button("Refresh Data", width="stretch", key="progress_refresh_btn"):
            st.rerun()
    with h3:
        if st.button("Go to Assessment Demo", type="primary", width="stretch", key="progress_go_demo"):
            try:
                st.switch_page("pages/assessment_demo.py")
            except Exception:
                st.info("Open Assessment & Scoring Demo from the sidebar.")

    render_progress_dashboard(
        summary,
        learner_state=state,
        source_label=snapshot["source_label"],
    )


if __name__ == "__main__":
    show_standalone_progress_page()
