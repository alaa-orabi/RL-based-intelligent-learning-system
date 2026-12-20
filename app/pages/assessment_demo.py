"""Redesigned Assessment & Scoring Demo page for Person 1 + Person 2."""

from __future__ import annotations

from copy import deepcopy
import html
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.pages.progress_dashboard import render_progress_dashboard  # noqa: E402
from app.ui.state_manager import (  # noqa: E402
    build_assessment_catalog,
    build_full_activity_catalog,
    build_persisted_submission_outcome,
    commit_learner_state,
    get_active_learner_state,
    get_demo_state_path,
    get_last_session_submission,
    list_persisted_submissions,
    record_session_submission,
    render_shared_sidebar,
    reset_learner_state,
)
from app.ui.theme import (  # noqa: E402
    PALETTE,
    inject_global_styles,
    mastery_badge_html,
    render_empty_state,
    render_kpi_grid,
    render_page_header,
    render_section_header,
    status_badge_html,
)
from src.content.settings import curriculum_settings
from src.api import (  # noqa: E402
    check_eligibility,
    generate_attempt_id,
    generate_progress_summary,
    get_assessment_questions,
    get_eligible_activities,
    get_exercises,
    get_feedback,
    get_lessons,
    get_topics,
    identify_gaps,
    initialize_learner_state,
    load_learner_state,
    save_learner_state,
    score_assessment_by_id,
    update_learner_state,
    validate_student_payload,
)
from src.common.constants import (  # noqa: E402
    CURRICULUM_ID,
    DIAGNOSTIC_ASSESSMENT_ID,
    FINAL_ASSESSMENT_ID,
    FINAL_PASS_THRESHOLD,
    MAX_LEARNING_ACTIVITY_ATTEMPTS,
    MINIMUM_PRACTICE_PER_SKILL,
    SCHEMA_VERSION,
    SKILL_IDS,
)
from src.common.schemas import DuplicateActivityError, DuplicateAttemptError  # noqa: E402


def load_or_initialize_demo_state(
    learner_id: str,
    base_dir: str | Path | None = None,
) -> tuple[dict, Path]:
    """Load an existing persisted demo state or initialize and persist a fresh one."""
    state_path = get_demo_state_path(learner_id, base_dir=base_dir)
    if state_path.exists():
        return load_learner_state(state_path), state_path
    state = initialize_learner_state(learner_id, CURRICULUM_ID, list(SKILL_IDS))
    save_learner_state(state, state_path)
    return load_learner_state(state_path), state_path


def reset_demo_state(
    learner_id: str,
    base_dir: str | Path | None = None,
) -> tuple[dict, Path]:
    """Reset a demo learner back to zero-evidence initial state."""
    state_path = get_demo_state_path(learner_id, base_dir=base_dir)
    state = initialize_learner_state(learner_id, CURRICULUM_ID, list(SKILL_IDS))
    save_learner_state(state, state_path)
    return load_learner_state(state_path), state_path


def _practice_parent_map() -> dict[str, dict]:
    mapping: dict[str, dict] = {}
    for exercise in get_exercises():
        for qid in exercise.get("question_ids", []):
            assessment_id = f"PRAC{int(qid[2:]):03d}"
            mapping[assessment_id] = exercise
    return mapping


def get_eligible_assessment_options(
    learner_state: dict,
    prerequisite_map: dict | None = None,
    lessons: list[dict] | None = None,
) -> list[dict]:
    """Return all currently eligible diagnostic, practice, and final assessments."""
    prereqs = (
        prerequisite_map
        if prerequisite_map is not None
        else curriculum_settings()["prerequisites"]
    )
    lesson_list = lessons if lessons is not None else get_lessons()
    return get_eligible_activities(
        build_assessment_catalog(),
        learner_state,
        prereqs,
        lesson_list,
        {},
    )


def get_eligible_lesson_options(
    learner_state: dict,
    prerequisite_map: dict | None = None,
    lessons: list[dict] | None = None,
) -> list[dict]:
    """Return eligible lessons tagged with whether they are new or passive review."""
    prereqs = (
        prerequisite_map
        if prerequisite_map is not None
        else curriculum_settings()["prerequisites"]
    )
    lesson_list = lessons if lessons is not None else get_lessons()
    catalog = [
        {**lesson, "activity_id": lesson["lesson_id"], "activity_type": "lesson"}
        for lesson in lesson_list
    ]
    return get_eligible_activities(catalog, learner_state, prereqs, lesson_list, {})


def complete_eligible_lesson(
    learner_state: dict,
    lesson_id: str,
    state_path: str | Path,
) -> dict:
    """Complete a newly eligible lesson (passive reviews do not update state)."""
    lessons = get_lessons()
    lesson = next((item for item in lessons if item["lesson_id"] == lesson_id), None)
    if lesson is None:
        raise ValueError(f"Unknown lesson_id: {lesson_id}")
    if lesson_id in learner_state.get("completed_lessons", []):
        raise DuplicateActivityError(lesson_id)
    lesson_activity = {**lesson, "activity_id": lesson_id, "activity_type": "lesson"}
    if not check_eligibility(
        lesson_activity,
        learner_state,
        curriculum_settings()["prerequisites"],
        lessons,
        {},
    ):
        raise ValueError(f"Lesson {lesson_id} is locked by prerequisites or budget")

    attempt_id = generate_attempt_id(learner_state)
    updated = update_learner_state(learner_state, lesson_id, attempt_id, "lesson")
    return commit_learner_state(updated, state_path)


def get_safe_student_questions(assessment_id: str) -> list[dict]:
    """Fetch student-facing question views and verify no answer key leaked."""
    questions = get_assessment_questions(assessment_id, student_view=True)
    check = validate_student_payload(questions)
    if not check["valid"]:
        raise ValueError("Answer key leaked into student-facing question view")
    return questions


def compute_mastery_deltas(before_state: dict, after_state: dict) -> list[dict]:
    """Compute genuine per-skill mastery changes between two authoritative states."""
    deltas: list[dict] = []
    for skill_id in SKILL_IDS:
        before_s = before_state["skills"][skill_id]
        after_s = after_state["skills"][skill_id]
        before_pct = float(before_s["mastery"]) * 100.0
        after_pct = float(after_s["mastery"]) * 100.0
        delta_pp = after_pct - before_pct
        deltas.append({
            "skill_id": skill_id,
            "before_mastery": float(before_s["mastery"]),
            "after_mastery": float(after_s["mastery"]),
            "before_pct": before_pct,
            "after_pct": after_pct,
            "delta_pp": delta_pp,
            "before_has_evidence": bool(before_s["has_evidence"]),
            "after_has_evidence": bool(after_s["has_evidence"]),
            "before_evidence_count": int(before_s["evidence_count"]),
            "after_evidence_count": int(after_s["evidence_count"]),
            "before_status": before_s.get("mastery_status") or "Not yet assessed",
            "after_status": after_s.get("mastery_status") or "Not yet assessed",
            "before_alpha": float(before_s["alpha"]),
            "before_beta": float(before_s["beta"]),
            "after_alpha": float(after_s["alpha"]),
            "after_beta": float(after_s["beta"]),
            "changed": int(after_s["evidence_count"]) != int(before_s["evidence_count"]),
        })
    return deltas


def compute_gap_changes(before_gaps: list[dict], after_gaps: list[dict]) -> dict:
    """Compare previous and updated knowledge-gap lists using backend outputs."""
    before_map = {g["skill_id"]: g for g in before_gaps}
    after_map = {g["skill_id"]: g for g in after_gaps}
    resolved = [before_map[sid] for sid in before_map if sid not in after_map]
    newly_identified = [after_map[sid] for sid in after_map if sid not in before_map]
    remaining = [after_map[sid] for sid in after_map]
    severity_changes = []
    improved = []
    for sid, after_g in after_map.items():
        if sid in before_map:
            prev_g = before_map[sid]
            if prev_g["severity"] != after_g["severity"]:
                severity_changes.append({
                    "skill_id": sid,
                    "from_severity": prev_g["severity"],
                    "to_severity": after_g["severity"],
                })
            if after_g["mastery"] > prev_g["mastery"] + 1e-9:
                improved.append(after_g)
    for g in resolved:
        improved.append(g)
    return {
        "resolved": resolved,
        "newly_identified": newly_identified,
        "remaining": remaining,
        "severity_changes": severity_changes,
        "improved": improved,
    }


def submit_assessment_attempt(
    learner_state: dict,
    assessment_id: str,
    student_answers: dict,
    state_path: str | Path,
    *,
    attempt_id: str | None = None,
    assessment_mode: str = "official_final",
) -> dict:
    """Score answers, update state, persist, verify feedback, and summarize progress."""
    lessons = get_lessons()
    exercises = get_exercises()
    topics = get_topics()

    if assessment_id == DIAGNOSTIC_ASSESSMENT_ID:
        activity_type = "diagnostic"
        activity_id = DIAGNOSTIC_ASSESSMENT_ID
        descriptor = {
            "activity_id": activity_id,
            "assessment_id": assessment_id,
            "activity_type": activity_type,
        }
    elif assessment_id == FINAL_ASSESSMENT_ID:
        activity_type = "final"
        activity_id = FINAL_ASSESSMENT_ID
        descriptor = {
            "activity_id": activity_id,
            "assessment_id": assessment_id,
            "activity_type": activity_type,
            "assessment_mode": assessment_mode,
        }
    else:
        parent = _practice_parent_map().get(assessment_id)
        if parent is None:
            raise ValueError(f"Unknown assessment_id: {assessment_id}")
        activity_type = "practice"
        activity_id = parent["exercise_id"]
        descriptor = {
            "activity_id": activity_id,
            "assessment_id": assessment_id,
            "exercise_id": activity_id,
            "lesson_id": parent["lesson_id"],
            "activity_type": activity_type,
        }

    if not check_eligibility(
        descriptor, learner_state, curriculum_settings()["prerequisites"], lessons, {}
    ):
        raise ValueError(f"Assessment {assessment_id} is not currently eligible")

    before_state = deepcopy(learner_state)
    before_gaps = identify_gaps(before_state)

    answers_payload = (
        dict(student_answers)
        if student_answers
        else {q["question_id"]: None for q in get_safe_student_questions(assessment_id)}
    )
    assigned_attempt_id = attempt_id or generate_attempt_id(learner_state)
    score_result = score_assessment_by_id(assessment_id, answers_payload)
    if activity_type == "final":
        score_result["assessment_mode"] = assessment_mode

    updated_state = update_learner_state(
        learner_state,
        activity_id,
        assigned_attempt_id,
        activity_type,
        score_result,
        assessment_id,
        answers_payload,
    )
    persisted_state = commit_learner_state(updated_state, state_path)

    learner_id = persisted_state["learner_id"]
    if assessment_id == FINAL_ASSESSMENT_ID:
        aggregate = get_feedback(
            learner_id,
            FINAL_ASSESSMENT_ID,
            assigned_attempt_id,
            submission_store=persisted_state,
        )
        feedback_payload = {"mode": "aggregate_only", "summary": aggregate}
    else:
        items = [
            get_feedback(
                learner_id,
                assessment_id,
                assigned_attempt_id,
                qid,
                persisted_state,
            )
            for qid in answers_payload
        ]
        feedback_payload = {"mode": "per_question", "items": items}

    eligible_after = get_eligible_activities(
        build_full_activity_catalog(lessons, exercises),
        persisted_state,
        curriculum_settings()["prerequisites"],
        lessons,
        {},
    )
    after_gaps = identify_gaps(persisted_state)
    summary = generate_progress_summary(
        persisted_state,
        topics,
        lessons,
        exercises,
        eligible_after,
    )

    return {
        "before_state": before_state,
        "state": persisted_state,
        "activity_id": activity_id,
        "activity_type": activity_type,
        "assessment_id": assessment_id,
        "attempt_id": assigned_attempt_id,
        "score_result": score_result,
        "feedback": feedback_payload,
        "before_gaps": before_gaps,
        "gaps": after_gaps,
        "gap_changes": compute_gap_changes(before_gaps, after_gaps),
        "mastery_deltas": compute_mastery_deltas(before_state, persisted_state),
        "summary": summary,
    }


def _pending_attempt_key(learner_id: str, assessment_id: str, mode: str) -> str:
    return f"pending_attempt::{learner_id}::{assessment_id}::{mode}"


def _describe_assessment_lock(descriptor: dict, state: dict) -> str:
    """Provide a human-readable explanation for why an assessment is locked."""
    kind = descriptor["activity_type"]
    terminated = state.get("learning_status") == "terminated"
    budget_used = int(state.get("learning_attempt_count", 0))
    attempts = state.get("assessment_attempts", {})

    if kind == "diagnostic":
        if terminated:
            return "Learning terminated; only Exit Evaluation is available."
        if attempts.get(DIAGNOSTIC_ASSESSMENT_ID) or DIAGNOSTIC_ASSESSMENT_ID in state.get("completed_activities", []):
            return "Already completed (diagnostic is single-attempt)."
        return "Unavailable."
    if kind == "practice":
        if terminated:
            return "Learning terminated; only Exit Evaluation is available."
        if budget_used >= MAX_LEARNING_ACTIVITY_ATTEMPTS:
            return f"Learning budget exhausted ({budget_used}/{MAX_LEARNING_ACTIVITY_ATTEMPTS})."
        return f"Complete associated lesson {descriptor.get('lesson_id')} first."
    if kind == "final":
        mode = descriptor.get("assessment_mode", "official_final")
        if attempts.get(FINAL_ASSESSMENT_ID) or state.get("final_assessment"):
            return "Already submitted (final assessment is single-attempt)."
        if mode == "exit_evaluation":
            return "Available only when learning terminates due to budget exhaustion."
        if terminated:
            return "Official final is unavailable after termination; use Exit Evaluation."
        min_req = ", ".join(f"{k}: {v}" for k, v in MINIMUM_PRACTICE_PER_SKILL.items())
        return f"Requires all {len(get_lessons())} lessons and minimum completed exercises ({min_req})."
    return "Locked."


def _render_lessons_tab(
    state: dict, state_path: Path, topics: list[dict], lessons: list[dict]
) -> None:
    import streamlit as st

    render_section_header(
        "Curriculum Lessons",
        "Complete unlocked lessons or passively review completed lessons (0 budget cost).",
    )
    topic_name_map = {t["topic_id"]: t["name"] for t in topics}
    completed_lessons = set(state.get("completed_lessons", []))
    max_lesson_diff = max((int(le.get("difficulty", 1)) for le in lessons), default=1)
    learner_scope = state["learner_id"]

    f1, f2, f3, f4 = st.columns(4)
    topic_filter = f1.selectbox(
        "Filter by Topic",
        ["All"] + [t["topic_id"] for t in topics],
        key=f"lesson_filter_topic::{learner_scope}",
    )
    skill_filter = f2.selectbox(
        "Filter by Skill",
        ["All"] + list(SKILL_IDS),
        key=f"lesson_filter_skill::{learner_scope}",
    )
    comp_filter = f3.selectbox(
        "Completion",
        ["All", "Completed", "Incomplete"],
        key=f"lesson_filter_comp::{learner_scope}",
    )
    elig_filter = f4.selectbox(
        "Eligibility",
        ["All", "Available", "Locked"],
        key=f"lesson_filter_elig::{learner_scope}",
    )

    filtered_count = 0
    for lesson in lessons:
        lid = lesson["lesson_id"]
        is_completed = lid in completed_lessons
        is_eligible = check_eligibility(
            {**lesson, "activity_id": lid, "activity_type": "lesson"},
            state,
            curriculum_settings()["prerequisites"],
            lessons,
            {},
        )
        if topic_filter != "All" and lesson["topic_id"] != topic_filter:
            continue
        if skill_filter != "All" and lesson["skill_id"] != skill_filter:
            continue
        if comp_filter == "Completed" and not is_completed:
            continue
        if comp_filter == "Incomplete" and is_completed:
            continue
        if elig_filter == "Available" and not is_eligible:
            continue
        if elig_filter == "Locked" and is_eligible:
            continue

        filtered_count += 1
        prereqs = curriculum_settings()["prerequisites"].get(lesson["skill_id"], [])
        prereq_text = ", ".join(prereqs) if prereqs else "None"
        status_html = (
            status_badge_html("Completed (Reviewable)", "success")
            if is_completed
            else (
                status_badge_html("Available", "accent")
                if is_eligible
                else status_badge_html("Locked", "warning")
            )
        )

        st.markdown(
            f"""
            <div class="pls-card">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                    <div>
                        <strong style="color:{PALETTE["primary"]};">{html.escape(lid)} — {html.escape(lesson["title"])}</strong>
                        <span style="color:{PALETTE["secondary_text"]};font-size:0.84rem;margin-left:0.5rem;">
                            Topic: {html.escape(topic_name_map.get(lesson["topic_id"], lesson["topic_id"]))} ·
                            Skill: <code>{html.escape(lesson["skill_id"])}</code> ·
                            Difficulty {lesson["difficulty"]}/{max_lesson_diff} · ~{lesson["estimated_minutes"]} min
                        </span>
                    </div>
                    <div>{status_html}</div>
                </div>
                <div style="font-size:0.83rem;color:{PALETTE["secondary_text"]};margin-top:0.35rem;">
                    <strong>Prerequisites:</strong> {html.escape(prereq_text)} ({int(curriculum_settings()["mastery_threshold"] * 100)}% evidenced mastery)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander(f"Open {lid}: {lesson['title']}"):
            st.markdown("**Learning Objectives**")
            for obj in lesson.get("learning_objectives", []):
                st.write(f"- {obj}")
            st.markdown("**Lesson Content**")
            st.write(lesson["content"])
            for ex in lesson.get("examples", []):
                st.code(ex["code"], language="python")
                st.caption(ex["explanation"])

            if is_completed:
                st.info(
                    "Passive review mode: viewing a completed lesson does not consume budget or change mastery."
                )
            elif is_eligible:
                if st.button(
                    f"Complete {lid}",
                    key=f"complete_btn::{state['learner_id']}::{lid}",
                    type="primary",
                ):
                    try:
                        complete_eligible_lesson(state, lid, state_path)
                        st.success(f"Completed lesson {lid}.")
                        st.rerun()
                    except (
                        DuplicateActivityError,
                        DuplicateAttemptError,
                        ValueError,
                    ) as exc:
                        st.error(str(exc))
            else:
                st.warning(
                    f"Locked: requires >= {int(curriculum_settings()['mastery_threshold'] * 100)}% evidenced mastery in [{prereq_text}] "
                    f"and available attempt budget."
                )

    if filtered_count == 0:
        render_empty_state(
            "No matching lessons", "Adjust the filters above to view lessons."
        )


def _render_assessments_tab(state: dict, state_path: Path, lessons: list[dict]) -> None:
    import streamlit as st

    learner_id = state["learner_id"]
    render_section_header(
        "Assessment Selection & Execution",
        "Student-facing question views with answer-key protection, live progress, and verified scoring.",
    )

    catalog = build_assessment_catalog()
    eligible_items = get_eligible_activities(
        catalog, state, curriculum_settings()["prerequisites"], lessons, {}
    )
    eligible_keys = {
        (item["assessment_id"], item.get("assessment_mode", "official_final")): item
        for item in eligible_items
    }

    with st.expander("View All Assessments & Availability Status"):
        diag_count = len(get_safe_student_questions(DIAGNOSTIC_ASSESSMENT_ID))
        final_count = len(get_safe_student_questions(FINAL_ASSESSMENT_ID))
        for entry in catalog:
            aid = entry["assessment_id"]
            mode = entry.get("assessment_mode", "official_final")
            elig_entry = eligible_keys.get((aid, mode))
            if elig_entry:
                e_mode = elig_entry.get("eligibility_mode", "new")
                status_text = f"Eligible ({e_mode})"
            else:
                status_text = f"Locked — {_describe_assessment_lock(entry, state)}"
            q_count = (
                diag_count
                if aid == DIAGNOSTIC_ASSESSMENT_ID
                else (final_count if aid == FINAL_ASSESSMENT_ID else 1)
            )
            skills_txt = ", ".join(entry.get("skill_ids", []))
            st.write(
                f"- **{entry['title']}** | Skills: `{skills_txt}` | Questions: {q_count} | *{status_text}*"
            )

    if not eligible_items:
        render_empty_state(
            "No eligible assessments right now",
            "Complete an unlocked lesson in Tab 1 to unlock its practice assessments, or review your final status.",
        )
        return

    option_map = {}
    for item in eligible_items:
        mode = item.get("assessment_mode", "official_final")
        elig_mode = item.get("eligibility_mode", "new")
        label = f"{item['title']} [{elig_mode}]"
        option_map[label] = (item["assessment_id"], mode, item)

    selected_label = st.selectbox(
        "Choose an eligible assessment",
        options=list(option_map.keys()),
        key=f"select_assessment::{learner_id}",
    )
    assessment_id, assessment_mode, descriptor = option_map[selected_label]
    questions = get_safe_student_questions(assessment_id)
    total_q = len(questions)

    attempt_key = _pending_attempt_key(learner_id, assessment_id, assessment_mode)
    if attempt_key not in st.session_state:
        st.session_state[attempt_key] = generate_attempt_id(state)
    pending_attempt_id = st.session_state[attempt_key]

    recorded_attempts = {
        item.get("attempt_id") for item in state.get("attempt_history", [])
    }
    if pending_attempt_id in recorded_attempts:
        pending_attempt_id = generate_attempt_id(state)
        st.session_state[attempt_key] = pending_attempt_id

    draft_key = f"draft_answers::{learner_id}::{assessment_id}::{assessment_mode}::{pending_attempt_id}"
    draft: dict[str, str | None] = st.session_state.setdefault(draft_key, {})

    answered_count = sum(
        1 for q in questions if draft.get(q["question_id"]) not in (None, "")
    )
    unanswered_count = total_q - answered_count

    render_kpi_grid(
        [
            {
                "label": "Assessment",
                "value": assessment_id,
                "sub": descriptor.get("eligibility_mode", "new").title(),
            },
            {
                "label": "Total Questions",
                "value": total_q,
                "sub": f"Attempt: {pending_attempt_id}",
            },
            {
                "label": "Answered",
                "value": answered_count,
                "sub": "Saved in current draft",
            },
            {
                "label": "Unanswered",
                "value": unanswered_count,
                "sub": "Blank answers earn 0",
            },
        ],
        columns_per_row=4,
    )
    st.progress(answered_count / total_q if total_q else 0.0)

    view_mode = "All Questions"
    if total_q > 1:
        view_mode = st.radio(
            "Question navigation mode",
            options=["All Questions", "Step-by-Step"],
            horizontal=True,
            key=f"nav_mode::{learner_id}::{assessment_id}",
        )

    idx_key = f"q_idx::{learner_id}::{assessment_id}::{pending_attempt_id}"
    current_idx = int(st.session_state.get(idx_key, 0))
    current_idx = max(0, min(current_idx, total_q - 1))

    if view_mode == "Step-by-Step" and total_q > 1:
        nav_c1, nav_c2, nav_c3 = st.columns([1, 2, 1])
        with nav_c1:
            if st.button(
                "Previous Question", disabled=current_idx == 0, key=f"prev_q::{idx_key}"
            ):
                st.session_state[idx_key] = current_idx - 1
                st.rerun()
        with nav_c2:
            st.caption(f"Question {current_idx + 1} of {total_q}")
        with nav_c3:
            if st.button(
                "Next Question",
                disabled=current_idx >= total_q - 1,
                key=f"next_q::{idx_key}",
            ):
                st.session_state[idx_key] = current_idx + 1
                st.rerun()
        visible_questions = [(current_idx + 1, questions[current_idx])]
    else:
        visible_questions = list(enumerate(questions, start=1))

    for q_num, q in visible_questions:
        qid = q["question_id"]
        st.markdown(
            f"""
            <div class="pls-card">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;">
                    <strong>Question {q_num} of {total_q} · <code>{html.escape(qid)}</code></strong>
                    <span>{status_badge_html(q["question_type"].upper(), "accent")}
                    {status_badge_html(f"Skill: {q['skill_id']}", "neutral")}
                    {status_badge_html(f"Diff {q['difficulty']} · {q['points']} pt", "neutral")}</span>
                </div>
                <p style="margin:0.65rem 0 0.25rem 0;font-size:0.98rem;">{html.escape(q["question_text"])}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if q.get("code_snippet"):
            st.code(q["code_snippet"], language="python")

        widget_key = f"ans_{learner_id}_{assessment_id}_{assessment_mode}_{pending_attempt_id}_{qid}"
        existing_val = draft.get(qid)
        if q["question_type"] == "mcq":
            options = q.get("options", [])
            preset_idx = (
                options.index(existing_val) if existing_val in options else None
            )
            selected_opt = st.radio(
                f"Select answer for {qid}",
                options=options,
                index=preset_idx,
                key=widget_key,
            )
            draft[qid] = selected_opt
        else:
            raw = st.text_input(
                f"Your answer for {qid} ({q['question_type']})",
                value=str(existing_val) if existing_val is not None else "",
                key=widget_key,
                placeholder="Enter exact numeric or program output value",
            )
            draft[qid] = raw.strip() if raw.strip() else None

    full_answers = {q["question_id"]: draft.get(q["question_id"]) for q in questions}

    if st.button(
        "Submit & Score Answers",
        type="primary",
        key=f"submit_btn::{learner_id}::{assessment_id}::{assessment_mode}",
    ):
        try:
            outcome = submit_assessment_attempt(
                state,
                assessment_id,
                full_answers,
                state_path,
                attempt_id=pending_attempt_id,
                assessment_mode=assessment_mode,
            )
            # Rotate pending attempt ID and clear draft for the completed attempt.
            st.session_state[attempt_key] = generate_attempt_id(outcome["state"])
            st.session_state.pop(draft_key, None)
            st.session_state.pop(idx_key, None)
            record_session_submission(learner_id, outcome)
            st.session_state[f"last_notice::{learner_id}"] = (
                f"Scored and persisted attempt `{outcome['attempt_id']}`: "
                f"{outcome['score_result']['percentage']:.1f}% "
                f"({outcome['score_result']['total_earned_points']:.0f}/"
                f"{outcome['score_result']['total_max_points']:.0f} points)"
            )
            st.rerun()
        except (
            DuplicateAttemptError,
            DuplicateActivityError,
            ValueError,
            TypeError,
        ) as exc:
            st.error(f"Submission rejected: {exc}")


def _render_results_and_feedback_tab(learner_state: dict) -> None:
    import altair as alt
    import pandas as pd
    import streamlit as st

    learner_id = learner_state["learner_id"]
    last_notice = st.session_state.get(f"last_notice::{learner_id}")
    if last_notice:
        st.success(last_notice)

    outcome = get_last_session_submission(learner_id)
    recovered_from_disk = False
    if not outcome:
        persisted_submissions = list_persisted_submissions(learner_state)
        if persisted_submissions:
            selected_attempt_id = persisted_submissions[0].get("attempt_id")
            if len(persisted_submissions) > 1:
                labels = {
                    rec["attempt_id"]: (
                        f"{rec['attempt_id']} · {rec['assessment_id']} "
                        f"({rec.get('created_at') or 'persisted'})"
                    )
                    for rec in persisted_submissions
                    if rec.get("attempt_id")
                }
                attempt_options = list(labels.keys())
                selected_attempt_id = st.selectbox(
                    "Persisted Verified Submissions",
                    options=attempt_options,
                    format_func=lambda aid: labels.get(aid, aid),
                    key=f"persisted_attempt_select::{learner_id}",
                )
            outcome = build_persisted_submission_outcome(
                learner_state, selected_attempt_id
            )
            recovered_from_disk = outcome is not None

    if not outcome:
        render_empty_state(
            "No assessment submitted yet",
            f"Submit an eligible assessment for {learner_id} in Tab 2 to inspect live scoring, "
            "mastery changes, knowledge-gap updates, and verified feedback.",
        )
        return

    if recovered_from_disk:
        st.info(
            f"Recovered verified submission **{outcome['attempt_id']}** "
            f"({outcome['assessment_id']}) from persisted learner state. "
            "Per-attempt before/after deltas require a live session submission, "
            "while current persisted mastery, gaps, and authorized feedback are shown below."
        )

    score_result = outcome["score_result"]
    fb = outcome["feedback"]
    q_results = score_result.get("question_results") or []
    if q_results:
        correct_count = sum(1 for item in q_results if item.get("correct"))
        incorrect_count = len(q_results) - correct_count
        breakdown_value = f"{correct_count} / {incorrect_count}"
        breakdown_sub = f"{len(q_results)} total questions"
        breakdown_label = "Correct / Incorrect"
    else:
        q_count = int(
            score_result.get("question_count")
            or len(score_result.get("skill_scores", {}))
            or 0
        )
        breakdown_label = "Assessed Scope"
        breakdown_value = f"{q_count} questions"
        breakdown_sub = (
            "Aggregate summary only"
            if fb["mode"] == "aggregate_only"
            else "From persisted record"
        )

    earned_pts = score_result.get("total_earned_points")
    max_pts = score_result.get("total_max_points")
    points_sub = (
        f"{earned_pts:.0f} / {max_pts:.0f} pts"
        if earned_pts is not None and max_pts is not None
        else f"Normalized score: {float(score_result.get('normalized_score', 0.0)):.3f}"
    )

    # Section 8 — Dynamic Results
    render_section_header(
        "Scoring Results",
        f"Verified scoring output for {outcome['assessment_id']} (Attempt {outcome['attempt_id']}).",
    )
    cards = [
        {
            "label": "Score",
            "value": f"{score_result['percentage']:.1f}%",
            "sub": points_sub,
        },
        {
            "label": breakdown_label,
            "value": breakdown_value,
            "sub": breakdown_sub,
        },
        {
            "label": "Attempt ID",
            "value": outcome["attempt_id"].split("-")[-1],
            "sub": outcome["attempt_id"],
        },
        {
            "label": "Persistence Status",
            "value": "Verified",
            "sub": f"Persisted: {outcome['state'].get('persistence', {}).get('persisted', False)}",
        },
    ]
    if score_result.get("passed") is not None:
        cards.append(
            {
                "label": "Pass / Fail",
                "value": "Passed" if score_result["passed"] else "Not Passed",
                "sub": f"Threshold {int(FINAL_PASS_THRESHOLD * 100)}%",
            }
        )
    render_kpi_grid(cards, columns_per_row=len(cards))

    skill_scores = score_result.get("skill_scores", {})
    if skill_scores:
        st.markdown("**Skill-Level Assessment Performance**")
        s_cols = st.columns(len(skill_scores))
        for col, (sid, val) in zip(s_cols, skill_scores.items()):
            col.metric(sid, f"{float(val) * 100:.1f}%")

    # Section 9 — Mastery Comparison / Persisted Mastery Snapshot
    deltas = outcome.get("mastery_deltas")
    if deltas:
        render_section_header(
            "Mastery Before & After Comparison",
            "Genuine per-skill Beta mastery captured immediately before and after this submission.",
        )
        affected = [d for d in deltas if d["changed"]] or deltas

        chart_rows = []
        for d in affected:
            before_label = (
                f"{d['before_pct']:.1f}%"
                if d["before_has_evidence"]
                else f"{d['before_pct']:.1f}% (Prior)"
            )
            delta_str = f"{d['delta_pp']:+.1f} pp"
            st.markdown(
                f"""
                <div class="pls-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                        <strong><code>{html.escape(d["skill_id"])}</code></strong>
                        <span>{mastery_badge_html(d["before_status"])} → {mastery_badge_html(d["after_status"])}</span>
                    </div>
                    <div style="font-size:0.88rem;margin-top:0.4rem;">
                        <strong>Mastery:</strong> {before_label} → <strong>{d["after_pct"]:.1f}%</strong>
                        (<strong>{delta_str}</strong>) &nbsp;|&nbsp;
                        <strong>Evidence count:</strong> {d["before_evidence_count"]} → {d["after_evidence_count"]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            chart_rows.append(
                {
                    "Skill": d["skill_id"],
                    "Stage": "Before",
                    "Mastery (%)": round(d["before_pct"], 2),
                }
            )
            chart_rows.append(
                {
                    "Skill": d["skill_id"],
                    "Stage": "After",
                    "Mastery (%)": round(d["after_pct"], 2),
                }
            )

        if chart_rows:
            df = pd.DataFrame(chart_rows)
            chart = (
                alt.Chart(df)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("Mastery (%):Q", scale=alt.Scale(domain=[0, 100])),
                    y=alt.Y("Skill:N", sort=None),
                    yOffset="Stage:N",
                    color=alt.Color(
                        "Stage:N",
                        scale=alt.Scale(
                            domain=["Before", "After"],
                            range=[PALETTE["neutral"], PALETTE["accent"]],
                        ),
                    ),
                    tooltip=["Skill", "Stage", "Mastery (%)"],
                )
                .properties(
                    height=max(140, 65 * len(affected)),
                    title="Per-Skill Mastery Before vs After (%)",
                )
            )
            st.altair_chart(chart, width="stretch")

        # Section 10 — Knowledge Gap Changes
        render_section_header(
            "Knowledge Gap Changes",
            "Comparison between previous and updated backend gap analysis.",
        )
        gc = outcome.get("gap_changes", {})
        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown("**Resolved Gaps**")
            if gc.get("resolved"):
                for item in gc["resolved"]:
                    st.success(f"{item['skill_id']} (resolved)")
            else:
                st.caption("None resolved in this attempt.")
        with g2:
            st.markdown("**Improved / Severity Changed**")
            if gc.get("severity_changes"):
                for ch in gc["severity_changes"]:
                    st.info(
                        f"{ch['skill_id']}: {ch['from_severity']} → {ch['to_severity']}"
                    )
            elif gc.get("improved"):
                for item in gc["improved"]:
                    st.info(f"{item['skill_id']} improved")
            else:
                st.caption("No severity changes.")
        with g3:
            st.markdown("**Remaining Gaps**")
            if gc.get("remaining"):
                for item in gc["remaining"]:
                    st.write(
                        f"- **{item['skill_id']}** ({item['severity']} · {item['reason']})"
                    )
            else:
                st.success("No remaining knowledge gaps.")
    else:
        render_section_header(
            "Current Persisted Skill Mastery",
            "Persisted per-skill Beta mastery retrieved from stored learner state.",
        )
        skills_map = outcome["state"].get("skills", {})
        for sid, sdata in skills_map.items():
            pct = float(sdata.get("mastery", 0.0)) * 100.0
            status_txt = (
                (sdata.get("mastery_status") or sdata.get("status"))
                if sdata.get("has_evidence")
                else "Not yet assessed"
            )
            st.markdown(
                f"""
                <div class="pls-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                        <strong><code>{html.escape(sid)}</code></strong>
                        <span>{mastery_badge_html(status_txt)}</span>
                    </div>
                    <div style="font-size:0.88rem;margin-top:0.4rem;">
                        <strong>Mastery:</strong> {pct:.1f}% &nbsp;|&nbsp;
                        <strong>Evidence count:</strong> {int(sdata.get("evidence_count", 0))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        render_section_header(
            "Current Knowledge Gaps",
            "Persisted backend gap analysis for the active learner.",
        )
        current_gaps = outcome.get("gaps", [])
        if current_gaps:
            for item in current_gaps:
                st.write(
                    f"- **{item['skill_id']}** ({item['severity']} · {item['reason']})"
                )
        else:
            st.success("No remaining knowledge gaps.")

    # Section 11 — Verified Feedback
    render_section_header(
        "Verified Feedback", "Authorized feedback retrieved from persisted state only."
    )
    if fb["mode"] == "aggregate_only":
        agg = fb["summary"]
        st.info(
            "Final assessment feedback is aggregate-only (individual answers and explanations are protected)."
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Final Score", f"{agg['percentage']:.1f}%")
        c2.metric("Result", "Passed" if agg["passed"] else "Not Passed")
        c3.metric("Course Completed", "Yes" if agg["completion"] else "No")
        if agg.get("general_areas"):
            st.warning(
                f"Areas needing improvement (<{int(FINAL_PASS_THRESHOLD * 100)}%): {', '.join(agg['general_areas'])}"
            )
    else:
        for item in fb["items"]:
            if item["correct"]:
                st.success(f"**{item['question_id']}** — Correct!")
            else:
                st.error(f"**{item['question_id']}** — Revisit this skill.")

    # Section 12 — Developer Details
    with st.expander("Developer Details (Technical Inspection)"):
        st.json(
            {
                "schema_version": SCHEMA_VERSION,
                "learner_id": outcome["state"]["learner_id"],
                "activity_id": outcome["activity_id"],
                "assessment_id": outcome["assessment_id"],
                "attempt_id": outcome["attempt_id"],
                "persistence": outcome["state"].get("persistence"),
                "learning_attempt_count": outcome["state"].get(
                    "learning_attempt_count"
                ),
                "learning_status": outcome["state"].get("learning_status"),
                "skill_parameters": (
                    {
                        d["skill_id"]: {
                            "alpha": d["after_alpha"],
                            "beta": d["after_beta"],
                            "evidence_count": d["after_evidence_count"],
                        }
                        for d in deltas
                    }
                    if deltas
                    else {
                        sid: {
                            "alpha": sdata.get("alpha"),
                            "beta": sdata.get("beta"),
                            "evidence_count": sdata.get("evidence_count"),
                        }
                        for sid, sdata in outcome["state"].get("skills", {}).items()
                    }
                ),
            }
        )


def render_assessment_demo() -> None:
    """Render the redesigned interactive Assessment & Scoring Demo."""
    import streamlit as st

    st.set_page_config(
        page_title="Assessment & Scoring Demo", page_icon="📝", layout="wide"
    )
    inject_global_styles()

    snapshot = render_shared_sidebar("assessment")
    state = snapshot["state"]
    state_path = snapshot["state_path"]
    summary = snapshot["summary"]
    topics = snapshot["topics"]
    lessons = snapshot["lessons"]
    budget = summary["activity_budget"]

    render_page_header(
        "Assessment & Scoring Demo",
        f"Interactive demonstration of Person 1 & Person 2 engines for {summary['learner_id']}.",
        eyebrow=f"{summary.get('curriculum_title', 'Python Fundamentals')} · {snapshot['source_label']}",
    )

    # Section 1 — Assessment Header KPIs
    eligible_assessments = get_eligible_assessment_options(
        state, curriculum_settings()["prerequisites"], lessons
    )
    render_kpi_grid(
        [
            {
                "label": "Selected Learner",
                "value": summary["learner_id"],
                "sub": snapshot["source_label"],
            },
            {
                "label": "Learning Status",
                "value": summary["learning_status"].title(),
                "sub": f"Curriculum: {summary['curriculum_id']}",
            },
            {
                "label": "Learning Budget",
                "value": f"{budget['used']} / {budget['limit']}",
                "sub": f"{budget['remaining']} attempts remaining",
            },
            {
                "label": "Eligible Assessments",
                "value": len(eligible_assessments),
                "sub": "Ready to attempt",
            },
        ],
        columns_per_row=4,
    )

    # Section 2 — Organized Workspace
    tab_lessons, tab_assessments, tab_results, tab_progress = st.tabs(
        [
            "1. Lessons",
            "2. Assessments",
            "3. Results & Feedback",
            "4. Progress Overview",
        ]
    )
    with tab_lessons:
        _render_lessons_tab(state, state_path, topics, lessons)
    with tab_assessments:
        _render_assessments_tab(state, state_path, lessons)
    with tab_results:
        _render_results_and_feedback_tab(state)
    with tab_progress:
        render_progress_dashboard(summary, learner_state=state)


if __name__ == "__main__":
    render_assessment_demo()
