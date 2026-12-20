from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
from app.student_flow import load_policy, next_recommendation
from app.ui.state_manager import (
    list_available_learners,
    get_active_learner_state,
    commit_learner_state,
)
from src.api import identify_gaps
from src.common.constants import SKILL_IDS
from src.content.settings import curriculum_settings, save_settings
from src.learner.oversight import add_override, REASONS
from app.ui.theme import inject_global_styles, render_page_header, render_section_header


def render():
    from app.ui.state_manager import render_navigation

    with st.sidebar:
        render_navigation("educator")
    inject_global_styles()
    render_page_header(
        "Educator view",
        "One learner's evidence, the recommender's next step and why, and the controls to pin, block or redirect it.",
    )
    entries = list_available_learners()
    learner = st.selectbox("Learner code", [row["learner_id"] for row in entries])
    state, path, _ = get_active_learner_state(learner)
    policy, error = load_policy("Main RL policy")
    if error:
        st.error(error)
        return
    gaps = identify_gaps(state)
    low = ", ".join(g["skill_id"].replace("_", " ") for g in gaps)
    render_section_header("Where the learner stands")
    c1, c2, c3 = st.columns(3)
    c1.metric("Lessons completed", len(state["completed_lessons"]))
    c2.metric("Learning attempts used", state["learning_attempt_count"])
    c3.metric("Skills below target", len(gaps))
    st.write(
        f"Focus on {low}."
        if low
        else "Current evidence meets the target in every skill."
    )
    from src.progress.history import mastery_history

    progress = mastery_history(state)
    for skill in SKILL_IDS:
        values = [p["Mastery"] for p in progress if p["Skill"] == skill]
        if len(values) > 1:
            st.caption(
                f"{skill.replace('_', ' ').title()} moved from {values[0]:.0%} to {values[-1]:.0%} over the recorded path."
            )
    st.table(
        [
            {
                "Skill": s,
                "Mastery": f"{v['mastery']:.0%}"
                if v["has_evidence"]
                else "Not yet assessed",
                "Evidence items": v["evidence_count"],
                "Posterior SD": round(
                    (
                        v["alpha"]
                        * v["beta"]
                        / ((v["alpha"] + v["beta"]) ** 2 * (v["alpha"] + v["beta"] + 1))
                    )
                    ** 0.5,
                    3,
                ),
            }
            for s, v in state["skills"].items()
        ]
    )
    rec = next_recommendation(state, policy)
    if rec:
        render_section_header("Recommended next activity")
        st.markdown(f"**{rec['title']}**")
        from app.ui.recommendation import show_reason_panels

        show_reason_panels(rec, state)
    flags = [
        (r["activity_id"], r["engagement_flag"])
        for r in state["attempt_history"]
        if r.get("engagement_flag")
    ]
    flags += [(r["activity_id"], r["flag"]) for r in state.get("quality_flags", [])]
    if flags:
        st.caption(
            "Response patterns to discuss (no scoring penalty): "
            + ", ".join(a + " " + f.lower() for a, f in flags)
        )
    render_section_header("Learning path", "Every activity the learner has done, in order.")
    st.table(
        [
            {"Step": i, "Activity": r["activity_id"], "Type": r["activity_type"]}
            for i, r in enumerate(state["attempt_history"], 1)
        ]
    )
    render_section_header("Educator guidance", "Pin or block an activity, or send the learner back to a skill. Every change is logged.")
    kind = st.selectbox("Intervention", ["pin", "block", "remediate", "clear"])
    target = st.selectbox(
        "Target", list(SKILL_IDS) if kind == "remediate" else list(policy.action_table)
    )
    actor = st.text_input("Educator code", value="EDU-01")
    reason = st.selectbox("Reason", REASONS)
    if st.button("Save guidance"):
        try:
            updated = add_override(
                state, kind, target, actor, reason, policy.action_table
            )
            commit_learner_state(updated, path)
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    with st.expander("Guidance history"):
        st.table(state.get("educator_audit", []))
    with st.expander("Curriculum settings"):
        cfg = curriculum_settings()
        with st.form("curriculum_settings"):
            objective = st.text_area("Learning objective", value=cfg["objective"])
            graph = {
                s: st.multiselect(
                    f"Prerequisites for {s}",
                    [k for k in SKILL_IDS if k != s],
                    default=cfg["prerequisites"][s],
                )
                for s in SKILL_IDS
            }
            threshold = st.slider(
                "Mastery threshold", 0.05, 0.95, float(cfg["mastery_threshold"]), 0.05
            )
            confirmed = st.checkbox(
                "Map confirmed by educator", value=cfg["confirmed_by_educator"]
            )
            if st.form_submit_button("Save curriculum"):
                try:
                    save_settings(
                        dict(
                            objective=objective,
                            prerequisites=graph,
                            mastery_threshold=threshold,
                            confirmed_by_educator=confirmed,
                        )
                    )
                    st.success("Curriculum saved.")
                except ValueError as exc:
                    st.error(str(exc))


if __name__ == "__main__":
    render()
