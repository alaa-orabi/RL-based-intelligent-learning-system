from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
import streamlit as st
from src.learner.privacy import NOTICE, export_learner_data, delete_learner_data
from app.ui.state_manager import (
    list_available_learners,
    get_active_learner_state,
    clear_learner_session_cache,
    get_demo_state_dir,
    render_navigation,
)
from app.ui.theme import inject_global_styles, render_page_header, render_section_header
import html


def render():
    with st.sidebar:
        render_navigation("privacy")
    inject_global_styles()
    render_page_header(
        "Responsible use",
        "What this prototype does and does not do, what it stores, and how a learner can take or delete their data.",
    )
    cards = [
        ("What it is", NOTICE),
        ("How to read the results",
         "Evaluation results describe simulated learners. An educator should interpret scores in context. Blank sets "
         "and uniform multi-item responses are flagged for discussion and retain their normal score."),
        ("What is stored",
         "Local records store the learner code, selected goals and preferences, attempts, bounded course answers, "
         "scores, progress and any educator interventions. This demonstration is designed for a trusted local operator."),
    ]
    for col, (title, text) in zip(st.columns(3), cards):
        col.markdown(
            f'<div class="pls-card" style="min-height:12.5rem"><div class="pls-card-title">{html.escape(title)}</div>'
            f'<div class="pls-card-text">{html.escape(text)}</div></div>',
            unsafe_allow_html=True,
        )
    render_section_header("Your learning data", "Export a learner's saved progress, or delete it from this computer.")
    codes = [
        r["learner_id"] for r in list_available_learners() if r["state_path"].is_file()
    ]
    if not codes:
        st.caption("There are no saved learner records.")
        return
    learner = st.selectbox("Saved learner code", codes)
    state, _, _ = get_active_learner_state(learner)
    st.download_button(
        "Export progress as JSON",
        json.dumps(export_learner_data(state), indent=2),
        file_name=f"{learner}_progress.json",
        mime="application/json",
    )
    confirm = st.checkbox(
        f"Permanently delete saved progress for {learner}", key=f"erase::{learner}"
    )
    if st.button("Delete learner data", disabled=not confirm):
        if delete_learner_data(learner, get_demo_state_dir()):
            clear_learner_session_cache(learner)
            st.success("Saved progress deleted.")
            st.rerun()


if __name__ == "__main__":
    render()
