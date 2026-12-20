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


def render():
    with st.sidebar:
        render_navigation("privacy")
    st.title("Responsible use")
    st.write(NOTICE)
    st.write(
        "Evaluation results describe simulated learners. An educator should interpret scores in context. Blank sets and uniform multi-item responses are flagged for discussion and retain their normal score."
    )
    st.write(
        "Local records store the learner code, selected goals and preferences, attempts, bounded course answers, scores, progress and any educator interventions. This demonstration is designed for a trusted local operator."
    )
    st.subheader("Your learning data")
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
