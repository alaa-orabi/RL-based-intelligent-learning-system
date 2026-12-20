from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import streamlit as st
from app.ui.state_manager import list_available_learners
from src.api import load_learner_state
from src.progress.cohort import summarize_cohort
from src.simulator import LearningEnv, PROFILE_NAMES
from src.rl import QLearningPolicy


@st.cache_data(show_spinner=False)
def simulated_indicators(k, policy_stamp, curriculum_stamp):
    env = LearningEnv()
    policy = QLearningPolicy.load()

    def records():
        for i in range(18):
            obs, _ = env.reset(PROFILE_NAMES[i % len(PROFILE_NAMES)], 2_600_000 + i)
            while True:
                obs, _, done, truncated, _ = env.step(policy(obs))
                if done or truncated:
                    break
            yield env.offline_learner_record()

    return summarize_cohort(records(), k)


def render():
    from app.ui.state_manager import render_navigation

    with st.sidebar:
        render_navigation("institution")
    st.title("Institution indicators")
    source = st.radio("Cohort", ["Saved learners", "Simulated demonstration"])
    k = st.number_input(
        "Minimum distinct learners", min_value=5, max_value=1000, value=5
    )
    if source == "Saved learners":
        result = summarize_cohort(
            (
                load_learner_state(row["state_path"])
                for row in list_available_learners()
                if row["state_path"].exists()
            ),
            k,
        )
    else:
        from src.rl.policy import DEFAULT_POLICY_PATH
        from src.content.settings import CONFIG_FILE

        result = simulated_indicators(
            k, DEFAULT_POLICY_PATH.stat().st_mtime_ns, CONFIG_FILE.stat().st_mtime_ns
        )
        st.caption("Generated learners from the teaching simulator.")
    if result["suppressed"]:
        st.info(
            "Indicators are hidden until the minimum distinct cohort size is reached."
        )
        return
    cols = st.columns(4)
    for col, (label, value) in zip(
        cols,
        [
            ("Learners", result["learners"]),
            ("Completion", f"{result['completion_rate']:.1%}"),
            ("Average attempts", f"{result['average_attempts']:.1f}"),
            ("Exit evaluation", f"{result['exit_rate']:.1%}"),
        ],
    ):
        col.metric(label, value)
    st.subheader("Mastery distribution")
    st.table(result["mastery"])
    st.subheader("Material needing improvement")
    st.table(result["material"])
    st.subheader("Item analysis")
    st.caption(
        "Difficulty is the first-response error rate. Discrimination correlates first-response correctness with the mean on the other observed items. A blank indicates insufficient variation or contributors."
    )
    st.table(result["items"])


if __name__ == "__main__":
    render()
