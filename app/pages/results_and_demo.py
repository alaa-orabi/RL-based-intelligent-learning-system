"""Person 6: Final comparison results and the two-student demo."""

from __future__ import annotations

import json
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.student_flow import POLICY_OPTIONS, SKILL_LABELS, load_policy  # noqa: E402
from app.ui.state_manager import render_shared_sidebar, set_selected_learner_id  # noqa: E402
from app.ui.theme import inject_global_styles, render_page_header, render_section_header  # noqa: E402
from src.final_eval.results_table import (  # noqa: E402
    POLICY_LABELS,
    build_results_table,
    check_same_cases,
    load_episodes,
)
from src.final_eval.two_student_demo import run_two_student_demo  # noqa: E402

EPISODES_CSV = _ROOT / "outputs" / "evaluation" / "episodes.csv"


@st.cache_data(show_spinner=False)
def _load_table(path: str, mtime: float) -> tuple[list[dict], dict]:
    rows = load_episodes(path)
    return build_results_table(rows), check_same_cases(rows)


def _pct(value) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _num(value) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def _render_results() -> None:
    render_section_header(
        "Final comparison: RL policies vs baselines",
        "Same held-out simulated learners, same 60-attempt limit, success = official final passed (>= 70%).",
    )
    if not EPISODES_CSV.exists():
        st.error(
            "outputs/evaluation/episodes.csv is missing. Run `python scripts/final_results_table.py --rerun 300`."
        )
        return
    table, meta = _load_table(str(EPISODES_CSV), EPISODES_CSV.stat().st_mtime)
    st.caption(
        f"{meta['learners_per_profile']} learners per profile × {len(meta['profiles'])} profiles "
        f"(seeds {meta['seed_min']:,}–{meta['seed_max']:,}, never used in training)."
    )
    frame = pd.DataFrame(
        [
            {
                "Policy": POLICY_LABELS.get(r["policy"], r["policy"]),
                "Profile": r["profile"],
                "Goal completion": _pct(r["goal_completion_rate"]),
                "95% CI": f"[{_pct(r['ci_low'])}, {_pct(r['ci_high'])}]",
                "Mean final score": _pct(r["mean_final_score"]),
                "Activities to goal": _num(r["mean_activities_to_goal"]),
                "Attempts to goal (/60)": _num(r["mean_attempts_to_goal"]),
                "Exit evaluations": r["exit_evaluations"],
            }
            for r in table
        ]
    )
    overall = frame[frame["Profile"] == "all"].drop(columns=["Profile"])
    st.markdown("**Overall (all profiles)**")
    st.dataframe(overall, hide_index=True, width="stretch")

    chart_data = pd.DataFrame(
        [
            {
                "Policy": POLICY_LABELS.get(r["policy"], r["policy"]),
                "Profile": r["profile"],
                "Goal completion (%)": round(r["goal_completion_rate"] * 100, 1),
            }
            for r in table
            if r["profile"] != "all"
        ]
    )
    chart = (
        alt.Chart(chart_data)
        .mark_bar()
        .encode(
            x=alt.X(
                "Profile:N", sort=["beginner", "intermediate", "advanced"], title=None
            ),
            xOffset=alt.XOffset("Policy:N"),
            y=alt.Y("Goal completion (%):Q", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color(
                "Policy:N",
                legend=alt.Legend(
                    orient="bottom", title=None, columns=2, labelLimit=260
                ),
            ),
            tooltip=["Policy", "Profile", "Goal completion (%)"],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, width="stretch")
    with st.expander("By learner profile"):
        st.dataframe(frame[frame["Profile"] != "all"], hide_index=True, width="stretch")
    st.caption(
        "Activities to goal = learning activities before the final; attempts = budget units (each lesson and "
        "each practice question or extension form counts 1). Both are averaged over learners who reached the goal only."
    )


def _render_demo() -> None:
    render_section_header(
        "Two-student demo",
        "Same diagnostic score, different knowledge gaps. Both go through this app's flow "
        "(diagnostic → recommendations → lessons/exercises → final); answers come from the simulated student.",
    )
    policy_label = st.selectbox(
        "Recommender", list(POLICY_OPTIONS), key="p6_demo_policy"
    )
    if st.button("Run two-student demo", type="primary", key="p6_run_demo"):
        policy, error = load_policy(policy_label)
        if policy is None:
            st.error(f"The recommender could not be loaded: {error}")
            return
        with st.spinner("Running both students..."):
            st.session_state["p6_demo_result"] = {
                "policy": policy_label,
                **run_two_student_demo(policy),
            }
    result = st.session_state.get("p6_demo_result")
    if result is None:
        saved = _ROOT / "outputs" / "demo" / "two_student_demo.json"
        if saved.exists():
            result = json.loads(saved.read_text(encoding="utf-8"))
            st.caption(
                "Showing the last saved run (outputs/demo). Press the button to run again."
            )
        else:
            st.info("Press the button to run the demo.")
            return

    a, b = result["students"]
    checks = st.columns(3)
    same = "=" if result["same_diagnostic_score"] else "≠"
    checks[0].metric(
        "Same diagnostic score",
        f"{a['diagnostic']['score'] * 100:.1f}% {same} {b['diagnostic']['score'] * 100:.1f}%",
    )
    checks[1].metric(
        "Different gaps",
        "Yes"
        if result.get("different_mastery_gaps", result["different_skill_profiles"])
        else "No",
    )
    checks[2].metric(
        "Paths diverge at step", str(result["first_divergence_step"] or "never")
    )

    cols = st.columns(2)
    for col, student in zip(cols, (a, b)):
        with col:
            st.markdown(f"#### {student['learner_id']}")
            st.dataframe(
                [
                    {"Skill": SKILL_LABELS[s], "Diagnostic": f"{v * 100:.0f}%"}
                    for s, v in student["diagnostic"]["skill_scores"].items()
                ],
                hide_index=True,
                width="stretch",
            )
            gaps = (
                ", ".join(SKILL_LABELS[g] for g in student["gaps_after_diagnostic"])
                or "none"
            )
            st.markdown(f"**Starting gaps:** {gaps}")
            final = student["final"] or {}
            st.markdown(
                f"**Outcome:** {student['activities']} activities · {student['attempts_used']}/60 attempts · "
                f"final {_pct(final.get('score'))} · course completed: **{student['course_completed']}**"
            )
            if st.button(
                f"Open {student['learner_id']} in Progress Dashboard",
                key=f"p6_open_{student['learner_id']}",
            ):
                set_selected_learner_id(student["learner_id"])
                st.switch_page("pages/progress_dashboard.py")

    divergence = result["first_divergence_step"]
    steps = max(len(a["path"]), len(b["path"]))
    rows = []
    for i in range(steps):
        row = {"Step": i + 1}
        for student in (a, b):
            if i < len(student["path"]):
                p = student["path"][i]
                row[f"{student['learner_id']} activity"] = (
                    f"{p['action_id']} ({SKILL_LABELS.get(p['skill_id'], 'all')})"
                )
                row[f"{student['learner_id']} score"] = (
                    "-" if p["score"] is None else f"{p['score'] * 100:.0f}%"
                )
            else:
                row[f"{student['learner_id']} activity"] = ""
                row[f"{student['learner_id']} score"] = ""
        row["Differs"] = (
            "◀"
            if divergence
            and i + 1 >= divergence
            and row[f"{a['learner_id']} activity"] != row[f"{b['learner_id']} activity"]
            else ""
        )
        rows.append(row)
    st.markdown("**Recommended path, side by side**")
    st.dataframe(rows, hide_index=True, width="stretch", height=420)


def render_results_page() -> None:
    st.set_page_config(page_title="Results & Demo", page_icon="📊", layout="wide")
    inject_global_styles()
    render_shared_sidebar("results")
    render_page_header(
        "Results & Two-Student Demo",
        "Final held-out comparison of both RL policies and both baselines, plus the end-to-end demo.",
        eyebrow="Task 19 · Person 6",
    )
    _render_results()
    st.divider()
    _render_demo()


render_results_page()
