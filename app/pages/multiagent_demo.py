"""Person 6 (Phase 2): two-agent demo with both XAI methods on every decision."""

from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.student_flow import SKILL_LABELS  # noqa: E402
from app.ui.state_manager import render_shared_sidebar  # noqa: E402
from app.ui.theme import (  # noqa: E402
    inject_global_styles,
    render_kpi_grid,
    render_page_header,
    render_section_header,
)
from src.final_eval.joint_demo import (  # noqa: E402
    ALGORITHMS,
    DEFAULT_CASE,
    GROUP_LABELS,
    PROFILES,
    TEST_SEEDS,
    TRAINING_SEEDS,
    compare_techniques,
    run_explained_episode,
)

ACTION_LABELS = {"CONTINUE": "Continue learning", "TAKE_FINAL": "Take the final"}
STATUS_LABELS = {
    "forced": "forced by the rules",
    "flipped": "counterfactual found",
    "no_witness": "no flip within 3 attempts",
    "exploration": "exploration",
    "finished": "episode finished",
}


@st.cache_data(show_spinner=False, max_entries=24)
def _episode(algorithm: str, training_seed: int, profile: str, learner_seed: int) -> dict:
    return run_explained_episode(algorithm, training_seed, profile, learner_seed)


@st.cache_data(show_spinner=False, max_entries=24)
def _comparison(profile: str, learner_seed: int, training_seed: int) -> list[dict]:
    return compare_techniques(profile, learner_seed, training_seed)


def _skill(sid: str | None) -> str:
    return SKILL_LABELS.get(sid, (sid or "all skills").replace("_", " "))


def _controls() -> dict:
    case = st.session_state.setdefault("p6_ma_case", dict(DEFAULT_CASE))
    with st.form("p6_ma_form"):
        c1, c2, c3, c4 = st.columns([1.2, 0.9, 1.1, 1.4])
        algorithm = c1.selectbox("RL technique", list(ALGORITHMS), format_func=ALGORITHMS.get,
                                 index=list(ALGORITHMS).index(case["algorithm"]))
        training_seed = c2.selectbox("Training seed", TRAINING_SEEDS,
                                     index=TRAINING_SEEDS.index(case["training_seed"]))
        profile = c3.selectbox("Learner profile", PROFILES, index=PROFILES.index(case["profile"]))
        learner_seed = c4.number_input("Test learner (seed)", min_value=TEST_SEEDS.start,
                                       max_value=TEST_SEEDS.stop - 1, value=int(case["learner_seed"]), step=1)
        submitted = st.form_submit_button("Run episode", type="primary")
    if submitted:
        case = {"algorithm": algorithm, "training_seed": int(training_seed), "profile": profile,
                "learner_seed": int(learner_seed)}
        st.session_state["p6_ma_case"] = case
    return case


def _outcome(episode: dict) -> None:
    out, counts = episode["outcome"], episode["xai_counts"]
    render_kpi_grid([
        {"label": "Result", "value": "Passed" if out["passed"] else "Not passed",
         "sub": "official final" if out["official_final"] else "exit evaluation"},
        {"label": "Joint steps", "value": out["steps"], "sub": "one Assessor decision each"},
        {"label": "Learning attempts", "value": f"{out['attempts_used']} / 60", "sub": "budget used"},
        {"label": "Mastery gain", "value": f"{out['mastery_gain']:.1f}", "sub": "points, public estimate"},
        {"label": "Assessor reward", "value": f"{out['assessor_return']:.2f}", "sub": "cumulative"},
        {"label": "Tutor reward", "value": f"{out['tutor_return']:.2f}", "sub": "cumulative"},
    ], columns_per_row=3)
    st.caption(
        f"Assessor decisions: {counts['assessor_flipped']} with a counterfactual, "
        f"{counts['assessor_no_witness']} with no flip within 3 attempts, {counts['assessor_forced']} forced by "
        f"the rules. Tutor decisions: {counts['tutor_with_attribution']} explained by learned values, "
        f"{counts['tutor_without_attribution']} decided by the rules or a tie."
    )


def _mastery_chart(episode: dict) -> None:
    rows = [{"Step": s["step"], "Skill": _skill(sid), "Mastery estimate": round(v, 3)}
            for s in episode["steps"] for sid, v in s["mastery"].items()]
    finals = [s["step"] for s in episode["steps"] if s["assessor"]["action"] == "TAKE_FINAL"]
    lines = alt.Chart(pd.DataFrame(rows)).mark_line(strokeWidth=2).encode(
        x=alt.X("Step:Q", title="Joint step"),
        y=alt.Y("Mastery estimate:Q", scale=alt.Scale(domain=[0, 1]), title="Public mastery estimate"),
        color=alt.Color("Skill:N", legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Step", "Skill", "Mastery estimate"],
    )
    layers = [lines]
    if finals:
        layers.append(alt.Chart(pd.DataFrame({"Step": finals})).mark_rule(strokeDash=[4, 4], color="#6b7280")
                      .encode(x="Step:Q", tooltip=[alt.Tooltip("Step:Q", title="Final taken at step")]))
    st.altair_chart(alt.layer(*layers).properties(height=260), width="stretch")
    st.caption("Dashed line: the step where the Assessor sent the learner to the final.")


def _step_table(episode: dict) -> list[dict]:
    view = st.radio("Show", ["All steps", "Assessor counterfactual found", "Tutor explained by learned values"],
                    horizontal=True, key="p6_ma_filter")
    rows = []
    for s in episode["steps"]:
        a, t = s["assessor"], s["tutor"]
        a_status = (a["explanation"] or {}).get("status")
        t_ex = (t or {}).get("explanation") or {}
        if view.startswith("Assessor") and a_status != "flipped":
            continue
        if view.startswith("Tutor") and not t_ex.get("applicable"):
            continue
        rows.append({
            "Step": s["step"],
            "Attempts left": s["attempts_remaining"],
            "Assessor": ACTION_LABELS.get(a["action"], a["action"]),
            "Assessor explanation": STATUS_LABELS.get(a_status, a_status or "-"),
            "Tutor activity": t["title"] if t else "-",
            "Type": t["action_type"] if t else "-",
            "Skill": _skill(t["skill_id"]) if t else "-",
            "Tutor decided by": t_ex.get("source_label", "no attribution (DQN)" if t else "-"),
            "Tutor reward": round(t["reward"], 2) if t else None,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=320)
    return rows


def _assessor_panel(step: dict) -> None:
    a = step["assessor"]
    ex = a["explanation"]
    st.markdown(f"**Assessor: {ACTION_LABELS.get(a['action'], a['action'])}** · counterfactual explanation")
    if ex["status"] == "flipped":
        st.info(ex["sentence"])
    else:
        st.write(ex["sentence"])
    st.caption(ex["why_not"])
    top = ex.get("top_counterfactual")
    if top:
        st.markdown(f"Smallest change found ({ex['counterfactuals_found']} counterfactual(s) among "
                    f"{ex['outcomes_examined']} hypothetical outcomes tested):")
        st.dataframe(pd.DataFrame([
            {"Practice activity": p.get("title", p["activity"]), "Skill": _skill(p["skill"]),
             "Hypothetical scores": " ".join("correct" if v else "wrong" for v in p["scores"])}
            for p in top["steps"]]), hide_index=True, width="stretch")
    if ex.get("boundary_warning"):
        st.warning(ex["boundary_warning"])


def _tutor_panel(step: dict) -> None:
    t = step["tutor"]
    if t is None:
        st.markdown("**Tutor:** no decision on this step (the learner took the final).")
        return
    ex = t["explanation"]
    st.markdown(f"**Tutor: {t['title']}** ({t['action_type']}, {_skill(t['skill_id'])}) · feature importance")
    if not ex.get("available"):
        st.write(ex["summary"])
        return
    st.write(ex["summary"])
    if ex["applicable"]:
        frame = pd.DataFrame([{"Feature group": GROUP_LABELS[g], "Contribution": round(v, 4),
                               "Direction": "toward this activity" if v >= 0 else "against this activity"}
                              for g, v in ex["attributions"].items()])
        chart = alt.Chart(frame).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Contribution:Q", title="Shapley contribution"),
            y=alt.Y("Feature group:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
            color=alt.Color("Direction:N", scale=alt.Scale(
                domain=["toward this activity", "against this activity"], range=["#2563eb", "#d97706"]),
                legend=None),
            tooltip=["Feature group", "Contribution", "Direction"],
        ).properties(height=alt.Step(30))
        st.altair_chart(chart, width="stretch")
        st.caption(f"Blue pushes toward this activity, orange against it. Contributions add up to the margin "
                   f"over the next eligible activity: {ex['margin']:+.3f}. "
                   f"{ex['eligible_activities']} activities were eligible.")
    else:
        st.caption(f"Decided by: {ex['source_label']}. No attribution applies to this decision.")
    if ex.get("sparsity_sentence"):
        st.warning(ex["sparsity_sentence"])
    st.caption(ex["claim"])


def _inspector(episode: dict, case: dict) -> None:
    steps = episode["steps"]
    labels = {s["step"]: (f"Step {s['step']} · {ACTION_LABELS.get(s['assessor']['action'])}"
                          + (f" · {s['tutor']['title']}" if s["tutor"] else "")) for s in steps}
    default = next((s["step"] for s in steps if (s["assessor"]["explanation"] or {}).get("status") == "flipped"
                    and (s["tutor"] or {}).get("explanation", {}).get("applicable")),
                   next((s["step"] for s in steps
                         if (s["assessor"]["explanation"] or {}).get("status") == "flipped"), steps[0]["step"]))
    chosen = st.selectbox("Decision to explain", list(labels), index=list(labels).index(default),
                          format_func=labels.get, key="p6_ma_step_{algorithm}_{training_seed}_{profile}_{learner_seed}".format(**case))
    step = next(s for s in steps if s["step"] == chosen)
    left, right = st.columns(2)
    with left:
        _assessor_panel(step)
    with right:
        _tutor_panel(step)


def _technique_comparison(case: dict) -> None:
    render_section_header(
        "Same learner, three techniques",
        "The selected test learner played by the Q-learning, SARSA and DQN agent pairs of the same training seed.",
    )
    rows = _comparison(case["profile"], case["learner_seed"], case["training_seed"])
    st.dataframe(pd.DataFrame([{
        "Technique": r["technique"], "Result": "Passed" if r["passed"] else "Not passed",
        "Joint steps": r["steps"], "Attempts used": r["attempts_used"],
        "Mastery gain": round(r["mastery_gain"], 1), "Repeated content": r["repeats"],
        "Assessor reward": round(r["assessor_return"], 2), "Tutor reward": round(r["tutor_return"], 2),
    } for r in rows]), hide_index=True, width="stretch")
    st.caption("One learner is an illustration. The comparison over 900 test learners, with confidence intervals, "
               "is on the Phase 2 Results page.")


def render_page() -> None:
    st.set_page_config(page_title="Two-Agent Demo", page_icon="🤝", layout="wide")
    inject_global_styles()
    render_shared_sidebar("multiagent")
    render_page_header(
        "Two-Agent Demo with Explanations",
        "The Assessor decides when the learner takes the final; the Tutor chooses the next learning activity. "
        "Every decision below is explained: counterfactuals for the Assessor, feature importance for the Tutor.",
        eyebrow="Task 19 · Phase 2 · Person 6",
    )
    case = _controls()
    with st.spinner("Playing the episode and explaining each decision..."):
        try:
            episode = _episode(case["algorithm"], case["training_seed"], case["profile"], case["learner_seed"])
        except FileNotFoundError as error:
            st.error(f"{error}. Run `python scripts/train_multiagent.py` (Person 4) first.")
            return
    render_section_header(
        f"{ALGORITHMS[case['algorithm']]} agents, training seed {case['training_seed']}, "
        f"{case['profile']} learner {case['learner_seed']:,}",
        "Simulated learner from the held-out test seeds; policies trained by Person 4 in the joint loop.",
    )
    _outcome(episode)
    _mastery_chart(episode)
    render_section_header("Every decision in the episode", "One row per joint step: Assessor first, then Tutor.")
    _step_table(episode)
    render_section_header("Why did the agents decide this?",
                          "Pick a step to see both explanations. Scores in counterfactuals are hypothetical.")
    _inspector(episode, case)
    st.divider()
    _technique_comparison(case)
    st.caption("All results come from the learner simulator, not real students.")


render_page()
