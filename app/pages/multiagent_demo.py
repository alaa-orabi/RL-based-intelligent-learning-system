"""Person 6 (Phase 2): two-agent demo with both XAI methods on every decision.

The page tells one simulated learner's story in four numbered parts:
1. choose the agent pair and the learner,
2. what happened (one sentence, four numbers, what each agent did, the mastery curve),
3. why the agents decided each step (both explanations side by side, step by step),
4. the same learner played by the three techniques.
"""

from __future__ import annotations

from collections import Counter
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

BUDGET = 60
ACTION_LABELS = {"CONTINUE": "Continue learning", "TAKE_FINAL": "Take the final"}
ASSESSOR_STATUS = {
    "forced": "Forced by the rules",
    "flipped": "Explained: what would change it",
    "no_witness": "Explained: nothing small would change it",
    "exploration": "Exploration move",
    "finished": "Episode finished",
}
TIE_TOLERANCE = 1e-9


@st.cache_data(show_spinner=False, max_entries=24)
def _episode(algorithm: str, training_seed: int, profile: str, learner_seed: int) -> dict:
    return run_explained_episode(algorithm, training_seed, profile, learner_seed)


@st.cache_data(show_spinner=False, max_entries=24)
def _comparison(profile: str, learner_seed: int, training_seed: int) -> list[dict]:
    return compare_techniques(profile, learner_seed, training_seed)


def _skill(sid: str | None) -> str:
    return SKILL_LABELS.get(sid, (sid or "all skills").replace("_", " "))


def _a_status(step: dict) -> str | None:
    return (step["assessor"]["explanation"] or {}).get("status")


def _t_explained(step: dict) -> bool:
    return bool(((step["tutor"] or {}).get("explanation") or {}).get("applicable"))


def _both_explained(step: dict) -> bool:
    return _a_status(step) == "flipped" and _t_explained(step)


# ---------------------------------------------------------------- 1. choose

def _controls() -> dict:
    case = st.session_state.setdefault("p6_ma_case", dict(DEFAULT_CASE))
    render_section_header(
        "1. Choose the agents and the learner",
        "Pick a technique and a simulated test learner, then press Run. The defaults show a good example.",
    )
    with st.form("p6_ma_form"):
        c1, c2, c3, c4 = st.columns([1.2, 0.9, 1.1, 1.4])
        algorithm = c1.selectbox(
            "RL technique", list(ALGORITHMS), format_func=ALGORITHMS.get,
            index=list(ALGORITHMS).index(case["algorithm"]),
            help="How both agents were trained (Person 4). Q-learning and SARSA are the two required techniques.")
        training_seed = c2.selectbox(
            "Training seed", TRAINING_SEEDS, index=TRAINING_SEEDS.index(case["training_seed"]),
            help="Each technique was trained three times with different random seeds.")
        profile = c3.selectbox(
            "Learner profile", PROFILES, index=PROFILES.index(case["profile"]),
            help="The starting level of the simulated learner.")
        learner_seed = c4.number_input(
            "Test learner (seed)", min_value=TEST_SEEDS.start, max_value=TEST_SEEDS.stop - 1,
            value=int(case["learner_seed"]), step=1,
            help=f"One of the 300 held-out test learners ({TEST_SEEDS.start:,} to {TEST_SEEDS.stop - 1:,}). "
                 "The agents never saw them in training.")
        submitted = st.form_submit_button("Run", type="primary")
    if submitted:
        case = {"algorithm": algorithm, "training_seed": int(training_seed), "profile": profile,
                "learner_seed": int(learner_seed)}
        st.session_state["p6_ma_case"] = case
    return case


# ---------------------------------------------------------------- 2. what happened

def _story_sentence(episode: dict) -> str:
    case, out = episode["case"], episode["outcome"]
    exam = "the official final" if out["official_final"] else "the exit evaluation (the final was never unlocked)"
    verdict = "passed" if out["passed"] else "did not pass"
    return (f"The {case['algorithm_label']} agents guided this {case['profile']} learner for {out['steps']} steps. "
            f"The learner {verdict} {exam}, using {out['attempts_used']} of {BUDGET} learning attempts.")


def _what_happened(episode: dict) -> None:
    out, steps = episode["outcome"], episode["steps"]
    render_section_header("2. What happened", "The whole episode in one sentence, four numbers and one chart.")
    (st.success if out["passed"] else st.warning)(_story_sentence(episode))
    render_kpi_grid([
        {"label": "Result", "value": "Passed" if out["passed"] else "Not passed",
         "sub": "official final" if out["official_final"] else "exit evaluation"},
        {"label": "Steps", "value": out["steps"], "sub": "one decision per agent each"},
        {"label": "Learning attempts", "value": f"{out['attempts_used']} / {BUDGET}", "sub": "budget used"},
        {"label": "Mastery gain", "value": f"+{out['mastery_gain']:.1f}", "sub": "points"},
    ], columns_per_row=4)

    tutor_steps = [s["tutor"] for s in steps if s["tutor"]]
    kinds = Counter(t["action_type"] for t in tutor_steps)
    kinds_text = ", ".join(f"{n} {k}{'s' if n != 1 else ''}" for k, n in kinds.most_common())
    final_step = next((s for s in reversed(steps) if s["assessor"]["action"] == "TAKE_FINAL"), None)
    keep = sum(1 for s in steps if s["assessor"]["action"] == "CONTINUE")
    if final_step is None:
        final_text = "It never sent the learner to the final."
    elif final_step["assessor"]["forced"]:
        final_text = f"At step {final_step['step']} the rules forced the final (budget finished)."
    else:
        final_text = (f"At step {final_step['step']} it decided the learner was ready and sent them to the final, "
                      f"with {final_step['attempts_remaining']} attempts left.")
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("**Assessor** · decides *when* to take the final")
        st.write(f"It said **continue learning** {keep} times. {final_text}")
    with right, st.container(border=True):
        st.markdown("**Tutor** · chooses *what* to study next")
        st.write(f"It chose {len(tutor_steps)} activities: {kinds_text}. "
                 f"{out['repeats']} of them repeated content the learner had already seen.")
    _mastery_chart(episode)


def _mastery_chart(episode: dict) -> None:
    rows = [{"Step": s["step"], "Skill": _skill(sid), "Mastery": round(v, 3)}
            for s in episode["steps"] for sid, v in s["mastery"].items()]
    finals = [s["step"] for s in episode["steps"] if s["assessor"]["action"] == "TAKE_FINAL"]
    lines = alt.Chart(pd.DataFrame(rows)).mark_line(strokeWidth=2).encode(
        x=alt.X("Step:Q", title="Step"),
        y=alt.Y("Mastery:Q", scale=alt.Scale(domain=[0, 1]), title="Mastery (0 to 1)"),
        color=alt.Color("Skill:N", legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Step", "Skill", "Mastery"],
    )
    layers = [lines]
    if finals:
        layers.append(alt.Chart(pd.DataFrame({"Step": finals})).mark_rule(strokeDash=[4, 4], color="#6b7280")
                      .encode(x="Step:Q", tooltip=[alt.Tooltip("Step:Q", title="Final taken at step")]))
    st.markdown("**How the learner's mastery grew**")
    st.altair_chart(alt.layer(*layers).properties(height=240), width="stretch")
    st.caption("Mastery as the agents see it (estimated from answers). Dashed line: the step of the final.")


# ---------------------------------------------------------------- 3. why

def _move(key: str, options: list[int], delta: int) -> None:
    current = st.session_state.get(key, options[0])
    index = options.index(current) if current in options else 0
    st.session_state[key] = options[max(0, min(len(options) - 1, index + delta))]


def _jump(key: str, options: list[int], targets: list[int]) -> None:
    current = st.session_state.get(key, options[0])
    later = [t for t in targets if t > current]
    if later or targets:
        st.session_state[key] = (later or targets)[0]


def _step_label(step: dict) -> str:
    text = f"Step {step['step']} · {ACTION_LABELS.get(step['assessor']['action'], step['assessor']['action'])}"
    if step["tutor"]:
        text += f" · {step['tutor']['title']}"
    return text + ("  ★" if _both_explained(step) else "")


def _step_picker(episode: dict, case: dict) -> dict:
    steps = episode["steps"]
    options = [s["step"] for s in steps]
    both = [s["step"] for s in steps if _both_explained(s)]
    default = both[0] if both else next((s["step"] for s in steps if _a_status(s) == "flipped"), options[0])
    key = "p6_ma_step_{algorithm}_{training_seed}_{profile}_{learner_seed}".format(**case)
    st.session_state.setdefault(key, default)
    labels = {s["step"]: _step_label(s) for s in steps}
    c1, c2, c3, c4 = st.columns([4, 1, 1, 2])
    c1.selectbox("Decision to explain", options, format_func=labels.get, key=key,
                 help="★ marks steps where both agents' decisions are explained by what they learned.")
    c2.button("◀ Previous", on_click=_move, args=(key, options, -1), width="stretch")
    c3.button("Next ▶", on_click=_move, args=(key, options, 1), width="stretch")
    c4.button(f"Next ★ step ({len(both)})", on_click=_jump, args=(key, options, both), width="stretch",
              disabled=not both)
    return next(s for s in steps if s["step"] == st.session_state[key])


def _what_they_saw(step: dict) -> None:
    with st.container(border=True):
        st.markdown(f"**What the agents saw at step {step['step']}**: "
                    f"{step['attempts_remaining']} of {BUDGET} attempts left, and this mastery per skill:")
        cols = st.columns(len(step["mastery"]))
        for col, (sid, value) in zip(cols, step["mastery"].items()):
            col.progress(min(max(float(value), 0.0), 1.0), text=f"{_skill(sid)}: {value:.2f}")


def _assessor_card(step: dict) -> None:
    a = step["assessor"]
    ex = a["explanation"] or {}
    with st.container(border=True):
        st.markdown("**Assessor** · counterfactual explanation")
        st.markdown(f"#### {ACTION_LABELS.get(a['action'], a['action'])}")
        st.caption(ASSESSOR_STATUS.get(ex.get("status"), ex.get("status") or ""))
        if not ex:
            st.write("No Assessor explanation for this step.")
            return
        (st.info if ex.get("status") == "flipped" else st.write)(ex["sentence"])
        top = ex.get("top_counterfactual")
        if top:
            st.markdown("**What would change its mind**")
            st.dataframe(pd.DataFrame([
                {"If the learner did": p.get("title", p["activity"]), "Skill": _skill(p["skill"]),
                 "And answered": ", ".join("correct" if v else "wrong" for v in p["scores"])}
                for p in top["steps"]]), hide_index=True, width="stretch")
            st.caption(f"Smallest of {ex['counterfactuals_found']} changes found among "
                       f"{ex['outcomes_examined']} imagined practice outcomes. The answers are hypothetical.")
        if ex.get("boundary_warning"):
            st.warning(ex["boundary_warning"])
        with st.expander("Learned values behind this decision"):
            st.write(ex["why_not"])


def _tie_note(attributions: dict) -> str | None:
    positive = [v for v in attributions.values() if v > TIE_TOLERANCE]
    if len(positive) >= 2 and max(positive) - min(positive) <= TIE_TOLERANCE:
        return (f"{len(positive)} signals share the margin equally (+{positive[0]:.3f} each). "
                "That even split comes from a sparse learned table; it does not mean the signals matter equally.")
    return None


def _tutor_card(step: dict) -> None:
    t = step["tutor"]
    with st.container(border=True):
        st.markdown("**Tutor** · feature importance")
        if t is None:
            st.markdown("#### No activity")
            st.write("The learner took the final on this step, so the Tutor had nothing to choose.")
            return
        ex = t["explanation"]
        st.markdown(f"#### {t['title']}")
        st.caption(f"{t['action_type'].capitalize()} · {_skill(t['skill_id'])}"
                   + (f" · difficulty {t['difficulty']}" if t.get("difficulty") else "")
                   + (" · repeated content" if t.get("repeat") else ""))
        if not ex.get("available") or not ex.get("applicable"):
            source = ex.get("source_label", "no Q-table (DQN)")
            st.write(f"**Decided by: {source}.** {ex['summary']}")
            return
        st.info(f"Chosen because the learned values rank it first, {ex['margin']:+.3f} above the next of "
                f"{ex['eligible_activities']} eligible activities.")
        st.markdown("**What pushed the Tutor toward this activity**")
        frame = pd.DataFrame([{"Signal": GROUP_LABELS[g], "Contribution": round(v, 4),
                               "Direction": "toward" if v >= 0 else "against"}
                              for g, v in ex["attributions"].items()])
        chart = alt.Chart(frame).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Contribution:Q", title="Contribution to the margin"),
            y=alt.Y("Signal:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
            color=alt.Color("Direction:N", scale=alt.Scale(domain=["toward", "against"],
                                                           range=["#2563eb", "#d97706"]), legend=None),
            tooltip=["Signal", "Contribution", "Direction"],
        ).properties(height=alt.Step(28))
        st.altair_chart(chart, width="stretch")
        note = _tie_note(ex["attributions"])
        st.caption(note or "Blue bars push toward this activity, orange bars against it. "
                           "The bars add up to the margin.")
        if ex.get("sparsity_sentence"):
            st.warning(ex["sparsity_sentence"])


def _all_decisions(episode: dict) -> None:
    with st.expander(f"All {len(episode['steps'])} decisions in one table"):
        view = st.radio("Show", ["All steps", "Assessor counterfactual found", "Tutor explained by learned values"],
                        horizontal=True, key="p6_ma_filter")
        rows = []
        for s in episode["steps"]:
            if view.startswith("Assessor") and _a_status(s) != "flipped":
                continue
            if view.startswith("Tutor") and not _t_explained(s):
                continue
            t = s["tutor"]
            rows.append({
                "Step": s["step"],
                "Assessor": ACTION_LABELS.get(s["assessor"]["action"], s["assessor"]["action"]),
                "Tutor activity": f"{t['title']} ({t['action_type']})" if t else "-",
                "Explained": ("both ★" if _both_explained(s) else "Assessor" if _a_status(s) == "flipped"
                              else "Tutor" if _t_explained(s) else "rules decided"),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=300)
        counts = episode["xai_counts"]
        st.caption(f"Assessor: {counts['assessor_flipped']} decisions with a counterfactual, "
                   f"{counts['assessor_no_witness']} where no small change flips it, {counts['assessor_forced']} "
                   f"forced by the rules. Tutor: {counts['tutor_with_attribution']} explained by learned values, "
                   f"{counts['tutor_without_attribution']} decided by the rules or a tie.")


def _why(episode: dict, case: dict) -> None:
    render_section_header(
        "3. Why did the agents decide this?",
        "Go through the episode one step at a time. Each step shows what both agents saw, what they did and why.",
    )
    step = _step_picker(episode, case)
    _what_they_saw(step)
    left, right = st.columns(2)
    with left:
        _assessor_card(step)
    with right:
        _tutor_card(step)
    st.caption("These are explanations of the trained model's decisions, not causal claims about real learning.")
    _all_decisions(episode)


# ---------------------------------------------------------------- 4. compare

def _technique_comparison(case: dict) -> None:
    render_section_header(
        "4. Same learner, three techniques",
        "The same test learner, played by the Q-learning, SARSA and DQN agent pairs of the same training seed.",
    )
    rows = _comparison(case["profile"], case["learner_seed"], case["training_seed"])
    passed = [r["technique"] for r in rows if r["passed"]]
    st.write(f"{len(passed)} of {len(rows)} techniques got this learner to pass"
             + (f": {', '.join(passed)}." if passed else "."))
    st.dataframe(pd.DataFrame([{
        "Technique": r["technique"], "Result": "Passed" if r["passed"] else "Not passed",
        "Steps": r["steps"], "Attempts used": r["attempts_used"],
        "Mastery gain": round(r["mastery_gain"], 1), "Repeated content": r["repeats"],
        "Assessor reward": round(r["assessor_return"], 2), "Tutor reward": round(r["tutor_return"], 2),
    } for r in rows]), hide_index=True, width="stretch")
    st.caption("One learner is only an example. The comparison over 900 test learners, with confidence intervals, "
               "is on the Phase 2 Results page.")


def _glossary() -> None:
    with st.expander("Glossary"):
        st.markdown(
            "- **Step**: one turn. The Assessor decides first (continue or take the final); if it continues, "
            "the Tutor picks one activity.\n"
            "- **Counterfactual explanation** (Assessor): the smallest imagined change in the learner's practice "
            "answers that would make the Assessor decide the other way.\n"
            "- **Feature importance** (Tutor): how much each group of signals the Tutor sees (mastery, evidence, "
            "budget, repetition and others) pushed it toward the chosen activity, measured with Shapley values.\n"
            "- **Forced / decided by the rules**: the environment allowed only one choice (for example, the final "
            "was locked), so the learned model was not used and no model explanation applies.\n"
            "- **Training seed**: the random seed of one training run. **Test learner**: a simulated learner the "
            "agents never saw while training."
        )


def render_page() -> None:
    st.set_page_config(page_title="Two-Agent Demo", page_icon="🤝", layout="wide")
    inject_global_styles()
    render_shared_sidebar("multiagent")
    render_page_header(
        "Two-Agent Demo with Explanations",
        "Two agents teach one simulated learner together. The Assessor decides when the learner is ready for "
        "the final; the Tutor chooses the next lesson or exercise. Every decision comes with an explanation.",
        eyebrow="Task 19 · Phase 2 · Person 6",
    )
    case = _controls()
    with st.spinner("Playing the episode and explaining each decision..."):
        try:
            episode = _episode(case["algorithm"], case["training_seed"], case["profile"], case["learner_seed"])
        except FileNotFoundError as error:
            st.error(f"{error}. Run `python scripts/train_multiagent.py` (Person 4) first.")
            return
    _what_happened(episode)
    st.divider()
    _why(episode, case)
    st.divider()
    _technique_comparison(case)
    _glossary()
    st.caption("All results come from the learner simulator, not real students.")


render_page()
