"""Person 6 (Phase 2): two-agent demo with both XAI methods on every decision.

One simulated learner's episode, drawn as a learner card, a strip of steps and two agent panels
(violet Assessor with a counterfactual explanation, teal Tutor with feature importance).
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
from app.ui.phase2_style import (  # noqa: E402
    ACTIVITY_COLORS,
    ASSESSOR,
    FINAL_COLOR,
    INK,
    TUTOR,
    agent_panel,
    agent_vars,
    bars,
    esc,
    inject_phase2_styles,
    page_head,
    section,
    show,
)
from app.ui.state_manager import render_shared_sidebar  # noqa: E402
from app.ui.theme import inject_global_styles  # noqa: E402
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
    "forced": "Forced by the rules: only one choice was allowed",
    "flipped": "Learned decision, with the smallest change that would flip it",
    "no_witness": "Learned decision; no small change in practice would flip it",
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


# ---------------------------------------------------------------- settings

def _controls() -> dict:
    case = st.session_state.setdefault("p6_ma_case", dict(DEFAULT_CASE))
    with st.form("p6_ma_form"):
        c1, c2, c3, c4, c5 = st.columns([1.2, 0.9, 1.1, 1.4, 0.7], vertical_alignment="bottom")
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
        submitted = c5.form_submit_button("Run", type="primary", width="stretch")
    if submitted:
        case = {"algorithm": algorithm, "training_seed": int(training_seed), "profile": profile,
                "learner_seed": int(learner_seed)}
        st.session_state["p6_ma_case"] = case
    return case


# ---------------------------------------------------------------- learner card

def _story_sentence(episode: dict) -> str:
    case, out = episode["case"], episode["outcome"]
    exam = "the official final" if out["official_final"] else "the exit evaluation (the final was never unlocked)"
    verdict = "passed" if out["passed"] else "did not pass"
    return (f"The {case['algorithm_label']} agents guided this {case['profile']} learner for {out['steps']} steps. "
            f"The learner {verdict} {exam}, using {out['attempts_used']} of {BUDGET} learning attempts.")


def _learner_card(episode: dict) -> None:
    case, out, steps = episode["case"], episode["outcome"], episode["steps"]
    exam = "official final" if out["official_final"] else "exit evaluation"
    verdict = (f'<span class="p2-verdict pass">Passed the {exam}</span>' if out["passed"]
               else f'<span class="p2-verdict fail">Did not pass the {exam}</span>')
    used = int(out["attempts_used"])
    budget = "".join('<i class="u"></i>' if i < used else "<i></i>" for i in range(BUDGET))

    start, end = steps[0]["mastery"], steps[-1]["mastery"]
    skills = []
    for sid, before in start.items():
        after = float(end.get(sid, before))
        skills.append(
            f'<div class="p2-skill"><span class="p2-skill-name">{esc(_skill(sid))}</span>'
            f'<div class="p2-track" title="start {before:.2f}, at the final {after:.2f}">'
            f'<span class="fill" style="width:{after * 100:.1f}%"></span>'
            f'<span class="start" style="left:{float(before) * 100:.1f}%"></span></div>'
            f'<span class="p2-skill-val">{float(before):.2f} → {after:.2f}</span></div>')

    tutor_steps = [s["tutor"] for s in steps if s["tutor"]]
    kinds = Counter(t["action_type"] for t in tutor_steps)
    kinds_text = ", ".join(f"{n} {k}{'s' if n != 1 else ''}" for k, n in kinds.most_common())
    final_step = next((s for s in reversed(steps) if s["assessor"]["action"] == "TAKE_FINAL"), None)
    keep = sum(1 for s in steps if s["assessor"]["action"] == "CONTINUE")
    if final_step is None:
        final_text = "It never sent the learner to the final."
    elif final_step["assessor"]["forced"]:
        final_text = f"At step {final_step['step']} the rules forced the final."
    else:
        final_text = (f"At step {final_step['step']} it judged the learner ready and sent them to the final, "
                      f"with {final_step['attempts_remaining']} attempts left.")

    show(f"""
    <div class="p2-card">
      <div class="p2-learner">
        <div>
          <div class="p2-kicker">{esc(case['profile'].capitalize())} learner, guided by {esc(case['algorithm_label'])}
          agents trained with seed {case['training_seed']}</div>
          <div class="p2-name">Learner {case['learner_seed']:,}</div>
          {verdict}
          <div class="p2-label">Learning attempts: {used} of {BUDGET} used</div>
          <div class="p2-budget" title="{used} of {BUDGET} attempts used">{budget}</div>
          <div class="p2-small">{esc(_story_sentence(episode))}</div>
        </div>
        <div>
          <div class="p2-label">Mastery per skill, from the start (black mark) to the final (blue bar)</div>
          {''.join(skills)}
          <div class="p2-small">Mastery gain over the episode: <span class="p2-num">+{out['mastery_gain']:.1f}</span>
          points. Values are the agents' own estimates from the learner's answers.</div>
        </div>
      </div>
      <div class="p2-who-row">
        <div class="p2-who" style="{agent_vars(ASSESSOR)}"><strong>Assessor: when to take the final</strong>
        It chose continue learning {keep} times. {esc(final_text)}</div>
        <div class="p2-who" style="{agent_vars(TUTOR)}"><strong>Tutor: what to study next</strong>
        It chose {len(tutor_steps)} activities: {esc(kinds_text)}. {out['repeats']} of them repeated content
        the learner had already seen.</div>
      </div>
    </div>
    """)


# ---------------------------------------------------------------- the episode, step by step

def _move(key: str, options: list[int], delta: int) -> None:
    current = st.session_state.get(key, options[0])
    index = options.index(current) if current in options else 0
    st.session_state[key] = options[max(0, min(len(options) - 1, index + delta))]


def _jump(key: str, options: list[int], targets: list[int]) -> None:
    current = st.session_state.get(key, options[0])
    later = [t for t in targets if t > current]
    if targets:
        st.session_state[key] = (later or targets)[0]


def _step_label(step: dict) -> str:
    text = f"Step {step['step']}: {ACTION_LABELS.get(step['assessor']['action'], step['assessor']['action'])}"
    if step["tutor"]:
        text += f", then {step['tutor']['title']}"
    return text + ("  ★" if _both_explained(step) else "")


def _strip(steps: list[dict], selected: int) -> None:
    cells, axis = [], []
    for s in steps:
        t = s["tutor"]
        color = ACTIVITY_COLORS.get(t["action_type"], "#CBD5E1") if t else FINAL_COLOR
        title = f"Step {s['step']}: {ACTION_LABELS.get(s['assessor']['action'])}"
        title += f", {t['title']} ({t['action_type']})" if t else ""
        inner = ('<span class="star">★</span>' if _both_explained(s) else "") + \
                ("" if t else '<span class="flag">⚑</span>')
        sel = " sel" if s["step"] == selected else ""
        cells.append(f'<div class="p2-cell{sel}" style="--c:{color}" title="{esc(title)}">{inner}</div>')
        label = str(s["step"]) if (s["step"] % 5 == 0 or s["step"] == selected) else ""
        axis.append(f'<span class="{"sel" if s["step"] == selected else ""}">{label}</span>')
    legend = "".join(f'<span><i style="--c:{c}"></i>{name}</span>' for name, c in ACTIVITY_COLORS.items())
    legend += f'<span><i style="--c:{FINAL_COLOR}"></i>final</span><span>★ both decisions explained</span>'
    n = len(steps)
    show(f'<div class="p2-strip" style="--n:{n}">{"".join(cells)}</div>'
         f'<div class="p2-axis" style="--n:{n}">{"".join(axis)}</div><div class="p2-legend">{legend}</div>')


def _step_picker(episode: dict, case: dict) -> dict:
    steps = episode["steps"]
    options = [s["step"] for s in steps]
    both = [s["step"] for s in steps if _both_explained(s)]
    default = both[0] if both else next((s["step"] for s in steps if _a_status(s) == "flipped"), options[0])
    key = "p6_ma_step_{algorithm}_{training_seed}_{profile}_{learner_seed}".format(**case)
    st.session_state.setdefault(key, default)
    _strip(steps, st.session_state[key])
    labels = {s["step"]: _step_label(s) for s in steps}
    c1, c2, c3, c4 = st.columns([4, 1, 1, 1.6], vertical_alignment="bottom")
    c1.selectbox("Decision to explain", options, format_func=labels.get, key=key,
                 help="★ marks steps where both agents' decisions are explained by what they learned.")
    c2.button("◀ Previous", on_click=_move, args=(key, options, -1), width="stretch")
    c3.button("Next ▶", on_click=_move, args=(key, options, 1), width="stretch")
    c4.button(f"Next ★ step ({len(both)})", on_click=_jump, args=(key, options, both), width="stretch",
              disabled=not both)
    return next(s for s in steps if s["step"] == st.session_state[key])


def _state(step: dict, last_step: int) -> None:
    left = int(step["attempts_remaining"])
    meters = [(f"Attempts left", f"{left} / {BUDGET}", left / BUDGET, INK)]
    meters += [(_skill(sid), f"{float(v):.2f}", float(v), "#2563EB") for sid, v in step["mastery"].items()]
    cells = "".join(
        f'<div><div class="p2-meter-label"><span>{esc(name)}</span><span class="p2-num">{esc(value)}</span></div>'
        f'<div class="p2-meter"><i style="width:{max(0.0, min(frac, 1.0)) * 100:.1f}%;--c:{color}"></i></div></div>'
        for name, value, frac, color in meters)
    show(f'<div class="p2-state"><div class="p2-stepno">Step {step["step"]}<small>of {last_step}, what both '
         f'agents saw</small></div><div class="p2-state-grid">{cells}</div></div>')


def _assessor_body(step: dict) -> str:
    a = step["assessor"]
    ex = a["explanation"] or {}
    parts = [f'<div class="p2-decision">{esc(ACTION_LABELS.get(a["action"], a["action"]))}</div>',
             f'<div class="p2-meta">{esc(ASSESSOR_STATUS.get(ex.get("status"), ex.get("status") or ""))}</div>']
    if not ex:
        return "".join(parts) + '<div class="p2-why">No explanation for this step.</div>'
    parts.append(f'<div class="p2-why">{esc(ex["sentence"])}</div>')
    top = ex.get("top_counterfactual")
    if top:
        chain = []
        for p in top["steps"]:
            answers = "".join('<span class="p2-ans">✓</span>' if v else '<span class="p2-ans no">✗</span>'
                              for v in p["scores"])
            chain.append(f'<span class="p2-chip">{esc(p.get("title", p["activity"]))} '
                         f'<span class="p2-small">({esc(_skill(p["skill"]))})</span></span>{answers}')
        target = ACTION_LABELS.get(ex.get("alternative_action"), "the other decision")
        chain.append(f'<span class="p2-arrow">→</span><span class="p2-chip to">{esc(target)}</span>')
        parts.append('<div class="p2-sub">What would change its mind</div>'
                     f'<div class="p2-chain">{"".join(chain)}</div>'
                     f'<div class="p2-note">The smallest of {ex["counterfactuals_found"]} changes found among '
                     f'{ex["outcomes_examined"]} imagined practice outcomes. The answers are imagined, not real.</div>')
    if ex.get("boundary_warning"):
        parts.append(f'<div class="p2-warn">{esc(ex["boundary_warning"])}</div>')
    parts.append(f'<details class="p2-more"><summary>Learned values behind this decision</summary>'
                 f'<div class="d">{esc(ex["why_not"])}</div></details>')
    return "".join(parts)


def _tie_note(attributions: dict) -> str | None:
    positive = [v for v in attributions.values() if v > TIE_TOLERANCE]
    if len(positive) >= 2 and max(positive) - min(positive) <= TIE_TOLERANCE:
        return (f"{len(positive)} signals share the margin equally (+{positive[0]:.3f} each). "
                "That even split comes from a sparse learned table; it does not mean the signals matter equally.")
    return None


def _tutor_body(step: dict) -> str:
    t = step["tutor"]
    if t is None:
        return ('<div class="p2-decision">No activity</div><div class="p2-meta">The episode ended here</div>'
                '<div class="p2-why">The learner took the final on this step, so the Tutor had nothing to choose.</div>')
    ex = t["explanation"]
    meta = f"{t['action_type'].capitalize()} in {_skill(t['skill_id'])}"
    meta += f", difficulty {t['difficulty']}" if t.get("difficulty") else ""
    meta += ", repeated content" if t.get("repeat") else ""
    parts = [f'<div class="p2-decision">{esc(t["title"])}</div>', f'<div class="p2-meta">{esc(meta)}</div>']
    if not ex.get("available") or not ex.get("applicable"):
        source = ex.get("source_label", "no Q-table (DQN)")
        parts.append(f'<div class="p2-why"><b>Decided by {esc(source)}.</b> {esc(ex["summary"])}</div>')
        return "".join(parts)
    parts.append(f'<div class="p2-why">Ranked first by what the Tutor learned: {ex["margin"]:+.3f} above the next '
                 f'of {ex["eligible_activities"]} eligible activities.</div>')
    ranked = sorted(ex["attributions"].items(), key=lambda kv: -kv[1])
    parts.append('<div class="p2-sub">What pushed it toward this activity</div>'
                 + bars([(GROUP_LABELS[g], v) for g, v in ranked]))
    note = _tie_note(ex["attributions"])
    parts.append(f'<div class="p2-note">{esc(note or "Teal bars push toward this activity, orange bars against it. The bars add up to the margin.")}</div>')
    if ex.get("sparsity_sentence"):
        parts.append(f'<div class="p2-warn">{esc(ex["sparsity_sentence"])}</div>')
    return "".join(parts)


def _mastery_chart(episode: dict, selected: int) -> None:
    rows = [{"Step": s["step"], "Skill": _skill(sid), "Mastery": round(v, 3)}
            for s in episode["steps"] for sid, v in s["mastery"].items()]
    lines = alt.Chart(pd.DataFrame(rows)).mark_line(strokeWidth=2).encode(
        x=alt.X("Step:Q", title="Step"),
        y=alt.Y("Mastery:Q", scale=alt.Scale(domain=[0, 1]), title="Mastery"),
        color=alt.Color("Skill:N", legend=alt.Legend(orient="top", title=None)),
        tooltip=["Step", "Skill", "Mastery"],
    )
    rule = alt.Chart(pd.DataFrame({"Step": [selected]})).mark_rule(color=INK, strokeWidth=2).encode(
        x="Step:Q", tooltip=[alt.Tooltip("Step:Q", title="Selected step")])
    st.altair_chart(alt.layer(lines, rule).properties(height=210), width="stretch")
    st.caption("Mastery of each skill over the episode. The black line is the selected step.")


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


def _episode_section(episode: dict, case: dict) -> None:
    show(section("The episode, step by step",
                 "Each cell is one step, coloured by the activity the Tutor chose. Pick a step to see what both "
                 "agents saw, what each decided and why."))
    step = _step_picker(episode, case)
    _state(step, episode["steps"][-1]["step"])
    show('<div class="p2-pair">'
         + agent_panel(ASSESSOR, "Assessor", "counterfactual explanation", _assessor_body(step))
         + agent_panel(TUTOR, "Tutor", "feature importance", _tutor_body(step))
         + "</div>")
    st.caption("These explain the trained model's decisions. They are not causal claims about real learning.")
    _mastery_chart(episode, step["step"])
    _all_decisions(episode)


# ---------------------------------------------------------------- three techniques

def _technique_comparison(case: dict) -> None:
    rows = _comparison(case["profile"], case["learner_seed"], case["training_seed"])
    passed = [r["technique"] for r in rows if r["passed"]]
    lead = (f"The same learner, played by the three agent pairs of training seed {case['training_seed']}. "
            f"{len(passed)} of {len(rows)} got the learner to pass.")
    cards = []
    for r in rows:
        verdict = ('<span class="p2-verdict pass">Passed</span>' if r["passed"]
                   else '<span class="p2-verdict fail">Not passed</span>')
        current = " cur" if r["algorithm"] == case["algorithm"] else ""
        tag = "shown above" if current else ("required technique" if r["algorithm"] != "dqn" else "extra technique")
        cards.append(
            f'<div class="p2-tech{current}"><div class="h">{esc(r["technique"])}</div><div class="tag">{tag}</div>{verdict}'
            f'<dl><dt>Steps</dt><dd>{r["steps"]}</dd><dt>Attempts used</dt><dd>{r["attempts_used"]} / {BUDGET}</dd>'
            f'<dt>Mastery gain</dt><dd>+{r["mastery_gain"]:.1f}</dd><dt>Repeated content</dt><dd>{r["repeats"]}</dd>'
            f'<dt>Assessor reward</dt><dd>{r["assessor_return"]:.2f}</dd>'
            f'<dt>Tutor reward</dt><dd>{r["tutor_return"]:.2f}</dd></dl></div>')
    show(section("Same learner, three techniques", lead) + f'<div class="p2-score">{"".join(cards)}</div>')
    st.write("")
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
    inject_phase2_styles()
    render_shared_sidebar("multiagent")
    show(page_head(
        "Two agents, one learner",
        "Two trained agents guide a simulated learner from the first lesson to the final exam. The Assessor "
        "decides when the learner is ready for the final; the Tutor picks each lesson or exercise. Every "
        "decision comes with an explanation."))
    case = _controls()
    with st.spinner("Playing the episode and explaining each decision..."):
        try:
            episode = _episode(case["algorithm"], case["training_seed"], case["profile"], case["learner_seed"])
        except FileNotFoundError as error:
            st.error(f"{error}. Run `python scripts/train_multiagent.py` (Person 4) first.")
            return
    _learner_card(episode)
    _episode_section(episode, case)
    _technique_comparison(case)
    _glossary()
    st.caption("All results come from the learner simulator, not real students.")


render_page()
