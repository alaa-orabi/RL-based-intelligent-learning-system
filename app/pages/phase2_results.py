"""Person 6 (Phase 2): the evaluation results of Person 5 and the published XAI examples, in one page.

Nothing is recomputed here: every number is read from `outputs/phase2/person5_final/` and every example from
`docs/phase2/*_examples.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.ui.state_manager import render_shared_sidebar  # noqa: E402
from app.ui.phase2_style import (  # noqa: E402
    ASSESSOR,
    TUTOR,
    agent_panel,
    bars,
    esc,
    inject_phase2_styles,
    page_head,
    section,
    show,
)
from app.ui.theme import inject_global_styles  # noqa: E402

RESULTS = _ROOT / "outputs" / "phase2" / "person5_final"
DOCS = _ROOT / "docs" / "phase2"
REQUIRED = ("comparison_table.csv", "paired_comparisons.csv", "multi_seed_summary.csv",
            "convergence_summary.csv", "single_vs_multi.csv", "training_time.csv")


def _pct(v) -> str:
    return "n/a" if pd.isna(v) else f"{float(v) * 100:.1f}%"


def _ci(row, low="pass_ci_low", high="pass_ci_high") -> str:
    if pd.isna(row[low]) or pd.isna(row[high]):
        return "n/a"
    return f"[{float(row[low]) * 100:.1f}, {float(row[high]) * 100:.1f}]"


@st.cache_data(show_spinner=False)
def _csv(name: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


def load(name: str) -> pd.DataFrame:
    path = RESULTS / name
    return _csv(name, path.stat().st_mtime)


def _image(name: str, caption: str) -> None:
    path = RESULTS / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")


KIND_COLORS = {"baseline": "#94A3B8", "default": "#2563EB", "tuned": "#1E3A8A", "single": "#D97706"}
AXIS = (0.60, 0.90)


def _friendly(group: str, note: str, kind: str) -> str:
    names = {"rule_baseline": "Rules for both agents", "first_eligible": "Rule Assessor + first eligible activity",
             "random_tutor": "Rule Assessor + random Tutor", "always_final": "Final at once (lower bound)",
             "single_policy_as_tutor": "Rule Assessor + Phase 1 policy as Tutor"}
    if group in names:
        return names[group]
    label = group.replace(" default", "").replace(" (extra)", "")
    if kind == "tuned":
        return label.split(" tuned")[0] + " tuned, 1 seed"
    return label + ", 3 seeds"


def _rank_rows(table: pd.DataFrame, single: pd.DataFrame) -> list[dict]:
    rows = [{"name": _friendly(r["group"], r["note"], r["kind"]), "kind": r["kind"], "group": r["group"],
             "rate": float(r["pass_rate"]), "low": float(r["pass_ci_low"]), "high": float(r["pass_ci_high"])}
            for _, r in table.iterrows()]
    for policy, name in (("single_main_rl", "Single agent, Phase 1 main policy"),
                         ("single_alternative_rl", "Single agent, Phase 1 alternative")):
        hit = single[single["policy"] == policy]
        if not hit.empty:
            r = hit.iloc[0]
            rows.append({"name": name, "kind": "single", "group": policy, "rate": float(r["pass_rate"]),
                         "low": float(r["pass_ci_low"]), "high": float(r["pass_ci_high"])})
    return sorted(rows, key=lambda r: -r["rate"])


def _x(value: float) -> float:
    lo, hi = AXIS
    return max(0.0, min(1.0, (value - lo) / (hi - lo))) * 100


def _overview(table: pd.DataFrame, single: pd.DataFrame) -> None:
    rows = _rank_rows(table, single)
    rule = next(r for r in rows if r["group"] == "rule_baseline")
    learned = [r for r in rows if r["kind"] in ("default", "tuned")]
    best = max(learned, key=lambda r: r["rate"])
    beats = best["low"] > rule["rate"]
    answer = (f"{'Yes' if beats else 'Not yet'}. The best trained pair ({best['name']}) passes "
              f"{_pct(best['rate'])} of learners and the rule baseline {_pct(rule['rate'])}; "
              + ("the gap is outside the interval." if beats else "the gap is inside the uncertainty interval."))
    plot = []
    for r in rows:
        color = KIND_COLORS[r["kind"]]
        hollow = "background:#fff;border:2px solid " + color if r["kind"] == "tuned" else "background:" + color
        plot.append(
            f'<div class="p2-rank-row{" hl" if r["group"] == "rule_baseline" else ""}" '
            f'title="{esc(r["name"])}: {_pct(r["rate"])}, 95% interval {_pct(r["low"])} to {_pct(r["high"])}">'
            f'<span>{esc(r["name"])}</span><div class="p2-rank-plot">'
            f'<span class="ref" style="left:{_x(rule["rate"]):.2f}%"></span>'
            f'<span class="ci" style="left:{_x(r["low"]):.2f}%;width:{_x(r["high"]) - _x(r["low"]):.2f}%"></span>'
            f'<span class="dot" style="left:{_x(r["rate"]):.2f}%;{hollow}"></span></div>'
            f'<span class="v">{_pct(r["rate"])}</span></div>')
    ticks = "".join(f'<span style="left:{_x(t / 100):.2f}%">{t}%</span>' for t in range(60, 91, 5))
    legend = ('<span><i style="--c:#94A3B8"></i>rule baselines</span>'
              '<span><i style="--c:#2563EB"></i>trained pair, mean of 3 seeds</span>'
              '<span><i style="--c:#fff;border:2px solid #1E3A8A"></i>trained pair, tuned, 1 seed</span>'
              '<span><i style="--c:#D97706"></i>single agent from Phase 1</span>'
              '<span>dashed line: rules for both agents</span>')
    show(f"""
    <div class="p2-card">
      <div class="p2-kicker">Do the trained agent pairs beat simple rules?</div>
      <div class="p2-answer">{esc(answer)}</div>
      <div class="p2-small">Share of the 900 held-out learners who passed the official final. Lines are 95%
      intervals: over learners for single runs, over the three training seeds for 3-seed rows.</div>
      <div class="p2-rank">{"".join(plot)}
        <div class="p2-rank-row"><span></span><div class="p2-ticks">{ticks}</div><span></span></div>
      </div>
      <div class="p2-legend">{legend}</div>
    </div>
    """)


def _findings(table: pd.DataFrame, paired: pd.DataFrame, seeds: pd.DataFrame, conv: pd.DataFrame,
              single: pd.DataFrame) -> None:
    allp = paired[paired["profile"] == "all"]

    def pair(name):
        hit = allp[allp["comparison"] == name]
        return None if hit.empty else hit.iloc[0]

    qs = pair("Q-learning vs SARSA (default, training seed 1200)")
    defaults = seeds[~seeds["pass_rate_sd"].isna()]
    sd_low, sd_high = defaults["pass_rate_sd"].min() * 100, defaults["pass_rate_sd"].max() * 100
    settled, runs = int(conv["settled_seeds"].sum()), int(conv["training_seeds"].sum())
    main = single[single["policy"] == "single_main_rl"]
    vs = [pair(f"{t} default (two agents) vs single-agent main_rl") for t in ("Q-learning", "SARSA", "DQN")]
    vs = [v for v in vs if v is not None]
    cards = []
    if qs is not None:
        cards.append(("Q-learning or SARSA?",
                      (f"No real difference: {float(qs['diff']) * 100:+.1f} points on the same learners."
                       if float(qs["mcnemar_p"]) >= 0.05 else
                       f"A real difference: {float(qs['diff']) * 100:+.1f} points on the same learners."),
                      f"Training seed 1200, exact McNemar p = {float(qs['mcnemar_p']):.2f}. The other seeds agree."))
    cards.append(("How much does the training seed matter?",
                  f"As much as the technique: the same settings vary by {sd_low:.1f} to {sd_high:.1f} points (SD) between seeds.",
                  "Standard deviation of the success rate across three training seeds. Single-seed numbers can be luck."))
    cards.append(("Did training converge?",
                  f"{'Mostly not yet' if settled * 2 < runs else 'Mostly yes'}: {settled} of {runs} learning curves "
                  "settled within the budget.",
                  "Settled means the moving average stayed inside a 5% band until training ended."))
    if not main.empty and vs:
        diffs = [float(v["diff"]) * 100 for v in vs]
        ps = [float(v["mcnemar_p"]) for v in vs]
        cards.append(("Two agents or one?",
                      f"Two trained agents are {min(diffs):+.1f} to {max(diffs):+.1f} points above the Phase 1 "
                      f"agent ({_pct(main.iloc[0]['pass_rate'])})"
                      + (", not a significant gain." if min(ps) >= 0.05 else "."),
                      f"Training seed 1200, same learners, p = {min(ps):.2f} to {max(ps):.2f}."))
    show(section("What the evaluation shows") + '<div class="p2-findings">' + "".join(
        f'<div class="p2-finding"><div class="q">{esc(q)}</div><div class="a">{esc(a)}</div>'
        f'<div class="e">{esc(e)}</div></div>' for q, a, e in cards) + "</div>")


def _technique_table(table: pd.DataFrame) -> None:
    _lead("Success = official final passed. 900 held-out cases per policy (300 per profile), the same cases for "
          "every policy. Intervals: Wilson over cases; t interval across training seeds for multi-seed rows.")
    frame = pd.DataFrame([{
        "Group": r["group"], "Kind": r["kind"], "Training seeds": int(r["n_training_seeds"]),
        "Success": _pct(r["pass_rate"]), "95% CI (%)": _ci(r),
        "Length (steps)": round(r["mean_steps"], 1), "Attempts": round(r["mean_attempts"], 1),
        "Assessor reward": round(r["mean_assessor_return"], 2), "Tutor reward": round(r["mean_tutor_return"], 2),
        "Seconds / episode": round(r["mean_seconds_per_episode"], 4),
        "Final too early": _pct(r["chosen_too_early_rate"]), "Forced at budget": _pct(r["forced_at_budget_rate"]),
    } for _, r in table.iterrows()])
    st.dataframe(frame, hide_index=True, width="stretch")
    _image("pass_rate_comparison.png", "Success rate with 95% intervals")
    with st.expander("Length, rewards and time per policy"):
        _image("metrics_panel.png", "Length, rewards and time")
    with st.expander("Success rate by learner profile"):
        _image("pass_rate_by_profile.png", "By profile")


def _paired(paired: pd.DataFrame) -> None:
    _lead("A minus B on the same learners: percentile bootstrap interval and exact McNemar test. "
          "p below 0.05 means the difference is unlikely to be chance.")
    rows = paired[paired["profile"] == "all"]
    st.dataframe(pd.DataFrame([{
        "Comparison": r["comparison"], "A": _pct(r["pass_rate_a"]), "B": _pct(r["pass_rate_b"]),
        "Difference (points)": round(float(r["diff"]) * 100, 1),
        "95% CI (points)": f"[{float(r['diff_ci_low']) * 100:.1f}, {float(r['diff_ci_high']) * 100:.1f}]",
        "Only A passed": int(r["only_a_passed"]), "Only B passed": int(r["only_b_passed"]),
        "McNemar p": round(float(r["mcnemar_p"]), 3),
    } for _, r in rows.iterrows()]), hide_index=True, width="stretch")


def _seeds(seeds: pd.DataFrame) -> None:
    _lead("Each training seed's policy plays the same 900 cases. Three seeds give wide t intervals.")
    st.dataframe(pd.DataFrame([{
        "Group": r["label"], "Seeds": r["training_seeds"], "Success (mean)": _pct(r["pass_rate"]),
        "95% t CI (%)": _ci(r, "pass_rate_ci_low", "pass_rate_ci_high"),
        "SD (points)": None if pd.isna(r["pass_rate_sd"]) else round(float(r["pass_rate_sd"]) * 100, 1),
        "Length (steps)": round(r["mean_steps"], 1),
    } for _, r in seeds.iterrows()]), hide_index=True, width="stretch")
    _image("multi_seed_pass_rate.png", "Success rate per training seed")


def _convergence(conv: pd.DataFrame) -> None:
    _lead("Settled = the moving average stays inside a 5% band until training ends. Few runs settle within the "
          "training budget; see Person 5's sensitivity table for wider bands.")
    st.dataframe(pd.DataFrame([{
        "Agent": r["agent"], "Policy": r["label"], "Runs": int(r["training_seeds"]),
        "Settled runs": int(r["settled_seeds"]), "Final moving average": round(r["final_ma_mean"], 2),
        "SD across seeds": round(r["final_ma_sd"], 2),
        "Settling episode": None if pd.isna(r["convergence_mean"]) else int(r["convergence_mean"]),
    } for _, r in conv.iterrows()]), hide_index=True, width="stretch")
    _image("learning_curves.png", "Learning curves (moving average)")
    with st.expander("Learning gain per technique"):
        _image("learning_gain.png", "Learning gain: last window minus first window")


def _single(single: pd.DataFrame, timing: pd.DataFrame, single_tab, time_tab) -> None:
    with single_tab:
        _lead("Same learners and the same success definition. Rewards are not compared: the two systems use "
              "different reward functions.")
        st.dataframe(pd.DataFrame([{
            "System": r["system"], "Policy": r["policy"], "Success": _pct(r["pass_rate"]), "95% CI (%)": _ci(r),
            "Length (steps)": round(r["mean_steps"], 1),
            "Seconds / episode": round(r["mean_seconds_per_episode"], 4),
        } for _, r in single.iterrows()]), hide_index=True, width="stretch")
        _image("single_vs_multi.png", "Two agents vs single agent")
        st.caption(
            "The Phase 1 submission reported 84.7% for the single agent. That number came from an earlier "
            "simulator and an earlier training of the policy; on the Phase 2 simulator the same Phase 1 code "
            "gives the value above.")
    with time_tab:
        _lead("Wall-clock time to train 100 episodes on the evaluation machine.")
        st.dataframe(pd.DataFrame([{
            "Algorithm": r["algorithm"], "Episodes": int(r["episodes"]), "Seconds": round(r["seconds"], 2),
            "Seconds / episode": round(r["seconds_per_episode"], 4),
        } for _, r in timing.iterrows()]), hide_index=True, width="stretch")


def _lead(*parts: str) -> None:
    st.caption(" ".join(parts))


def _xai_examples() -> None:
    show(section("Published explanation examples",
                 "Verified examples from Persons 1 and 2, made with the agents of their own studies (not the joint "
                 "policies of the demo page). Each record stores its observation, so it can be regenerated."))
    cf_path, fi_path = DOCS / "counterfactual_examples.json", DOCS / "feature_importance_examples.json"
    left, right = st.columns(2)
    if cf_path.exists():
        cf = json.loads(cf_path.read_text(encoding="utf-8"))
        with left:
            pick = st.selectbox(f"Assessor example ({len(cf)})", range(len(cf)), key="p6_cf_example",
                                format_func=lambda i: f"{cf[i]['case'].replace('_', ' ')} ({cf[i]['policy']})")
            ex = cf[pick]["xai"]
            show(agent_panel(ASSESSOR, "Assessor", "counterfactual explanation",
                             f'<div class="p2-why">{esc(ex["sentence"])}</div>'
                             f'<div class="p2-note">{esc(ex["why_not"])}</div>'))
    if fi_path.exists():
        fi = json.loads(fi_path.read_text(encoding="utf-8"))
        with right:
            name = st.selectbox(f"Tutor example ({len(fi)})", list(fi), key="p6_fi_example",
                                format_func=lambda k: f"{k.replace('_', ' ')} ({fi[k]['policy']})")
            ex = fi[name]["xai"]
            body = f'<div class="p2-why">{esc(ex["educator_summary"])}</div>'
            if ex.get("attribution_applicable"):
                ranked = sorted(ex["attributions"].items(), key=lambda kv: -kv[1])
                body += '<div class="p2-sub">Contribution of each signal</div>' + bars(
                    [(g.replace("_", " "), float(v)) for g, v in ranked])
            body += f'<div class="p2-note">{esc(ex["claim"])}</div>'
            show(agent_panel(TUTOR, "Tutor", "feature importance", body))


def render_page() -> None:
    st.set_page_config(page_title="Phase 2 Results", page_icon="📈", layout="wide")
    inject_global_styles()
    inject_phase2_styles()
    render_shared_sidebar("phase2_results")
    show(page_head(
        "Phase 2 results",
        "How the trained agent pairs did on 900 held-out simulated learners, compared with simple rules and the "
        "single agent from Phase 1. Evaluation by Person 5; every number is read from their result files."))
    missing = [name for name in REQUIRED if not (RESULTS / name).exists()]
    if missing:
        st.error("Missing evaluation files: " + ", ".join(missing)
                 + ". Run `python scripts/evaluate_comparison.py --workers 2 --time-training 100`.")
        return
    table, single = load("comparison_table.csv"), load("single_vs_multi.csv")
    paired, seeds, conv = load("paired_comparisons.csv"), load("multi_seed_summary.csv"), load("convergence_summary.csv")
    _overview(table, single)
    _findings(table, paired, seeds, conv, single)
    show(section("The full numbers", "Every table and figure of the evaluation, one topic per tab."))
    tabs = st.tabs(["Techniques", "Paired tests", "Training seeds", "Convergence", "Two agents vs one",
                    "Training time"])
    with tabs[0]:
        _technique_table(table)
    with tabs[1]:
        _paired(paired)
    with tabs[2]:
        _seeds(seeds)
    with tabs[3]:
        _convergence(conv)
    _single(single, load("training_time.csv"), tabs[4], tabs[5])
    _xai_examples()
    st.caption("All results come from the learner simulator, not real students. Full report: "
               "outputs/phase2/person5_final/results.md.")


render_page()
