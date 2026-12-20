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
from app.ui.theme import (  # noqa: E402
    inject_global_styles,
    render_kpi_grid,
    render_page_header,
    render_section_header,
)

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


def _overview(table: pd.DataFrame, single: pd.DataFrame) -> None:
    learned = table[table["kind"].isin(["default", "tuned"])]
    best = learned.loc[learned["pass_rate"].idxmax()]
    rule = table[table["group"] == "rule_baseline"].iloc[0]
    first = table[table["group"] == "first_eligible"].iloc[0]
    main = single[single["policy"] == "single_main_rl"]
    cards = [
        {"label": "Best learned two-agent system", "value": _pct(best["pass_rate"]),
         "sub": f"{best['group']} ({int(best['n_training_seeds'])} training seed"
                f"{'s' if int(best['n_training_seeds']) != 1 else ''})"},
        {"label": "Rule baseline (two agents)", "value": _pct(rule["pass_rate"]), "sub": "rule Assessor + rule Tutor"},
        {"label": "First-eligible baseline", "value": _pct(first["pass_rate"]), "sub": "best row overall"},
    ]
    if not main.empty:
        cards.append({"label": "Single agent (Phase 1 policy)", "value": _pct(main.iloc[0]["pass_rate"]),
                      "sub": "main_rl on the same learners"})
    render_kpi_grid(cards, columns_per_row=4)


def _technique_table(table: pd.DataFrame) -> None:
    render_section_header(
        "Technique comparison",
        "Success = official final passed. 900 held-out cases per policy (300 per profile), the same cases for "
        "every policy. Intervals: Wilson over cases; t interval across training seeds for multi-seed rows.",
    )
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
    render_section_header(
        "Paired tests",
        "A minus B on the same learners: percentile bootstrap interval and exact McNemar test. "
        "p below 0.05 means the difference is unlikely to be chance.",
    )
    rows = paired[paired["profile"] == "all"]
    st.dataframe(pd.DataFrame([{
        "Comparison": r["comparison"], "A": _pct(r["pass_rate_a"]), "B": _pct(r["pass_rate_b"]),
        "Difference (points)": round(float(r["diff"]) * 100, 1),
        "95% CI (points)": f"[{float(r['diff_ci_low']) * 100:.1f}, {float(r['diff_ci_high']) * 100:.1f}]",
        "Only A passed": int(r["only_a_passed"]), "Only B passed": int(r["only_b_passed"]),
        "McNemar p": round(float(r["mcnemar_p"]), 3),
    } for _, r in rows.iterrows()]), hide_index=True, width="stretch")


def _seeds(seeds: pd.DataFrame) -> None:
    render_section_header(
        "Several training seeds",
        "Each training seed's policy plays the same 900 cases. Three seeds give wide t intervals.",
    )
    st.dataframe(pd.DataFrame([{
        "Group": r["label"], "Seeds": r["training_seeds"], "Success (mean)": _pct(r["pass_rate"]),
        "95% t CI (%)": _ci(r, "pass_rate_ci_low", "pass_rate_ci_high"),
        "SD (points)": None if pd.isna(r["pass_rate_sd"]) else round(float(r["pass_rate_sd"]) * 100, 1),
        "Length (steps)": round(r["mean_steps"], 1),
    } for _, r in seeds.iterrows()]), hide_index=True, width="stretch")
    _image("multi_seed_pass_rate.png", "Success rate per training seed")


def _convergence(conv: pd.DataFrame) -> None:
    render_section_header(
        "Convergence of the learning curves",
        "Settled = the moving average stays inside a 5% band until training ends. Few runs settle within the "
        "training budget; see Person 5's sensitivity table for wider bands.",
    )
    st.dataframe(pd.DataFrame([{
        "Agent": r["agent"], "Policy": r["label"], "Runs": int(r["training_seeds"]),
        "Settled runs": int(r["settled_seeds"]), "Final moving average": round(r["final_ma_mean"], 2),
        "SD across seeds": round(r["final_ma_sd"], 2),
        "Settling episode": None if pd.isna(r["convergence_mean"]) else int(r["convergence_mean"]),
    } for _, r in conv.iterrows()]), hide_index=True, width="stretch")
    _image("learning_curves.png", "Learning curves (moving average)")
    with st.expander("Learning gain per technique"):
        _image("learning_gain.png", "Learning gain: last window minus first window")


def _single(single: pd.DataFrame, timing: pd.DataFrame) -> None:
    render_section_header(
        "Two agents vs the single agent of Phase 1",
        "Same learners and the same success definition. Rewards are not compared: the two systems use different "
        "reward functions.",
    )
    st.dataframe(pd.DataFrame([{
        "System": r["system"], "Policy": r["policy"], "Success": _pct(r["pass_rate"]), "95% CI (%)": _ci(r),
        "Length (steps)": round(r["mean_steps"], 1), "Seconds / episode": round(r["mean_seconds_per_episode"], 4),
    } for _, r in single.iterrows()]), hide_index=True, width="stretch")
    _image("single_vs_multi.png", "Two agents vs single agent")
    st.caption(
        "The Phase 1 submission reported 84.7% for the single agent. That number came from an earlier simulator "
        "and an earlier training of the policy; on the Phase 2 simulator the same Phase 1 code gives the value above."
    )
    render_section_header("Training time", "Wall-clock time to train 100 episodes on the evaluation machine.")
    st.dataframe(pd.DataFrame([{
        "Algorithm": r["algorithm"], "Episodes": int(r["episodes"]), "Seconds": round(r["seconds"], 2),
        "Seconds / episode": round(r["seconds_per_episode"], 4),
    } for _, r in timing.iterrows()]), hide_index=True, width="stretch")


def _xai_examples() -> None:
    render_section_header(
        "Published XAI examples",
        "Verified examples from Persons 1 and 2, made with the separately trained agents of their own studies "
        "(not the joint policies of the demo page). Each record stores its observation, so it can be regenerated.",
    )
    cf_path, fi_path = DOCS / "counterfactual_examples.json", DOCS / "feature_importance_examples.json"
    left, right = st.columns(2)
    if cf_path.exists():
        cf = json.loads(cf_path.read_text(encoding="utf-8"))
        with left:
            st.markdown(f"**Assessor · counterfactual explanations** ({len(cf)} examples)")
            pick = st.selectbox("Example", range(len(cf)), key="p6_cf_example",
                                format_func=lambda i: f"{cf[i]['case']} ({cf[i]['policy']})")
            ex = cf[pick]
            st.info(ex["xai"]["sentence"])
            st.caption(ex["xai"]["why_not"])
    if fi_path.exists():
        fi = json.loads(fi_path.read_text(encoding="utf-8"))
        with right:
            st.markdown(f"**Tutor · feature importance** ({len(fi)} examples)")
            name = st.selectbox("Example", list(fi), key="p6_fi_example",
                                format_func=lambda k: f"{k} ({fi[k]['policy']})")
            ex = fi[name]["xai"]
            st.info(ex["educator_summary"])
            if ex.get("attribution_applicable"):
                ranked = sorted(ex["attributions"].items(), key=lambda kv: -abs(kv[1]))
                st.dataframe(pd.DataFrame([{"Feature group": g, "Contribution": round(v, 4)} for g, v in ranked]),
                             hide_index=True, width="stretch")
            st.caption(ex["claim"])


def render_page() -> None:
    st.set_page_config(page_title="Phase 2 Results", page_icon="📈", layout="wide")
    inject_global_styles()
    render_shared_sidebar("phase2_results")
    render_page_header(
        "Phase 2 Results: Multi-Agent Evaluation",
        "Q-learning, SARSA and DQN agent pairs against the baselines and the Phase 1 single agent, on the same "
        "held-out simulated learners (evaluation by Person 5).",
        eyebrow="Task 19 · Phase 2 · Person 6",
    )
    missing = [name for name in REQUIRED if not (RESULTS / name).exists()]
    if missing:
        st.error("Missing evaluation files: " + ", ".join(missing)
                 + ". Run `python scripts/evaluate_comparison.py --workers 2 --time-training 100`.")
        return
    table, single = load("comparison_table.csv"), load("single_vs_multi.csv")
    _overview(table, single)
    _technique_table(table)
    _paired(load("paired_comparisons.csv"))
    _seeds(load("multi_seed_summary.csv"))
    _convergence(load("convergence_summary.csv"))
    _single(single, load("training_time.csv"))
    st.divider()
    _xai_examples()
    st.caption("All results come from the learner simulator, not real students. Full report: "
               "outputs/phase2/person5_final/results.md.")


render_page()
