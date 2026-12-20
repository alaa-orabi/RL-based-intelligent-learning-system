"""Shared look of the two Phase 2 pages (Person 6).

One idea runs through both pages: each agent has its own colour, used wherever that agent appears
(violet for the Assessor, teal for the Tutor), and the episode is drawn as a strip of steps.
Everything here returns HTML strings; the pages render them with `show()`.
"""

from __future__ import annotations

import html

INK = "#0F172A"
MUTED = "#64748B"
LINE = "#E2E8F0"

ASSESSOR = {"ink": "#5B21B6", "line": "#7C3AED", "soft": "#F5F3FF", "edge": "#DDD6FE"}
TUTOR = {"ink": "#115E59", "line": "#0D9488", "soft": "#F0FDFA", "edge": "#99F6E4"}

# Tutor activity types in the episode strip: learning content in blues, assessment-like work in warm colours.
ACTIVITY_COLORS = {
    "lesson": "#93C5FD",
    "exercise": "#2563EB",
    "checkpoint": "#F59E0B",
    "challenge": "#E11D48",
}
FINAL_COLOR = INK
TOWARD, AGAINST = "#0D9488", "#EA580C"

_CSS = f"""
<style>
.p2-head{{margin:.1rem 0 1.2rem}}
.p2-title{{font-size:1.85rem;font-weight:700;letter-spacing:-.02em;line-height:1.2;margin:0 0 .35rem;color:{INK}}}
.p2-subtitle{{margin:0;color:#475569;font-size:.98rem;line-height:1.55;max-width:74ch}}
.p2-h2{{font-size:1.22rem;font-weight:700;letter-spacing:-.01em;color:{INK};margin:2.3rem 0 .25rem}}
.p2-lead{{color:{MUTED};font-size:.92rem;line-height:1.5;margin:0 0 1rem;max-width:78ch}}
.p2-card{{background:#fff;border:1px solid {LINE};border-radius:16px;padding:1.35rem 1.5rem}}
.p2-small{{font-size:.84rem;color:{MUTED};line-height:1.5}}
.p2-num{{font-variant-numeric:tabular-nums}}
[data-testid="stForm"]{{background:#fff;border:1px solid {LINE} !important;border-radius:16px !important;padding:1rem 1.2rem .4rem !important}}

/* learner card */
.p2-learner{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);gap:2.2rem}}
.p2-kicker{{font-size:.86rem;color:{MUTED};margin:0 0 .15rem}}
.p2-name{{font-size:1.85rem;font-weight:700;letter-spacing:-.02em;margin:0;color:{INK};font-variant-numeric:tabular-nums}}
.p2-verdict{{display:inline-block;font-weight:600;font-size:.92rem;border-radius:999px;padding:.32rem .85rem;margin:.7rem 0 1.1rem}}
.p2-verdict.pass{{background:#DCFCE7;color:#166534}}
.p2-verdict.fail{{background:#FEE2E2;color:#991B1B}}
.p2-label{{font-size:.86rem;font-weight:600;color:{INK};margin:0 0 .35rem}}
.p2-budget{{display:grid;grid-template-columns:repeat(60,minmax(0,1fr));gap:2px;margin:0 0 .35rem}}
.p2-budget i{{display:block;height:16px;border-radius:2px;background:#E2E8F0}}
.p2-budget i.u{{background:{INK}}}
.p2-skill{{display:grid;grid-template-columns:minmax(7rem,10rem) minmax(0,1fr) 6.2rem;align-items:center;gap:.8rem;margin:.6rem 0}}
.p2-skill-name{{font-size:.88rem;color:#334155}}
.p2-track{{position:relative;height:10px;border-radius:999px;background:#EEF2F7}}
.p2-track .fill{{position:absolute;left:0;top:0;bottom:0;border-radius:999px;background:#2563EB}}
.p2-track .start{{position:absolute;top:-4px;width:3px;height:18px;margin-left:-1px;background:{INK};border-radius:2px}}
.p2-skill-val{{font-size:.86rem;color:#334155;text-align:right;font-variant-numeric:tabular-nums}}
.p2-who-row{{display:grid;grid-template-columns:1fr 1fr;gap:1.2rem;margin-top:1.3rem;padding-top:1.1rem;border-top:1px solid {LINE}}}
.p2-who{{border-left:4px solid var(--a);padding:.1rem 0 .1rem .85rem;font-size:.9rem;line-height:1.55;color:#334155}}
.p2-who strong{{color:var(--ink);display:block;font-size:.95rem;margin-bottom:.15rem}}

/* episode strip */
.p2-strip{{display:grid;grid-template-columns:repeat(var(--n),minmax(0,1fr));gap:3px;padding-top:16px}}
.p2-cell{{position:relative;height:34px;border-radius:5px;background:var(--c)}}
.p2-cell.sel{{box-shadow:0 0 0 2px #fff,0 0 0 4px {INK}}}
.p2-cell .star{{position:absolute;top:-16px;left:50%;transform:translateX(-50%);font-size:.78rem;line-height:1;color:#B45309}}
.p2-cell .flag{{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#fff;font-size:.8rem}}
.p2-axis{{display:grid;grid-template-columns:repeat(var(--n),minmax(0,1fr));gap:3px;margin-top:5px;font-size:.7rem;color:#94A3B8;text-align:center;font-variant-numeric:tabular-nums}}
.p2-axis span.sel{{color:{INK};font-weight:700}}
.p2-legend{{display:flex;flex-wrap:wrap;gap:.4rem 1.2rem;font-size:.8rem;color:#475569;margin:.75rem 0 1.1rem}}
.p2-legend span{{display:inline-flex;align-items:center;gap:.4rem}}
.p2-legend i{{display:inline-block;width:12px;height:12px;border-radius:3px;background:var(--c)}}

/* what the agents saw */
.p2-state{{display:grid;grid-template-columns:auto minmax(0,1fr);gap:1.8rem;align-items:center;background:#F1F5F9;border-radius:14px;padding:1rem 1.3rem;margin:1rem 0}}
.p2-stepno{{font-size:2rem;font-weight:700;letter-spacing:-.02em;color:{INK};line-height:1;font-variant-numeric:tabular-nums}}
.p2-stepno small{{display:block;font-size:.78rem;font-weight:500;color:{MUTED};letter-spacing:0;margin-top:.3rem}}
.p2-state-grid{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1.1rem}}
.p2-meter-label{{display:flex;justify-content:space-between;font-size:.8rem;color:#334155;margin-bottom:.3rem}}
.p2-meter{{height:8px;border-radius:999px;background:#fff;overflow:hidden}}
.p2-meter i{{display:block;height:100%;border-radius:999px;background:var(--c,#2563EB)}}

/* agent panels */
.p2-agent{{background:#fff;border:1px solid {LINE};border-radius:16px;overflow:hidden}}
.p2-band{{background:var(--soft);border-bottom:1px solid var(--edge);color:var(--ink);padding:.7rem 1.15rem;display:flex;justify-content:space-between;align-items:baseline;gap:1rem}}
.p2-band b{{font-size:.98rem}}
.p2-band span{{font-size:.8rem;opacity:.85}}
.p2-body{{padding:1.05rem 1.15rem 1.2rem}}
.p2-decision{{font-size:1.35rem;font-weight:700;letter-spacing:-.01em;margin:0;color:{INK};line-height:1.25}}
.p2-meta{{font-size:.84rem;color:{MUTED};margin:.2rem 0 .9rem}}
.p2-why{{border-left:3px solid var(--line);padding:.15rem 0 .15rem .9rem;color:#1E293B;line-height:1.55;margin:0 0 1.1rem;font-size:.93rem}}
.p2-sub{{font-size:.86rem;font-weight:600;color:{INK};margin:0 0 .55rem}}
.p2-chain{{display:flex;flex-wrap:wrap;align-items:center;gap:.45rem}}
.p2-chip{{border:1px solid #CBD5E1;border-radius:8px;padding:.3rem .65rem;font-size:.84rem;background:#fff;color:#1E293B}}
.p2-chip.to{{background:var(--soft);border-color:var(--line);color:var(--ink);font-weight:600}}
.p2-ans{{width:22px;height:22px;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;font-size:.72rem;font-weight:700;color:#fff;background:#16A34A}}
.p2-ans.no{{background:#DC2626}}
.p2-arrow{{color:#94A3B8;font-size:.95rem}}
.p2-bars{{margin-top:.2rem}}
.p2-bar-row{{display:grid;grid-template-columns:minmax(7rem,10.5rem) minmax(0,1fr) 3.8rem;gap:.65rem;align-items:center;margin:.32rem 0;font-size:.84rem;color:#334155}}
.p2-bar{{position:relative;height:12px;border-radius:3px;background:#F1F5F9}}
.p2-bar i{{position:absolute;top:0;bottom:0;left:0;border-radius:3px}}
.p2-bar-row .v{{text-align:right;font-variant-numeric:tabular-nums;color:{MUTED}}}
.p2-note{{font-size:.81rem;color:{MUTED};margin-top:.75rem;line-height:1.5}}
.p2-warn{{background:#FFFBEB;color:#92400E;border-radius:10px;padding:.6rem .8rem;font-size:.83rem;line-height:1.5;margin-top:.8rem}}
details.p2-more{{margin-top:.9rem;font-size:.84rem;color:#334155}}
details.p2-more summary{{cursor:pointer;color:#475569;font-weight:600}}
details.p2-more .d{{margin:.5rem 0 0;line-height:1.5}}

.p2-pair{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem;align-items:stretch;margin-bottom:.4rem}}
.p2-pair .p2-agent{{height:100%}}
/* technique scoreboard */
.p2-score{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem}}
.p2-tech{{background:#fff;border:1px solid {LINE};border-radius:16px;padding:1.05rem 1.2rem}}
.p2-tech.cur{{border:2px solid {INK}}}
.p2-tech .h{{margin:0;font-size:1.02rem;color:{INK}}}
.p2-tech .tag{{font-size:.76rem;color:{MUTED};margin-top:.1rem}}
.p2-tech dl{{display:grid;grid-template-columns:1fr auto;gap:.35rem .8rem;margin:.85rem 0 0;font-size:.87rem}}
.p2-tech dt{{color:{MUTED}}}
.p2-tech dd{{margin:0;font-weight:600;color:{INK};text-align:right;font-variant-numeric:tabular-nums}}

/* results page */
.p2-answer{{font-size:1.3rem;font-weight:700;letter-spacing:-.01em;color:{INK};line-height:1.35;margin:.1rem 0 .4rem;max-width:62ch}}
.p2-rank{{margin-top:1.1rem}}
.p2-rank-row{{display:grid;grid-template-columns:minmax(10rem,17rem) minmax(0,1fr) 4.2rem;gap:.9rem;align-items:center;padding:.32rem 0;font-size:.87rem;color:#334155}}
.p2-rank-row.hl{{font-weight:600;color:{INK}}}
.p2-rank-plot{{position:relative;height:16px}}
.p2-rank-plot .bar{{position:absolute;top:3px;height:10px;left:0;border-radius:3px;background:var(--c)}}
.p2-rank-plot .ci{{position:absolute;top:7px;height:2px;background:{INK};opacity:.55}}
.p2-rank-plot .ref{{position:absolute;top:-3px;bottom:-3px;width:0;border-left:1px dashed #64748B}}
.p2-rank-plot .dot{{position:absolute;top:2px;width:12px;height:12px;margin-left:-6px;border-radius:50%;box-sizing:border-box}}
.p2-ticks{{position:relative;height:16px;font-size:.72rem;color:#94A3B8;font-variant-numeric:tabular-nums}}
.p2-ticks span{{position:absolute;transform:translateX(-50%)}}
.p2-legend i{{box-sizing:border-box}}
.p2-rank-row .v{{text-align:right;font-variant-numeric:tabular-nums}}
.p2-findings{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}}
.p2-finding{{background:#fff;border:1px solid {LINE};border-radius:16px;padding:1.05rem 1.25rem}}
.p2-finding .q{{margin:0 0 .4rem;font-size:.9rem;font-weight:600;color:{MUTED}}}
.p2-finding .a{{margin:0 0 .45rem;font-size:1.02rem;font-weight:600;color:{INK};line-height:1.45}}
.p2-finding .e{{margin:0;font-size:.84rem;color:{MUTED};line-height:1.5}}

@media (max-width:900px){{
  .p2-learner,.p2-who-row,.p2-findings,.p2-pair{{grid-template-columns:1fr}}
  .p2-score{{grid-template-columns:1fr}}
  .p2-state{{grid-template-columns:1fr}}
  .p2-state-grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}
}}
</style>
"""


def esc(value) -> str:
    return html.escape(str(value))


def compact(markup: str) -> str:
    """Strip indentation and blank lines so Streamlit's markdown keeps the block as raw HTML."""
    return " ".join(line.strip() for line in markup.splitlines() if line.strip())


def show(markup: str) -> None:
    import streamlit as st

    st.markdown(compact(markup), unsafe_allow_html=True)


def inject_phase2_styles() -> None:
    import streamlit as st

    st.markdown(compact(_CSS), unsafe_allow_html=True)


def page_head(title: str, text: str) -> str:
    return f'<div class="p2-head"><div class="p2-title">{esc(title)}</div><div class="p2-subtitle">{esc(text)}</div></div>'


def section(title: str, lead: str = "") -> str:
    lead_html = f'<div class="p2-lead">{esc(lead)}</div>' if lead else ""
    return f'<div class="p2-h2">{esc(title)}</div>{lead_html}'


def agent_vars(agent: dict) -> str:
    return (f"--ink:{agent['ink']};--line:{agent['line']};--soft:{agent['soft']};"
            f"--edge:{agent['edge']};--a:{agent['line']}")


def agent_panel(agent: dict, name: str, method: str, body: str) -> str:
    return (f'<div class="p2-agent" style="{agent_vars(agent)}">'
            f'<div class="p2-band"><b>{esc(name)}</b><span>{esc(method)}</span></div>'
            f'<div class="p2-body">{body}</div></div>')


def bars(rows: list[tuple[str, float]], scale: float | None = None) -> str:
    """Horizontal contribution bars: teal toward the decision, orange against it."""
    top = scale or max((abs(v) for _, v in rows), default=0.0) or 1.0
    out = []
    for label, value in rows:
        width = min(abs(value) / top, 1.0) * 100
        color = TOWARD if value >= 0 else AGAINST
        out.append(f'<div class="p2-bar-row" title="{esc(label)}: {value:+.3f}"><span>{esc(label)}</span>'
                   f'<div class="p2-bar"><i style="width:{width:.1f}%;background:{color}"></i></div>'
                   f'<span class="v">{value:+.3f}</span></div>')
    return '<div class="p2-bars">' + "".join(out) + "</div>"
