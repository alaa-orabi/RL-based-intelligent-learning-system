"""Shared EdTech SaaS design system and reusable UI components.

Streamlit is imported lazily inside rendering functions so all modules remain
importable in headless test environments without starting a Streamlit runtime.
"""
from __future__ import annotations

import html

PALETTE = {
    "primary": "#111827",
    "secondary": "#1E293B",
    "accent": "#2563EB",
    "light_accent": "#EFF6FF",
    "page_bg": "#F8FAFC",
    "card_bg": "#FFFFFF",
    "primary_text": "#0F172A",
    "secondary_text": "#64748B",
    "border": "#E2E8F0",
    "success": "#16A34A",
    "success_bg": "#F0FDF4",
    "warning": "#D97706",
    "warning_bg": "#FFFBEB",
    "danger": "#DC2626",
    "danger_bg": "#FEF2F2",
    "neutral": "#94A3B8",
    "neutral_bg": "#F1F5F9",
}

MASTERY_STATUS_COLORS = {
    "Not yet assessed": {"fg": "#475569", "bg": "#F1F5F9", "hex": PALETTE["neutral"]},
    "Weak": {"fg": "#B91C1C", "bg": "#FEF2F2", "hex": PALETTE["danger"]},
    "Developing": {"fg": "#B45309", "bg": "#FFFBEB", "hex": PALETTE["warning"]},
    "Proficient": {"fg": "#1D4ED8", "bg": "#EFF6FF", "hex": PALETTE["accent"]},
    "Mastered": {"fg": "#15803D", "bg": "#F0FDF4", "hex": PALETTE["success"]},
}

SEMANTIC_BADGES = {
    "success": (PALETTE["success"], PALETTE["success_bg"]),
    "warning": (PALETTE["warning"], PALETTE["warning_bg"]),
    "danger": (PALETTE["danger"], PALETTE["danger_bg"]),
    "accent": (PALETTE["accent"], PALETTE["light_accent"]),
    "neutral": ("#475569", PALETTE["neutral_bg"]),
}


def mastery_color_spec(status_label: str | None) -> dict[str, str]:
    """Return foreground, background, and chart hex color for a backend mastery label."""
    label = status_label or "Not yet assessed"
    return MASTERY_STATUS_COLORS.get(label, MASTERY_STATUS_COLORS["Not yet assessed"])


def inject_global_styles() -> None:
    """Inject consistent SaaS dashboard CSS cleanly into Streamlit."""
    import streamlit as st

    if not hasattr(st, "markdown"):
        return
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        :root {{
            color-scheme: light;
        }}
        html, body, [class*="css"], .stApp {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: {PALETTE["primary_text"]};
            background-color: {PALETTE["page_bg"]};
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stMarkdown, .stMarkdown p, .stMarkdown li,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stMetricValue"],
        [data-testid="stMetricLabel"] {{
            color: {PALETTE["primary_text"]} !important;
        }}
        [data-testid="stCaptionContainer"], .stCaption {{
            color: {PALETTE["secondary_text"]} !important;
        }}
        [data-testid="stSidebar"] {{
            background-color: {PALETTE["card_bg"]} !important;
            border-right: 1px solid {PALETTE["border"]};
        }}
        [data-testid="stSidebar"] * {{
            color: {PALETTE["primary_text"]};
        }}
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {{
            color: {PALETTE["secondary_text"]} !important;
        }}
        [data-testid="stSidebar"] a {{
            color: {PALETTE["primary_text"]} !important;
            font-weight: 500;
            border-radius: 8px;
        }}
        [data-testid="stSidebar"] a:hover {{
            background-color: {PALETTE["light_accent"]} !important;
            color: {PALETTE["accent"]} !important;
        }}
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        .stTextInput input {{
            background-color: {PALETTE["card_bg"]} !important;
            color: {PALETTE["primary_text"]} !important;
            border-color: {PALETTE["border"]} !important;
        }}
        [data-baseweb="popover"] ul,
        [data-baseweb="menu"] {{
            background-color: {PALETTE["card_bg"]} !important;
            color: {PALETTE["primary_text"]} !important;
        }}
        [data-baseweb="tab-list"] button {{
            color: {PALETTE["secondary_text"]} !important;
            font-weight: 600 !important;
        }}
        [data-baseweb="tab-list"] button[aria-selected="true"] {{
            color: {PALETTE["accent"]} !important;
            border-bottom-color: {PALETTE["accent"]} !important;
        }}
        [data-testid="stExpander"] {{
            background-color: {PALETTE["card_bg"]} !important;
            border: 1px solid {PALETTE["border"]} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary * {{
            color: {PALETTE["primary_text"]} !important;
            font-weight: 600;
        }}
        .stButton button[kind="secondary"] {{
            background-color: {PALETTE["card_bg"]} !important;
            color: {PALETTE["primary_text"]} !important;
            border: 1px solid {PALETTE["border"]} !important;
        }}
        .stButton button[kind="primary"] {{
            background-color: {PALETTE["accent"]} !important;
            color: #FFFFFF !important;
            border-color: {PALETTE["accent"]} !important;
        }}
        code {{
            background-color: {PALETTE["light_accent"]} !important;
            color: #1E40AF !important;
            padding: 0.12rem 0.35rem;
            border-radius: 4px;
            font-size: 0.85em;
        }}
        .pls-hero {{
            background: {PALETTE["card_bg"]};
            border: 1px solid {PALETTE["border"]};
            border-top: 4px solid {PALETTE["accent"]};
            border-radius: 12px;
            padding: 1.75rem 2rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }}
        .pls-hero-eyebrow {{
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: {PALETTE["accent"]};
            background: {PALETTE["light_accent"]};
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.75rem;
        }}
        .pls-hero-title {{
            font-size: 1.85rem;
            font-weight: 700;
            line-height: 1.25;
            color: {PALETTE["primary"]};
            margin: 0 0 0.5rem 0;
        }}
        .pls-hero-subtitle {{
            font-size: 1rem;
            line-height: 1.55;
            color: {PALETTE["secondary_text"]};
            margin: 0;
        }}
        .pls-card {{
            background: {PALETTE["card_bg"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}
        .pls-kpi-card {{
            background: {PALETTE["card_bg"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            height: 100%;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}
        .pls-kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            color: {PALETTE["secondary_text"]};
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.35rem;
        }}
        .pls-kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            line-height: 1.2;
            color: {PALETTE["primary"]};
            margin-bottom: 0.25rem;
        }}
        .pls-kpi-sub {{
            font-size: 0.82rem;
            color: {PALETTE["secondary_text"]};
        }}
        .pls-badge {{
            display: inline-block;
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            line-height: 1.3;
        }}
        .pls-section-head {{
            margin-top: 1.1rem;
            margin-bottom: 0.6rem;
        }}
        .pls-section-title {{
            font-size: 1.18rem;
            font-weight: 700;
            color: {PALETTE["primary"]};
            margin: 0;
        }}
        .pls-section-desc {{
            font-size: 0.88rem;
            color: {PALETTE["secondary_text"]};
            margin: 0.15rem 0 0 0;
        }}
        .pls-empty {{
            background: {PALETTE["card_bg"]};
            border: 1px dashed {PALETTE["border"]};
            border-radius: 10px;
            padding: 1.25rem 1.4rem;
            color: {PALETTE["secondary_text"]};
        }}
        .pls-workflow {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
            margin: 0.5rem 0 0.75rem 0;
        }}
        .pls-workflow-step {{
            background: {PALETTE["card_bg"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 3px solid {PALETTE["accent"]};
            border-radius: 8px;
            padding: 0.55rem 0.85rem;
            font-size: 0.86rem;
            font-weight: 600;
            color: {PALETTE["primary"]};
        }}
        .pls-workflow-arrow {{
            color: {PALETTE["secondary_text"]};
            font-weight: 700;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(label: str, tone: str = "neutral") -> str:
    """Return an HTML pill badge for a semantic tone."""
    fg, bg = SEMANTIC_BADGES.get(tone, SEMANTIC_BADGES["neutral"])
    return (
        f'<span class="pls-badge" style="color:{fg};background:{bg};">'
        f"{html.escape(label)}</span>"
    )


def mastery_badge_html(status_label: str | None) -> str:
    """Return an HTML pill badge styled from the backend mastery status."""
    label = status_label or "Not yet assessed"
    colors = mastery_color_spec(label)
    return (
        f'<span class="pls-badge" style="color:{colors["fg"]};background:{colors["bg"]};">'
        f"{html.escape(label)}</span>"
    )


def render_page_header(title: str, subtitle: str, eyebrow: str = "Task 19 · Person 1 & 2") -> None:
    """Render a clean, consistent page header."""
    import streamlit as st

    if hasattr(st, "markdown"):
        st.markdown(
            f"""
            <div class="pls-hero" style="padding:1.25rem 1.5rem;">
                <div class="pls-hero-eyebrow">{html.escape(eyebrow)}</div>
                <h1 class="pls-hero-title" style="font-size:1.55rem;">{html.escape(title)}</h1>
                <p class="pls-hero-subtitle">{html.escape(subtitle)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.title(title)
        st.caption(subtitle)


def render_section_header(title: str, description: str = "") -> None:
    """Render a consistent section heading with optional supporting caption."""
    import streamlit as st

    if hasattr(st, "markdown"):
        desc_html = (
            f'<p class="pls-section-desc">{html.escape(description)}</p>'
            if description
            else ""
        )
        st.markdown(
            f'<div class="pls-section-head"><h3 class="pls-section-title">{html.escape(title)}</h3>{desc_html}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.subheader(title)
        if description:
            st.caption(description)


def render_kpi_grid(cards: list[dict], columns_per_row: int = 4) -> None:
    """Render a responsive grid of KPI cards (`label`, `value`, optional `sub`)."""
    import streamlit as st

    if not cards:
        return
    for start in range(0, len(cards), columns_per_row):
        row = cards[start : start + columns_per_row]
        cols = st.columns(len(row))
        for col, card in zip(cols, row):
            label = str(card.get("label", ""))
            value = str(card.get("value", ""))
            sub = str(card.get("sub", ""))
            if hasattr(col, "markdown"):
                sub_html = f'<div class="pls-kpi-sub">{html.escape(sub)}</div>' if sub else ""
                col.markdown(
                    f"""
                    <div class="pls-kpi-card">
                        <div class="pls-kpi-label">{html.escape(label)}</div>
                        <div class="pls-kpi-value">{html.escape(value)}</div>
                        {sub_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                col.metric(label, value)


def render_empty_state(title: str, message: str) -> None:
    """Render an informative empty-state panel."""
    import streamlit as st

    if hasattr(st, "markdown"):
        st.markdown(
            f"""
            <div class="pls-empty">
                <strong style="color:{PALETTE['primary']};">{html.escape(title)}</strong><br/>
                <span>{html.escape(message)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info(f"{title}: {message}")
