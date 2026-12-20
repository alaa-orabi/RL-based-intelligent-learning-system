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
    """Inject the one visual system shared by every page of the app.

    Native Streamlit elements (titles, tables, metrics, alerts, forms, charts, the sidebar) are styled here,
    so every page gets the same look without changing its logic.
    """
    import streamlit as st

    if not hasattr(st, "markdown"):
        return
    P = PALETTE
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        :root {{ color-scheme: light; }}
        html, body, [class*="css"], .stApp {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: {P["primary_text"]};
            background-color: {P["page_bg"]};
        }}
        .stAppDeployButton, [data-testid="stAppDeployButton"] {{ display: none !important; }}
        [data-testid="stHeader"] {{ background: transparent; }}
        [data-testid="stMainBlockContainer"], .block-container {{
            max-width: 1200px; padding-top: 2.4rem !important; padding-bottom: 4rem !important;
        }}

        /* Text */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stMarkdown, .stMarkdown p, .stMarkdown li,
        [data-testid="stWidgetLabel"] label, [data-testid="stWidgetLabel"] p,
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{
            color: {P["primary_text"]} !important;
        }}
        .stMarkdown p, .stMarkdown li {{ line-height: 1.6; }}
        [data-testid="stCaptionContainer"], .stCaption {{ color: {P["secondary_text"]} !important; }}
        [data-testid="stHeading"] h1 {{
            font-size: 1.85rem !important; font-weight: 700 !important; letter-spacing: -.02em; padding: 0 0 .3rem;
        }}
        [data-testid="stHeading"] h2 {{
            font-size: 1.35rem !important; font-weight: 700 !important; letter-spacing: -.012em;
            padding: 1.6rem 0 .2rem;
        }}
        [data-testid="stHeading"] h3 {{
            font-size: 1.15rem !important; font-weight: 700 !important; letter-spacing: -.01em;
            padding: 1.7rem 0 .25rem;
        }}
        [data-testid="stHeadingWithActionElements"] a, [data-testid="stHeaderActionElements"] {{ display: none !important; }}
        hr {{ border-color: {P["border"]} !important; margin: 1.6rem 0 !important; }}

        /* Sidebar */
        [data-testid="stSidebar"] {{
            background-color: {P["card_bg"]} !important; border-right: 1px solid {P["border"]};
        }}
        [data-testid="stSidebar"] * {{ color: {P["primary_text"]}; }}
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {{ color: {P["secondary_text"]} !important; }}
        [data-testid="stSidebar"] a {{
            color: {P["primary_text"]} !important; font-weight: 500; border-radius: 8px;
        }}
        [data-testid="stSidebar"] a:hover {{
            background-color: {P["light_accent"]} !important; color: {P["accent"]} !important;
        }}
        [data-testid="stSidebarHeader"] {{ height: 2.6rem; min-height: 2.6rem; padding-bottom: 0; }}
        [data-testid="stSidebarUserContent"] {{ padding-top: 0 !important; }}
        .st-key-pls_nav {{ gap: 0 !important; }}
        .st-key-pls_nav [data-testid="stVerticalBlock"] {{ gap: 0 !important; }}
        .st-key-pls_nav [data-testid="stElementContainer"] {{ margin: 0 !important; }}
        .st-key-pls_nav [data-testid="stPageLink"] {{ margin: 0 !important; }}
        .st-key-pls_nav [data-testid="stMarkdownContainer"] {{ margin: 0 !important; }}
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"]:has(.pls-learner-head) {{ margin-bottom: 0 !important; }}
        .st-key-pls_nav [data-testid="stPageLink-NavLink"] {{
            padding: .38rem .6rem !important; margin: 1px 0 !important; border-radius: 8px; line-height: 1.3;
        }}
        .st-key-pls_nav [data-testid="stPageLink-NavLink"] p {{ font-size: .875rem !important; font-weight: 500; }}
        .st-key-pls_nav [data-testid="stPageLink-NavLink"] span[data-testid="stIconMaterial"] {{
            color: #94A3B8 !important; font-size: 1.15rem !important;
        }}
        .st-key-pls_nav_active [data-testid="stPageLink-NavLink"] {{
            background: {P["light_accent"]} !important; box-shadow: inset 3px 0 0 {P["accent"]};
        }}
        .st-key-pls_nav_active [data-testid="stPageLink-NavLink"] p,
        .st-key-pls_nav_active [data-testid="stPageLink-NavLink"] span {{
            color: {P["accent"]} !important; font-weight: 600 !important;
        }}
        .pls-brand {{ display: flex; align-items: center; gap: .65rem; margin: 0 0 .4rem .35rem; }}
        .pls-brand-mark {{
            width: 2rem; height: 2rem; border-radius: 9px; background: {P["accent"]}; color: #fff !important;
            display: inline-flex; align-items: center; justify-content: center; font-weight: 700; font-size: .8rem;
            letter-spacing: .02em; flex: none;
        }}
        .pls-brand-name {{ display: block; font-weight: 700; font-size: .95rem; letter-spacing: -.01em; line-height: 1.2; }}
        .pls-brand-sub {{ display: block; color: {P["secondary_text"]} !important; font-size: .76rem; line-height: 1.3; }}
        .pls-nav-group {{
            color: {P["secondary_text"]} !important; font-size: .74rem; font-weight: 600;
            margin: 1rem 0 .3rem .6rem; letter-spacing: .01em;
        }}
        .pls-learner-head {{
            border-top: 1px solid {P["border"]}; padding-top: 1.1rem; margin: 1.1rem 0 .1rem .1rem;
        }}

        /* Inputs and controls */
        [data-baseweb="select"] > div, [data-baseweb="input"] > div, .stTextInput input, .stTextArea textarea {{
            background-color: {P["card_bg"]} !important; color: {P["primary_text"]} !important;
            border-color: {P["border"]} !important; border-radius: 10px !important;
        }}
        [data-baseweb="popover"] ul, [data-baseweb="menu"] {{
            background-color: {P["card_bg"]} !important; color: {P["primary_text"]} !important;
        }}
        .stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button {{
            border-radius: 10px !important; font-weight: 600 !important; min-height: 2.55rem;
        }}
        .stButton button[kind="secondary"], .stDownloadButton button, [data-testid="stFormSubmitButton"] button[kind="secondary"] {{
            background-color: {P["card_bg"]} !important; color: {P["primary_text"]} !important;
            border: 1px solid {P["border"]} !important;
        }}
        .stButton button[kind="secondary"]:hover, .stDownloadButton button:hover {{
            border-color: {P["accent"]} !important; color: {P["accent"]} !important;
        }}
        .stButton button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"] {{
            background-color: {P["accent"]} !important; color: #FFFFFF !important; border-color: {P["accent"]} !important;
        }}
        [data-baseweb="tab-list"] {{ gap: .4rem; border-bottom: 1px solid {P["border"]}; }}
        [data-baseweb="tab-list"] button {{ color: {P["secondary_text"]} !important; font-weight: 600 !important; }}
        [data-baseweb="tab-list"] button[aria-selected="true"] {{ color: {P["accent"]} !important; }}
        [data-baseweb="tab-highlight"] {{ background-color: {P["accent"]} !important; }}

        /* Containers */
        [data-testid="stExpander"] details, [data-testid="stExpander"] {{
            background-color: {P["card_bg"]} !important; border-color: {P["border"]} !important; border-radius: 12px !important;
        }}
        [data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {{
            color: {P["primary_text"]} !important; font-weight: 600;
        }}
        [data-testid="stForm"] {{
            background: {P["card_bg"]}; border: 1px solid {P["border"]} !important; border-radius: 14px !important;
            padding: 1.1rem 1.25rem .5rem !important;
        }}
        [data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] > div:has(> [data-testid="stVerticalBlock"]) {{
            border-radius: 14px;
        }}
        [data-testid="stMain"] [data-testid="stMetric"] {{
            background: {P["card_bg"]}; border: 1px solid {P["border"]}; border-radius: 12px; padding: .85rem 1rem;
        }}
        [data-testid="stMetricLabel"] p {{ color: {P["secondary_text"]} !important; font-weight: 500; font-size: .82rem; }}
        [data-testid="stMetricValue"] {{ font-weight: 700; font-size: 1.6rem !important; letter-spacing: -.01em; }}
        [data-testid="stAlert"], [data-testid="stAlertContainer"] {{ border-radius: 12px !important; }}
        [data-testid="stDataFrame"], [data-testid="stTable"] {{
            border: 1px solid {P["border"]}; border-radius: 12px; overflow: hidden; background: {P["card_bg"]};
        }}
        [data-testid="stTable"] table {{ border-collapse: collapse; width: 100%; font-size: .88rem; }}
        [data-testid="stTable"] th {{
            background: {P["neutral_bg"]} !important; color: {P["secondary_text"]} !important; font-weight: 600 !important;
            text-align: left !important; border: 0 !important; border-bottom: 1px solid {P["border"]} !important;
        }}
        [data-testid="stTable"] td {{ border: 0 !important; border-bottom: 1px solid {P["neutral_bg"]} !important; }}
        [data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] {{
            background: {P["card_bg"]}; border: 1px solid {P["border"]}; border-radius: 12px; padding: .8rem .9rem .4rem;
        }}
        [data-testid="stImage"] img {{ border-radius: 12px; border: 1px solid {P["border"]}; background: #fff; }}
        code {{
            background-color: {P["light_accent"]} !important; color: #1E40AF !important;
            padding: 0.12rem 0.35rem; border-radius: 4px; font-size: 0.85em;
        }}

        /* Page and section headers */
        .pls-head {{ margin: 0 0 1.6rem; }}
        .pls-title {{
            font-size: 1.85rem; font-weight: 700; letter-spacing: -.02em; line-height: 1.2; margin: 0 0 .4rem;
            color: {P["primary"]};
        }}
        .pls-subtitle {{ color: #475569; font-size: 1rem; line-height: 1.55; margin: 0; max-width: 72ch; }}
        .pls-hero {{ margin: 0 0 1.4rem; }}
        .pls-hero-eyebrow {{ display: none; }}
        .pls-hero-title {{
            font-size: 1.85rem; font-weight: 700; letter-spacing: -.02em; line-height: 1.2; color: {P["primary"]};
            margin: 0 0 .4rem 0;
        }}
        .pls-hero-subtitle {{ font-size: 1rem; line-height: 1.55; color: #475569; margin: 0; max-width: 72ch; }}
        .pls-section-head {{ margin: 2.3rem 0 .85rem; }}
        .pls-section-title {{
            font-size: 1.22rem; font-weight: 700; letter-spacing: -.01em; color: {P["primary"]}; margin: 0;
        }}
        .pls-section-desc {{
            font-size: .92rem; line-height: 1.5; color: {P["secondary_text"]}; margin: .25rem 0 0 0; max-width: 78ch;
        }}

        /* Cards and small parts */
        .pls-card {{
            background: {P["card_bg"]}; border: 1px solid {P["border"]}; border-radius: 14px;
            padding: 1.1rem 1.25rem; margin-bottom: .75rem;
        }}
        .pls-card-title {{ font-weight: 700; font-size: 1rem; margin: 0 0 .3rem; color: {P["primary"]}; }}
        .pls-card-text {{ font-size: .9rem; line-height: 1.55; color: #475569; }}
        .pls-kpi-card {{
            background: {P["card_bg"]}; border: 1px solid {P["border"]}; border-radius: 12px;
            padding: .9rem 1.05rem; height: 100%; min-height: 6.4rem;
        }}
        .pls-kpi-label {{ font-size: .8rem; font-weight: 500; color: {P["secondary_text"]}; margin-bottom: .3rem; }}
        .pls-kpi-value {{
            font-size: 1.55rem; font-weight: 700; letter-spacing: -.01em; line-height: 1.2; color: {P["primary"]};
            margin-bottom: .2rem; font-variant-numeric: tabular-nums;
        }}
        .pls-kpi-sub {{ font-size: .8rem; color: {P["secondary_text"]}; line-height: 1.4; }}
        .pls-badge {{
            display: inline-block; font-size: .76rem; font-weight: 600; padding: .2rem .6rem;
            border-radius: 999px; line-height: 1.3;
        }}
        .pls-empty {{
            background: {P["card_bg"]}; border: 1px dashed #CBD5E1; border-radius: 12px; padding: 1.2rem 1.35rem;
            color: {P["secondary_text"]};
        }}
        .pls-workflow {{ display: flex; flex-wrap: wrap; align-items: center; gap: .5rem; margin: .5rem 0 .75rem 0; }}
        .pls-workflow-step {{
            background: {P["card_bg"]}; border: 1px solid {P["border"]}; border-radius: 999px;
            padding: .45rem .9rem; font-size: .86rem; font-weight: 600; color: {P["primary"]};
        }}
        .pls-workflow-arrow {{ color: #94A3B8; font-weight: 700; }}
        .pls-dest {{
            background: {P["card_bg"]}; border: 1px solid {P["border"]}; border-radius: 14px;
            padding: 1rem 1.15rem .35rem; min-height: 7.6rem;
        }}
        .pls-dest.main {{ border-color: {P["accent"]}; box-shadow: inset 0 3px 0 {P["accent"]}; }}
        .pls-dest-title {{ font-weight: 700; font-size: 1rem; margin: 0 0 .3rem; color: {P["primary"]}; }}
        .pls-dest-text {{ font-size: .86rem; line-height: 1.5; color: #475569; margin: 0 0 .6rem; min-height: 3.9rem; }}
        .pls-group-label {{ font-size: .85rem; font-weight: 600; color: {P["secondary_text"]}; margin: 1.1rem 0 .5rem; }}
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


def render_page_header(title: str, subtitle: str, eyebrow: str = "") -> None:
    """Render the page title and one-line subtitle used by every page."""
    import streamlit as st

    if hasattr(st, "markdown"):
        st.markdown(
            f'<div class="pls-head"><div class="pls-title">{html.escape(title)}</div>'
            f'<div class="pls-subtitle">{html.escape(subtitle)}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.title(title)
        st.caption(subtitle)


def render_section_header(title: str, description: str = "") -> None:
    """Render a section title with an optional one-line description."""
    import streamlit as st

    if hasattr(st, "markdown"):
        desc_html = f'<div class="pls-section-desc">{html.escape(description)}</div>' if description else ""
        st.markdown(
            f'<div class="pls-section-head"><div class="pls-section-title">{html.escape(title)}</div>{desc_html}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.subheader(title)
        if description:
            st.caption(description)


def render_card(title: str, body_html: str) -> None:
    """Render a white card with a title and pre-escaped HTML body."""
    import streamlit as st

    st.markdown(
        f'<div class="pls-card"><div class="pls-card-title">{html.escape(title)}</div>'
        f'<div class="pls-card-text">{body_html}</div></div>',
        unsafe_allow_html=True,
    )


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
