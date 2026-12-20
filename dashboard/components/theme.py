"""Shared design tokens, Plotly template, and theme injection."""

import streamlit as st
import plotly.graph_objects as go
import plotly.io as pio

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------
PIN_COLORS = ["#A78BFA", "#2DD4BF", "#F472B6", "#FB923C"]

FONT_SANS = "'IBM Plex Sans', sans-serif"
FONT_MONO = "'IBM Plex Mono', monospace"


def base_layout(**overrides) -> dict:
    layout = dict(
        template="graphite",
        height=300,
        margin=dict(t=28, b=32, l=48, r=12),
        # The Streamlit frontend fills unset backgrounds and font with the
        # config.toml colours, and they win over the template. Set them here.
        paper_bgcolor=GRAPHITE["panel"], plot_bgcolor=GRAPHITE["panel"],
        font=dict(family="IBM Plex Mono, monospace", size=11, color=GRAPHITE["text_secondary"]),
    )
    # The legend sits at y=1.02, in the top margin. With a title as well,
    # 28px is too small and they overlap.
    if "title" in overrides and overrides.get("showlegend") is not False:
        layout["margin"] = dict(t=56, b=32, l=48, r=12)
    layout.update(overrides)
    return layout


# ---------------------------------------------------------------------------
# Graphite — dark design system (docs/specs/graphite-ui.md). All pages use it.
# ---------------------------------------------------------------------------
GRAPHITE = {
    "canvas": "#121417",
    "panel": "#1A1D22",
    "raised": "#23272E",
    "line": "#2E333B",
    "grid": "#22262C",
    "text": "#E8EAED",
    "text_secondary": "#A3AAB5",
    "text_muted": "#8A919C",
    "accent": "#F5A623",
    "info": "#5CB8F0",
    "benchmark": "#B7BDC7",
    "positive": "#3DCC85",
    "negative": "#FF6B66",
    "warning": "#E8C547",
}

pio.templates["graphite"] = go.layout.Template(layout=dict(
    paper_bgcolor=GRAPHITE["panel"],
    plot_bgcolor=GRAPHITE["panel"],
    font=dict(family="IBM Plex Mono, monospace", size=11, color=GRAPHITE["text_secondary"]),
    margin=dict(t=28, b=32, l=48, r=12),
    xaxis=dict(gridcolor=GRAPHITE["grid"], zerolinecolor=GRAPHITE["line"], linecolor=GRAPHITE["line"]),
    yaxis=dict(gridcolor=GRAPHITE["grid"], zerolinecolor=GRAPHITE["line"], linecolor=GRAPHITE["line"]),
    colorway=[GRAPHITE["info"], GRAPHITE["benchmark"], GRAPHITE["accent"], GRAPHITE["positive"], "#A78BFA", "#2DD4BF"],
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=GRAPHITE["text"])),
    hoverlabel=dict(bgcolor=GRAPHITE["raised"], bordercolor=GRAPHITE["line"],
                    font=dict(family="IBM Plex Mono, monospace", color=GRAPHITE["text"])),
))

# Containers created with a key that starts with "gr-panel" become panels.
_GRAPHITE_CSS = f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"] {{ background-color: {GRAPHITE["canvas"]}; }}
[data-testid="stMain"] {{ color: {GRAPHITE["text"]}; font-family: {FONT_SANS}; font-size: 13px; }}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] :is(p, li, h1, h2, h3, h4, strong, em, td, th),
[data-testid="stMain"] [data-testid="stHeading"] :is(h1, h2, h3, h4),
[data-testid="stMain"] [data-testid="stWidgetLabel"] p,
[data-testid="stMain"] [data-testid="stAlertContainer"] p,
[data-testid="stMain"] [data-testid="stExpander"] summary p {{ color: {GRAPHITE["text"]}; font-family: {FONT_SANS}; }}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] :is(p, li) {{ font-size: 13px; }}
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {{ color: {GRAPHITE["text_secondary"]}; }}
[data-testid="stMain"] [data-testid="stExpander"] details {{ background: {GRAPHITE["panel"]}; border: 1px solid {GRAPHITE["line"]}; border-radius: 2px; }}
[data-testid="stMain"] [data-testid="stExpander"] summary svg {{ fill: {GRAPHITE["text"]}; color: {GRAPHITE["text"]}; }}
[data-testid="stMain"] hr {{ border-color: {GRAPHITE["line"]}; }}
[data-testid="stMain"] [data-baseweb="tab-list"] button p {{ color: {GRAPHITE["text_secondary"]}; font-size: 13px; }}
[data-testid="stMain"] [data-baseweb="tab-list"] button[aria-selected="true"] p {{ color: {GRAPHITE["text"]}; font-weight: 600; }}
[data-testid="stMain"] [data-baseweb="tab-highlight"] {{ background-color: {GRAPHITE["accent"]}; }}
[data-testid="stMain"] [data-baseweb="tab-border"] {{ background-color: {GRAPHITE["line"]}; }}
[data-testid="stMain"] [data-testid="stBaseButton-segmented_control"] {{
    background: {GRAPHITE["panel"]}; border-color: {GRAPHITE["line"]}; color: {GRAPHITE["text_secondary"]};
}}
[data-testid="stMain"] [data-testid="stBaseButton-segmented_controlActive"] {{
    background: {GRAPHITE["panel"]}; border-color: {GRAPHITE["accent"]}; color: {GRAPHITE["accent"]};
}}
[data-testid="stMain"] [data-testid^="stBaseButton-segmented_control"] p {{ color: inherit; }}
[data-testid="stMain"] [data-baseweb="input"],
[data-testid="stMain"] [data-baseweb="base-input"],
[data-testid="stMain"] [data-baseweb="select"] > div,
[data-testid="stMain"] [data-testid="stNumberInputContainer"] {{
    background: {GRAPHITE["panel"]}; border-color: {GRAPHITE["line"]};
}}
[data-testid="stMain"] [data-baseweb="input"] input,
[data-testid="stMain"] [data-baseweb="select"] div,
[data-testid="stMain"] [data-baseweb="select"] input {{ color: {GRAPHITE["text"]}; }}
[data-testid="stMain"] [data-baseweb="select"] svg {{ color: {GRAPHITE["text_secondary"]}; fill: {GRAPHITE["text_secondary"]}; }}
[data-testid="stMain"] :is([data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"]) {{
    background: {GRAPHITE["panel"]}; color: {GRAPHITE["text"]}; border-color: {GRAPHITE["line"]};
}}
[data-testid="stMain"] [data-testid="stBaseButton-primary"],
[data-testid="stMain"] [data-testid="stBaseButton-primaryFormSubmit"] {{
    background: {GRAPHITE["accent"]}; border-color: {GRAPHITE["accent"]}; color: {GRAPHITE["canvas"]}; border-radius: 2px;
}}
[data-testid="stMain"] [data-testid="stBaseButton-secondary"],
[data-testid="stMain"] [data-testid="stBaseButton-secondaryFormSubmit"] {{
    background: {GRAPHITE["panel"]}; border-color: {GRAPHITE["line"]}; color: {GRAPHITE["text"]}; border-radius: 2px;
}}
[data-testid="stMain"] :is([data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-primaryFormSubmit"], [data-testid="stBaseButton-secondaryFormSubmit"]) p {{ color: inherit; }}
[data-testid="stMain"] [data-testid="stTable"] > div {{ background: {GRAPHITE["panel"]}; border-color: {GRAPHITE["line"]}; }}
[data-testid="stMain"] [data-testid="stTableStyledTable"] {{ color: {GRAPHITE["text"]}; font-family: {FONT_MONO}; font-variant-numeric: tabular-nums; }}
[data-testid="stMain"] [data-testid="stTableStyledTable"] :is(th, td) {{ border-color: {GRAPHITE["line"]}; }}
[data-testid="stMain"] [data-testid="stTableStyledTable"] th,
[data-testid="stMain"] [data-testid="stTableStyledTable"] th [data-testid="stMarkdownContainer"] {{
    color: {GRAPHITE["text_secondary"]}; font-family: {FONT_SANS};
}}
[data-testid="stHeader"] [data-testid="stToolbar"],
[data-testid="stHeader"] [data-testid="stToolbar"] * {{ color: {GRAPHITE["text_secondary"]}; }}
[data-testid="stMain"] [class*="st-key-gr-panel"] {{
    background: {GRAPHITE["panel"]}; border: 1px solid {GRAPHITE["line"]};
    border-radius: 2px; padding: 10px 12px;
}}
[data-testid="stMain"] [data-testid="stVerticalBlock"] {{ gap: 6px; }}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] {{ margin-bottom: 0; }}
[data-testid="stMain"] [data-testid="stHeading"] h2 {{ font-size: 16px; font-weight: 600; }}
[data-testid="stMain"] [data-testid="stHeading"] h3 {{ font-size: 14px; font-weight: 600; }}
[data-testid="stMain"] [data-baseweb="tag"] {{
    background: {GRAPHITE["raised"]}; border: 1px solid {GRAPHITE["line"]}; border-radius: 2px;
}}
[data-testid="stMain"] [data-baseweb="tag"] *,
[data-testid="stMain"] [data-baseweb="tag"] svg {{ color: {GRAPHITE["text"]}; }}
.mono, [data-testid="stMain"] [data-testid="stMarkdownContainer"] .mono {{ font-family: {FONT_MONO}; font-variant-numeric: tabular-nums; }}
</style>
"""


def inject_graphite_theme():
    st.markdown(_GRAPHITE_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Colours for the shared components. The components use the old key names
# ("primary", "surface", "hairline", ...). This maps them to Graphite values.
# ---------------------------------------------------------------------------
_PALETTE = {
    "canvas": GRAPHITE["canvas"],
    "surface": GRAPHITE["panel"],
    "raised": GRAPHITE["raised"],
    "hairline": GRAPHITE["line"],
    "grid": GRAPHITE["grid"],
    "zeroline": GRAPHITE["line"],
    "text": GRAPHITE["text"],
    "text_secondary": GRAPHITE["text_secondary"],
    "text_muted": GRAPHITE["text_muted"],
    "primary": GRAPHITE["info"],
    "positive": GRAPHITE["positive"],
    "negative": GRAPHITE["negative"],
    "warning": GRAPHITE["warning"],
}


def palette() -> dict:
    """Return the Graphite colours under the key names of the shared components."""
    return _PALETTE
