"""Shared design tokens, Plotly template, and theme injection."""

import streamlit as st
import plotly.graph_objects as go
import plotly.io as pio

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------
COLORS = {
    "canvas": "#0B375D",
    "surface": "rgba(79,195,232,0.20)",  # cyan-tinted glass over the canvas
    "raised": "#1C6299",
    "hairline": "rgba(255,255,255,0.10)",
    "grid": "rgba(255,255,255,0.08)",
    "zeroline": "rgba(255,255,255,0.15)",
    "text": "#FFFFFF",
    "text_secondary": "#AFC6DD",
    "text_muted": "#7C97B4",
    "primary": "#4FC3E8",
    "positive": "#34E0A1",
    "negative": "#F46A6A",
    "warning": "#F5B13D",
}

PIN_COLORS = ["#A78BFA", "#2DD4BF", "#F472B6", "#FB923C"]

COLORWAY = ["#4FC3E8", "#34E0A1", "#F5B13D", "#A78BFA", "#2DD4BF", "#F472B6"]

FONT_SANS = "'IBM Plex Sans', sans-serif"
FONT_MONO = "'IBM Plex Mono', monospace"

# ---------------------------------------------------------------------------
# Plotly template — register once at import time
# ---------------------------------------------------------------------------
_TEMPLATE_LAYOUT = dict(
    paper_bgcolor=COLORS["canvas"],
    plot_bgcolor=COLORS["canvas"],
    font=dict(family="IBM Plex Mono, monospace", size=12, color=COLORS["text_secondary"]),
    margin=dict(t=40, b=40, l=50, r=20),
    xaxis=dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["zeroline"]),
    yaxis=dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["zeroline"]),
    colorway=COLORWAY,
)
pio.templates["alpha"] = go.layout.Template(layout=_TEMPLATE_LAYOUT)


def base_layout(**overrides) -> dict:
    graphite = st.session_state.get("_page_theme") == "graphite"
    layout = dict(
        template="graphite" if graphite else "alpha",
        height=300 if graphite else 400,
        margin=dict(t=28, b=32, l=48, r=12) if graphite else dict(t=40, b=40, l=50, r=20),
    )
    if graphite:
        # The Streamlit frontend fills unset backgrounds and font with the
        # config.toml colours, and they win over the template. Set them here.
        layout.update(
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
# Theme injection — call at top of every page
# ---------------------------------------------------------------------------
_THEME_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}
.mono {
    font-family: 'IBM Plex Mono', monospace;
    font-variant-numeric: tabular-nums;
}
</style>
"""


# Force the app background to the navy canvas via CSS. config.toml's
# backgroundColor is unreliable (needs a full restart and can be missed), so we
# set it deterministically here instead of depending on the base theme.
_APP_BG_CSS = (
    "<style>"
    f'.stApp, [data-testid="stAppViewContainer"] {{ background-color: {COLORS["canvas"]}; }}'
    '[data-testid="stHeader"] { background-color: transparent; }'
    "</style>"
)


def inject_theme():
    st.session_state["_page_theme"] = "navy"
    st.markdown(_THEME_CSS, unsafe_allow_html=True)
    st.markdown(_APP_BG_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Ledger — light design system. Only page 4 (Backtest Results) uses it for
# now. The other pages keep COLORS and the "alpha" template until the
# redesign is approved for them.
# ---------------------------------------------------------------------------
LEDGER = {
    "canvas": "#F4F4F1",
    "surface": "#FFFFFF",
    "hairline": "#DEDFDB",
    "grid": "#ECEDEA",
    "text": "#121417",
    "text_secondary": "#5A606B",
    "primary": "#1F3FBF",
    "benchmark": "#C2600E",
    "positive": "#0B6E4F",
    "negative": "#B4232C",
    "warning": "#8A5A00",
    "neutral": "#9AA0AB",
}

LEDGER_SANS = "'Instrument Sans', sans-serif"
LEDGER_MONO = "'DM Mono', monospace"

pio.templates["ledger"] = go.layout.Template(layout=dict(
    paper_bgcolor=LEDGER["surface"],
    plot_bgcolor=LEDGER["surface"],
    font=dict(family="DM Mono, monospace", size=11, color=LEDGER["text_secondary"]),
    title=dict(font=dict(family="Instrument Sans, sans-serif", size=15, color=LEDGER["text"])),
    margin=dict(t=40, b=40, l=56, r=16),
    xaxis=dict(gridcolor=LEDGER["grid"], zerolinecolor=LEDGER["hairline"], linecolor=LEDGER["hairline"]),
    yaxis=dict(gridcolor=LEDGER["grid"], zerolinecolor=LEDGER["hairline"], linecolor=LEDGER["hairline"]),
    colorway=[LEDGER["primary"], LEDGER["benchmark"], "#5B2A86", "#0B6E4F", "#8A5A00", "#3B4048"],
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=LEDGER["text"])),
    hoverlabel=dict(bgcolor=LEDGER["surface"], bordercolor=LEDGER["hairline"],
                    font=dict(family="DM Mono, monospace", color=LEDGER["text"])),
))

# The app runs on Streamlit's dark base theme. These rules make the main area
# light and leave the sidebar dark. Inline styles in page HTML still win.
# Containers created with a key that starts with "ledger-card" become cards.
_LEDGER_CSS = f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{ background-color: {LEDGER["canvas"]}; }}
[data-testid="stHeader"] {{ background-color: transparent; }}
[data-testid="stMain"] {{ color: {LEDGER["text"]}; font-family: {LEDGER_SANS}; }}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] :is(p, li, h1, h2, h3, h4, strong, em, td, th),
[data-testid="stMain"] [data-testid="stHeading"] :is(h1, h2, h3, h4),
[data-testid="stMain"] [data-testid="stWidgetLabel"] p,
[data-testid="stMain"] [data-testid="stAlertContainer"] p,
[data-testid="stMain"] [data-testid="stExpander"] summary p {{ color: {LEDGER["text"]}; font-family: {LEDGER_SANS}; }}
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {{ color: {LEDGER["text_secondary"]}; }}
[data-testid="stMain"] [data-testid="stExpander"] details {{ background: {LEDGER["surface"]}; border: 1px solid {LEDGER["hairline"]}; border-radius: 4px; }}
[data-testid="stMain"] [data-testid="stExpander"] summary svg {{ fill: {LEDGER["text"]}; color: {LEDGER["text"]}; }}
[data-testid="stMain"] hr {{ border-color: {LEDGER["hairline"]}; }}
[data-testid="stMain"] [data-baseweb="tab-list"] button p {{ color: {LEDGER["text_secondary"]}; font-size: 14px; }}
[data-testid="stMain"] [data-baseweb="tab-list"] button[aria-selected="true"] p {{ color: {LEDGER["text"]}; font-weight: 600; }}
[data-testid="stMain"] [data-baseweb="tab-highlight"] {{ background-color: {LEDGER["text"]}; }}
[data-testid="stMain"] [data-baseweb="tab-border"] {{ background-color: {LEDGER["hairline"]}; }}
[data-testid="stMain"] [data-testid="stBaseButton-segmented_control"] {{
    background: {LEDGER["surface"]}; border-color: {LEDGER["hairline"]}; color: {LEDGER["text_secondary"]};
}}
[data-testid="stMain"] [data-testid="stBaseButton-segmented_controlActive"] {{
    background: #EEF1FC; border-color: {LEDGER["primary"]}; color: {LEDGER["primary"]};
}}
[data-testid="stMain"] [data-testid^="stBaseButton-segmented_control"] p {{ color: inherit; }}
[data-testid="stMain"] [data-baseweb="input"],
[data-testid="stMain"] [data-baseweb="base-input"],
[data-testid="stMain"] [data-baseweb="select"] > div,
[data-testid="stMain"] [data-testid="stNumberInputContainer"] {{
    background: {LEDGER["surface"]}; border-color: {LEDGER["hairline"]};
}}
[data-testid="stMain"] [data-baseweb="input"] input,
[data-testid="stMain"] [data-baseweb="select"] div,
[data-testid="stMain"] [data-baseweb="select"] input {{ color: {LEDGER["text"]}; }}
[data-testid="stMain"] [data-baseweb="select"] svg {{ color: {LEDGER["text_secondary"]}; fill: {LEDGER["text_secondary"]}; }}
[data-testid="stMain"] :is([data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"]) {{
    background: {LEDGER["surface"]}; color: {LEDGER["text"]}; border-color: {LEDGER["hairline"]};
}}
[data-testid="stMain"] [data-testid="stTable"] > div {{ background: {LEDGER["surface"]}; border-color: {LEDGER["hairline"]}; }}
[data-testid="stMain"] [data-testid="stTableStyledTable"] {{ color: {LEDGER["text"]}; font-family: {LEDGER_MONO}; }}
[data-testid="stMain"] [data-testid="stTableStyledTable"] :is(th, td) {{ border-color: {LEDGER["hairline"]}; }}
[data-testid="stMain"] [data-testid="stTableStyledTable"] th,
[data-testid="stMain"] [data-testid="stTableStyledTable"] th [data-testid="stMarkdownContainer"] {{
    color: {LEDGER["text_secondary"]}; font-family: {LEDGER_SANS};
}}
[data-testid="stHeader"] [data-testid="stToolbar"],
[data-testid="stHeader"] [data-testid="stToolbar"] * {{ color: {LEDGER["text_secondary"]}; }}
[data-testid="stMain"] [class*="st-key-ledger-card"] {{
    background: {LEDGER["surface"]}; border: 1px solid {LEDGER["hairline"]};
    border-radius: 4px; padding: 20px 22px;
}}
.mono {{ font-family: {LEDGER_MONO}; font-variant-numeric: tabular-nums; }}
</style>
"""


def inject_ledger_theme():
    st.session_state["_page_theme"] = "ledger"
    st.markdown(_LEDGER_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Graphite — dark design system (docs/specs/graphite-ui.md). It is the new
# design. Pages move to it one ticket at a time. Until a page moves, it keeps
# its current theme.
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
    st.session_state["_page_theme"] = "graphite"
    st.markdown(_GRAPHITE_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page theme for the shared components. Each inject function above sets the
# flag "_page_theme" in the session. A page calls its inject function at the
# top of every run, so the flag is correct for the rest of that run. The shared
# components read their colours from palette() at call time. Thus the same
# component draws navy on a navy page and Graphite on a Graphite page.
# ---------------------------------------------------------------------------
GRAPHITE_AS_COLORS = {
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
    """Return the colours (keys of COLORS) for the theme of the current page."""
    if st.session_state.get("_page_theme") == "graphite":
        return GRAPHITE_AS_COLORS
    return COLORS
