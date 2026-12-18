"""Graphite shell: page registry, status bar, key row and command line.

app.py draws the shell on every page (docs/specs/graphite-ui.md, section 4).
"""

from __future__ import annotations

import streamlit as st

from components.theme import GRAPHITE, FONT_MONO
from components.workflow import STAGES

PAGES = [
    {"key": None, "code": "HOME", "title": "Home", "path": "home.py"},
    {"key": "0", "code": "PIPE", "title": "Data Pipeline", "path": "pages/0_Data_Pipeline.py"},
    {"key": "1", "code": "DATA", "title": "Data Explorer", "path": "pages/1_Data_Explorer.py"},
    {"key": "2", "code": "FACT", "title": "Factor Analysis", "path": "pages/2_Factor_Analysis.py"},
    {"key": "3", "code": "LAB", "title": "Alpha Model Lab", "path": "pages/3_Alpha_Model_Lab.py"},
    {"key": "4", "code": "BT", "title": "Backtest Results", "path": "pages/4_Backtest_Results.py"},
    {"key": "5", "code": "PORT", "title": "Portfolio Construction", "path": "pages/5_Portfolio_Construction.py"},
    {"key": "6", "code": "MON", "title": "Monitoring", "path": "pages/6_Monitoring.py"},
    {"key": "7", "code": "VAR", "title": "VaR & Tail Risk", "path": "pages/7_VaR_Tail_Risk.py"},
    {"key": "8", "code": "THRY", "title": "Theory & Methods", "path": "pages/8_Theory_Methods.py"},
    {"key": "9", "code": "RULE", "title": "Strategy Rules", "path": "pages/9_Strategy_Rules.py"},
]

G = GRAPHITE
# Every rule is scoped to the shell container, so the shell looks Graphite on
# pages that are still navy, and no rule leaks into a page. The stMain prefix
# gives each rule more specificity than the Graphite page CSS, which comes
# later in the page. Without it, the page fonts and fills win in the shell.
_S = '[data-testid="stMain"] .st-key-gr-shell'
_SHELL_CSS = f"""
<style>
{_S} {{
    background: {G["panel"]}; border: 1px solid {G["line"]}; border-radius: 2px;
    padding: 6px 8px; gap: 6px; margin-bottom: 8px;
}}
{_S} [data-testid="stVerticalBlock"] {{ gap: 4px; }}
{_S} [data-testid="stMarkdownContainer"] {{ margin-bottom: 0; }}
{_S} [data-testid="stMarkdownContainer"] p {{
    margin: 0; font-family: {FONT_MONO}; font-size: 12px; color: {G["text_secondary"]};
    font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}}
{_S} [data-testid="stPageLink"] a {{ padding: 0; background: none; }}
{_S} [data-testid="stPageLink"] p {{ color: {G["accent"]}; font-weight: 600; }}
{_S} .gr-fig {{ color: {G["text"]}; }}
{_S} [data-testid="stMarkdownContainer"] .gr-neg {{ color: {G["negative"]}; }}
{_S} [data-testid="stBaseButton-secondary"] {{
    background: {G["raised"]}; border: 1px solid {G["line"]}; border-radius: 2px;
    color: {G["text"]}; min-height: 28px; padding: 2px 6px;
}}
{_S} [data-testid="stBaseButton-secondary"]:hover {{ border-color: {G["accent"]}; color: {G["accent"]}; }}
{_S} [data-testid="stBaseButton-primary"] {{
    background: {G["accent"]}; border: 1px solid {G["accent"]}; border-radius: 2px;
    color: {G["canvas"]}; min-height: 28px; padding: 2px 6px;
}}
{_S} :is([data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-primary"]) p {{
    color: inherit; font-family: {FONT_MONO}; font-size: 12px; white-space: nowrap;
}}
{_S} button kbd {{ display: none; }}
{_S} [data-baseweb="input"],
{_S} [data-baseweb="base-input"],
{_S} [data-baseweb="select"] > div {{
    background: {G["canvas"]}; border-color: {G["line"]}; border-radius: 2px; min-height: 28px;
}}
{_S} [data-baseweb="input"] input,
{_S} [data-baseweb="select"] div,
{_S} [data-baseweb="select"] input {{
    color: {G["text"]}; font-family: {FONT_MONO}; font-size: 12px;
}}
{_S} input::placeholder {{ color: {G["text_muted"]}; }}
{_S} [data-baseweb="select"] svg {{ color: {G["text_secondary"]}; fill: {G["text_secondary"]}; }}
{_S} [data-testid="InputInstructions"] {{ display: none; }}
</style>
"""


def resolve_command(typed: str) -> dict | None:
    """Return the page entry for a typed code or key digit, or None."""
    code = typed.strip().upper()
    for page in PAGES:
        if code == page["code"] or (page["key"] is not None and code == page["key"]):
            return page
    return None


def _on_command() -> None:
    typed = st.session_state["gr-cmd"]
    st.session_state["gr-cmd"] = ""
    if not typed.strip():
        return
    page = resolve_command(typed)
    if page is None:
        st.session_state["_gr_cmd_error"] = f"UNKNOWN CODE: {typed}"
    else:
        # st.switch_page does not work in a callback. The main flow calls it.
        st.session_state["_gr_goto"] = page["path"]


def open_shell():
    """Draw the shell frame before the data loads.

    Returns the shell container and the four status-bar columns. The caller
    puts the dataset selector in column 1, then calls finish_shell().
    """
    # st.switch_page clears widget state, so the dataset selector forgets its
    # value on a page change. app.py keeps the choice in _region_choice, a
    # non-widget key, and the shell gives it back to the selector here.
    # Page 0 cannot set active_region after the selector exists. It stores
    # _pending_region instead, and the shell applies it here.
    if "_pending_region" in st.session_state:
        st.session_state["_region_choice"] = st.session_state.pop("_pending_region")
        st.session_state["active_region"] = st.session_state["_region_choice"]
    elif "active_region" not in st.session_state and "_region_choice" in st.session_state:
        st.session_state["active_region"] = st.session_state["_region_choice"]
    shell = st.container(key="gr-shell")
    shell.markdown(_SHELL_CSS, unsafe_allow_html=True)
    bar = shell.columns([3, 2, 3, 3], vertical_alignment="center")
    return shell, bar


def _stage_complete(path: str) -> bool:
    for stage in STAGES:
        if stage["page"] == path:
            return stage["complete_check"]()
    return False


def finish_shell(shell, bar, df, current_title: str) -> None:
    """Fill the status bar, draw the key row and command line, then navigate."""
    current = next(p for p in PAGES if p["title"] == current_title)

    # The app name is a link to Home (answer O2). st.page_link keeps the session.
    name_col, page_col = bar[0].columns([1, 2], vertical_alignment="center")
    name_col.page_link("home.py", label="RMBI ALPHA")
    page_col.markdown(
        f'<p><span class="gr-fig">{current["code"]}</span> {current["title"]}</p>',
        unsafe_allow_html=True,
    )

    n_stocks = f"{df['permno'].nunique():,}"
    n_months = f"{df['ym'].nunique()}"
    date_range = f"{df['ym'].min()} &rarr; {df['ym'].max()}"
    bar[2].markdown(
        f'<p><span class="gr-fig">{n_stocks}</span> STOCKS &middot; '
        f'<span class="gr-fig">{n_months}</span> MONTHS &middot; '
        f'<span class="gr-fig">{date_range}</span></p>',
        unsafe_allow_html=True,
    )

    result = st.session_state.get("backtest_result")
    params = st.session_state.get("backtest_params")
    if result is not None:
        rets = result["monthly_returns"]
        cum = (1 + rets).cumprod()
        sr = rets.mean() / rets.std() * (12 ** 0.5) if rets.std() > 0 else 0
        mdd = (cum / cum.cummax() - 1).min()
        model_name = params.get("model_name", "—") if params else "—"
        run_html = (
            f'<span class="gr-fig">{model_name}</span> &middot; '
            f'SR <span class="gr-fig">{sr:.2f}</span> &middot; '
            f'MDD <span class="gr-neg">{mdd:.1%}</span>'
        )
    else:
        run_html = "NO RUN"
    bar[3].markdown(f'<p style="text-align:right;">{run_html}</p>', unsafe_allow_html=True)

    keyed = [p for p in PAGES if p["key"] is not None]
    row = shell.columns([1] * len(keyed) + [2], vertical_alignment="center")
    for col, page in zip(row, keyed):
        mark = " ✓" if _stage_complete(page["path"]) else ""
        if col.button(
            f"{page['key']} {page['code']}{mark}",
            key=f"gr-key-{page['key']}",
            shortcut=f"alt+{page['key']}",
            type="primary" if page is current else "secondary",
            width="stretch",
        ):
            st.switch_page(page["path"])
    row[-1].text_input(
        "Command", label_visibility="collapsed", placeholder="CODE <GO>",
        key="gr-cmd", on_change=_on_command,
    )

    error = st.session_state.pop("_gr_cmd_error", None)
    if error:
        shell.markdown(f'<p class="gr-neg">{error}</p>', unsafe_allow_html=True)

    goto = st.session_state.pop("_gr_goto", None)
    if goto:
        st.switch_page(goto)


# Rows of the "Rules in force" rail: (label, function of backtest_params).
# Run settings only. No text from the gated Strategy Rules page (answer O4).
_RAIL_ROWS = [
    ("MODEL", lambda p: p.get("model_name")),
    ("FEATURES", lambda p: len(p["features"]) if p.get("features") is not None else None),
    ("WINDOW", lambda p: f'{p.get("window_type")} {p["rolling_window"]}m'
        if p.get("window_type") == "rolling" else p.get("window_type")),
    ("RETRAIN", lambda p: p.get("retrain_freq")),
    ("K / K SHORT", lambda p: f'{p.get("K")} / {p.get("K_short")}'),
    ("WEIGHTS", lambda p: p.get("construction_method")),
    ("VOL TILT", lambda p: p.get("vol_tilt")),
    ("REGIME LOOKBACK", lambda p: p.get("regime_lookback")),
    ("MAX IVOL", lambda p: p.get("max_ivol_xs")),
    ("MAX / SECTOR", lambda p: p.get("max_per_sector")),
    ("COST BPS", lambda p: p.get("cost_bps")),
]


def render_rules_rail(where) -> None:
    """Draw the "Rules in force" rail (pages 3, 4, 5) in the given container."""
    G = GRAPHITE
    params = st.session_state.get("backtest_params")
    head = (f'<p style="font-family:{FONT_MONO};font-size:11px;font-weight:600;'
            f'color:{G["accent"]};margin:0 0 6px;">RULES IN FORCE</p>')
    if not params:
        body = f'<p style="font-family:{FONT_MONO};font-size:12px;color:{G["text_secondary"]};margin:0;">NO RUN</p>'
    else:
        body = "".join(
            f'<div style="display:flex;justify-content:space-between;gap:8px;border-top:1px solid {G["line"]};'
            f'padding:3px 0;font-family:{FONT_MONO};font-size:12px;font-variant-numeric:tabular-nums;">'
            f'<span style="color:{G["text_secondary"]};">{label}</span>'
            f'<span style="color:{G["text"]};">{"—" if (v := get(params)) is None else v}</span></div>'
            for label, get in _RAIL_ROWS
        )
    with where.container(key="gr-panel-rail"):
        st.markdown(head + body, unsafe_allow_html=True)
