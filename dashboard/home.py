# dashboard/home.py
"""Home page — header, Start here and Last run panels."""

import streamlit as st
from components.theme import inject_graphite_theme, GRAPHITE, FONT_MONO, FONT_SANS
from core.diagnostics import drawdown_series

inject_graphite_theme()

df = st.session_state.df

G = GRAPHITE

# --- Header row: code + title + dataset chips ---
header_left, header_right = st.columns([2, 1], vertical_alignment="center")
with header_left:
    st.markdown(
        f'<p style="font-family:{FONT_MONO};font-size:16px;font-weight:600;'
        f'color:{G["text"]};margin:0;"><span style="color:{G["accent"]};">HOME</span>'
        f'&nbsp;&nbsp;Alpha Strategy Dashboard</p>'
        f'<p style="font-family:{FONT_SANS};font-size:12px;color:{G["text_secondary"]};'
        f'margin:2px 0 16px;">RMBI3110 &middot; Walk-forward backtester</p>',
        unsafe_allow_html=True,
    )

with header_right:
    n_stocks = f"{df['permno'].nunique():,}"
    n_months = f"{df['ym'].nunique()}"
    date_range = f"{df['ym'].min()} &rarr; {df['ym'].max()}"
    chip_style = (
        f"background:{G['panel']};border:1px solid {G['line']};border-radius:2px;"
        f"padding:3px 8px;white-space:nowrap;"
    )
    label_s = (
        f"font-family:{FONT_SANS};font-size:11px;font-weight:500;"
        f"text-transform:uppercase;letter-spacing:.05em;color:{G['text_secondary']};"
    )
    value_s = (
        f"font-family:{FONT_MONO};font-size:12px;font-weight:500;"
        f"color:{G['text']};font-variant-numeric:tabular-nums;margin-left:6px;"
    )
    st.markdown(
        f'<div style="display:flex;gap:6px;justify-content:flex-end;flex-wrap:wrap;margin-bottom:16px;">'
        f'<div style="{chip_style}"><span style="{label_s}">Stocks</span><span style="{value_s}">{n_stocks}</span></div>'
        f'<div style="{chip_style}"><span style="{label_s}">Months</span><span style="{value_s}">{n_months}</span></div>'
        f'<div style="{chip_style}"><span style="{label_s}">Range</span><span style="{value_s}">{date_range}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

# --- Two-column body ---
col_left, col_right = st.columns([1.55, 1])

with col_left, st.container(key="gr-panel-start"):
    st.markdown(
        f'<p style="font-family:{FONT_MONO};font-size:11px;font-weight:600;'
        f'text-transform:uppercase;letter-spacing:.06em;color:{G["accent"]};'
        f'margin:0 0 6px;">Start here</p>'
        f'<p style="font-family:{FONT_SANS};font-size:15px;font-weight:600;'
        f'color:{G["text"]};margin:0 0 4px;">Explore your data, then build a model</p>'
        f'<p style="font-family:{FONT_SANS};font-size:13px;color:{G["text_secondary"]};'
        f'margin:0 0 20px;line-height:1.5;">'
        f'<span class="mono">{n_stocks}</span> stocks across <span class="mono">{n_months}</span> months are loaded and clean. '
        f'Jump into the Data Explorer or skip ahead to the Alpha Model Lab.</p>',
        unsafe_allow_html=True,
    )
    btn_l, btn_r, _ = st.columns([1, 1, 2])
    with btn_l:
        if st.button("Explore data →", type="primary"):
            st.switch_page("views/1_Data_Explorer.py")
    with btn_r:
        if st.button("Build a model"):
            st.switch_page("views/3_Alpha_Model_Lab.py")

with col_right, st.container(key="gr-panel-run"):
    result = st.session_state.get("backtest_result")
    params = st.session_state.get("backtest_params")
    if result is not None:
        rets = result["monthly_returns"]
        cum = (1 + rets).cumprod()
        final_wealth = cum.iloc[-1] * 10000
        total_ret = cum.iloc[-1] - 1
        sr = rets.mean() / rets.std() * (12 ** 0.5) if rets.std() > 0 else 0
        mdd = drawdown_series(rets).min()

        model_name = params.get("model_name", "—") if params else "—"

        chip_html = (
            f'<span style="background:{G["raised"]};border:1px solid {G["line"]};color:{G["accent"]};'
            f'font-family:{FONT_MONO};font-size:11px;font-weight:600;padding:1px 6px;'
            f'border-radius:2px;">{model_name}</span>'
        )

        st.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin:0 0 6px;">'
            f'<span style="font-family:{FONT_MONO};font-size:11px;font-weight:600;text-transform:uppercase;'
            f'letter-spacing:.06em;color:{G["text_secondary"]};">Last run</span>'
            f'{chip_html}'
            f'</div>'
            f'<p style="font-family:{FONT_MONO};font-variant-numeric:tabular-nums;font-size:22px;font-weight:500;'
            f'color:{G["text"]};margin:0;">${final_wealth:,.0f}</p>'
            f'<p style="font-family:{FONT_MONO};font-variant-numeric:tabular-nums;font-size:12px;'
            f'color:{G["positive"] if total_ret >= 0 else G["negative"]};'
            f'margin:2px 0 8px;">{total_ret:+.0%}</p>'
            f'<div style="display:flex;gap:16px;">'
            f'<span style="font-family:{FONT_SANS};font-size:12px;color:{G["text_secondary"]};">'
            f'Sharpe <span class="mono" style="color:{G["text"]};font-weight:500;">{sr:.2f}</span>'
            f' <span style="font-size:11px;color:{G["text_muted"]};">raw returns, no RF</span></span>'
            f'<span style="font-family:{FONT_SANS};font-size:12px;color:{G["text_secondary"]};">'
            f'MDD <span class="mono" style="color:{G["negative"]};font-weight:500;">{mdd:.1%}</span></span>'
            f'</div><div style="height:16px;"></div>',
            unsafe_allow_html=True,
        )
        if st.button("View full results →"):
            st.switch_page("views/4_Backtest_Results.py")
    else:
        st.markdown(
            f'<p style="font-family:{FONT_MONO};font-size:11px;font-weight:600;text-transform:uppercase;'
            f'letter-spacing:.06em;color:{G["text_secondary"]};margin:0 0 6px;">Last run</p>'
            f'<p style="font-family:{FONT_SANS};font-size:13px;color:{G["text_muted"]};'
            f'margin:0 0 16px;">No backtest run yet. Build a model to see results here.</p>',
            unsafe_allow_html=True,
        )
