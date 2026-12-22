# dashboard/views/6_Monitoring.py
"""Page 6: Monitoring & OOD Detection — alert-first layout."""

import streamlit as st
import pandas as pd
import numpy as np
from core.backtest import index_members
from core.diagnostics import (
    feature_drift, recent_training_window, latest_month_staleness,
    alpha_decay, signal_staleness, compute_ic_stats,
)
from core.risk import factor_exposure
from components.charts import traffic_light_dashboard, bar_chart
from components.theory import theory_section
from components.metrics import metric_card, metric_card_row, banner
from components.interpretations import (
    render_interpretation, interpret_ks_shift, interpret_alpha_decay,
)
from components.workflow import render_empty_state
from components.theme import inject_graphite_theme, palette, GRAPHITE, base_layout, FONT_MONO, FONT_SANS
import plotly.graph_objects as go

st.set_page_config(page_title="Monitoring", layout="wide")
inject_graphite_theme()
C = palette()

# --- Header ---
st.markdown(
    f'<div style="display:flex;align-items:baseline;gap:10px;margin:0 0 6px 0;">'
    f'<span style="font-family:{FONT_MONO};font-size:12px;font-weight:600;color:{C["canvas"]};'
    f'background:{GRAPHITE["accent"]};padding:1px 6px;border-radius:2px;">MON</span>'
    f'<span style="font-family:{FONT_SANS};font-size:16px;font-weight:600;color:{C["text"]};">'
    f'Monitoring & OOD Detection</span></div>',
    unsafe_allow_html=True,
)

if render_empty_state("monitor"):
    st.stop()

pinned = st.session_state.get("pinned_configs", [])

# --- Config selector ---
config_options = ["Current Run"]
config_map = {"Current Run": {
    "result": st.session_state.get("backtest_result"),
    "predictions": st.session_state.get("backtest_predictions"),
    "params": st.session_state.get("backtest_params"),
}}
for p in pinned:
    config_options.append(p["label"])
    config_map[p["label"]] = p

active_label = "Current Run"
if len(config_options) > 1:
    with st.container(key="gr-panel-controls"):
        col_cfg, _ = st.columns([1, 3])
        with col_cfg:
            active_label = st.selectbox("View config", config_options)
active = config_map[active_label]

result = active["result"]
predictions = active.get("predictions")
params = active.get("params")
df = st.session_state.get("df")
ff5 = st.session_state.get("ff5_factors")

if predictions is None:
    st.info(
        "This pinned configuration has no stored predictions, so monitoring "
        "diagnostics are unavailable. Re-run and re-pin it to enable them."
    )
    st.stop()

# --- Precompute alert data ---
months = sorted(predictions.keys())
features = params.get("features", [])
available_features = [f for f in features if f in df.columns]

# Drift baseline = the model's most recent training window (what it actually
# learned from), not the earliest pre-OOS history. Otherwise a rolling model is
# compared against data far older than anything it trained on, overstating drift.
# The model never sees a stock before it joined the index, so drift does not either.
member_df = index_members(df)
_oos_start = params.get("oos_start")
_baseline_months = (
    recent_training_window(
        member_df["ym"].unique(), _oos_start, params.get("retrain_freq", 12),
        params.get("window_type", "expanding"), params.get("rolling_window"),
        months[-1],
    )
    if _oos_start is not None and months else None
)
drift_train_data = (
    member_df[member_df["ym"].isin(_baseline_months)] if _baseline_months
    else (member_df[member_df["ym"] < months[0]] if months else member_df.iloc[0:0])
)

ic = result["ic"]
rolling_6m_ic = ic.rolling(6, min_periods=3).mean()
latest_rolling_ic = rolling_6m_ic.iloc[-1] if len(rolling_6m_ic) > 0 else 0
latest_monthly_ic = ic.iloc[-1] if len(ic) > 0 else 0

# A cash month (regime filter off, or too few names) trades nothing by design,
# so its zero turnover is not a stale signal. Leave those months out.
_cash = result.get("cash", pd.Series(dtype=bool)).reindex(result["turnover"].index, fill_value=False)
stale_df = signal_staleness(result["turnover"][~_cash], threshold=0.10, consecutive=3)
stale_active = stale_df["stale"].iloc[-1] if len(stale_df) > 0 else False

pct_flagged = 0
n_flagged = 0
n_total = 0
ks_results = None
if len(months) >= 2 and available_features:
    last_month = months[-1]
    train_data = drift_train_data
    current_data = member_df[member_df["ym"] == last_month]
    drift = feature_drift(train_data, current_data, available_features)
    if not drift.empty:
        ks_results = drift
        n_flagged = int(ks_results["flag"].sum())
        n_total = len(ks_results)
        pct_flagged = n_flagged / n_total if n_total > 0 else 0

decay = alpha_decay(predictions, horizons=list(range(1, 13)))
ic1 = decay.iloc[0] if len(decay) > 0 else 0
half_life = None
for h, ic_h in decay.items():
    if ic_h < ic1 / 2:
        half_life = h
        break

alerts = {
    "IC Decay": {
        "status": "red" if latest_rolling_ic < 0.02 else "green",
        "value": f"6m IC: {latest_rolling_ic:.3f}",
    },
    "IC Collapse": {
        "status": "red" if latest_monthly_ic < -0.03 else "green",
        "value": f"Latest: {latest_monthly_ic:.3f}",
    },
    "OOD Shift": {
        "status": "red" if pct_flagged > 0.20 else "amber" if pct_flagged > 0.10 else "green",
        "value": f"{pct_flagged:.0%} flagged",
    },
    "Stale Signal": {
        "status": "red" if stale_active else "green",
        "value": "Stale" if stale_active else "Active",
    },
}

if ff5 is not None:
    # A long-only book has a market beta near 1 by design, so Mkt-RF would
    # always be red. For long-only, watch the style tilts only; the Portfolio
    # page still shows Mkt-RF. A long-short book is market-neutral by design,
    # so a market beta is a real risk. For long-short, keep Mkt-RF.
    exp = factor_exposure(result["monthly_returns"], ff5)
    long_only = params.get("strategy_type", "long_only") == "long_only"
    if long_only:
        exp = exp.drop("Mkt-RF", errors="ignore")
    max_drift = exp.abs().max() if len(exp) > 0 else 0
    alerts["Factor Drift"] = {
        "status": "red" if max_drift > 0.10 else "green",
        "value": f"Max {'style ' if long_only else ''}|β|: {max_drift:.3f}",
    }

n_red = sum(1 for a in alerts.values() if a["status"] == "red")
n_amber = sum(1 for a in alerts.values() if a["status"] == "amber")

# --- Hero status banner ---
if n_red >= 2:
    hero_accent = C["negative"]
    hero_label = "Retrain now"
    hero_icon = "&#10005;"
elif n_red >= 1 or n_amber >= 2:
    hero_accent = C["warning"]
    hero_label = "Watch"
    hero_icon = "!"
else:
    hero_accent = C["positive"]
    hero_label = "Healthy"
    hero_icon = "&#10003;"

from components.metrics import _hex_to_rgb
hero_bg = f"rgba({_hex_to_rgb(hero_accent)},0.08)"
hero_border = f"rgba({_hex_to_rgb(hero_accent)},0.22)"

hl_str = f"t½ {half_life}m" if half_life else "no decay"
summary_parts = [f"drift KS {pct_flagged:.2f}", hl_str]
if stale_active:
    summary_parts.append("stale signal")
summary_mono = " · ".join(summary_parts)

st.markdown(
    f'<div style="background:{hero_bg};border:1px solid {hero_border};border-radius:2px;'
    f'padding:8px 12px;display:flex;align-items:center;gap:10px;margin-bottom:6px;">'
    f'<span style="display:inline-flex;align-items:center;justify-content:center;'
    f'width:22px;height:22px;border-radius:2px;background:rgba({_hex_to_rgb(hero_accent)},0.14);'
    f'color:{hero_accent};font-size:13px;font-weight:700;flex-shrink:0;">{hero_icon}</span>'
    f'<div>'
    f'<span style="font-family:{FONT_MONO};font-size:13px;font-weight:600;color:{hero_accent};">'
    f'{hero_label}</span>'
    f'<span style="font-family:{FONT_MONO};font-size:12px;color:{C["text_secondary"]};'
    f'font-variant-numeric:tabular-nums;margin-left:12px;">{summary_mono}</span>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True,
)

@st.dialog("What to do when monitoring flags “Retrain now”")
def _retrain_guide(active_alerts):
    reds = [name for name, a in active_alerts.items() if a["status"] == "red"]
    if reds:
        st.markdown("**Red right now:** " + ", ".join(reds))
    st.markdown(
        """
This appears when **2 or more alerts are red** — the model looks stale or
out-of-distribution, so its predictions are less trustworthy than usual. What to do:

**1. Find out which alert fired** — use the tabs below:
- **Drift (KS):** which features shifted (usually momentum / interaction features).
- **Alpha decay:** how fast the signal fades (the half-life).
- **Signal staleness:** turnover collapsing — the model has stopped changing its bets.

**2. Retrain on recent data.** Go to the **Alpha Model Lab** and re-run. To keep the
model fresher, shorten the *retrain frequency*, shrink the *rolling window*, or move
the *OOS start* closer to today so training tracks the current regime.

**3. If drift is the trigger.** Retraining rolls the training window forward so today's
data is in-distribution again. For fat-tailed momentum features you can also try the
winsorized (`_w`) feature variants — but winsorizing tames tails, it does **not** remove
a genuine regime shift.

**4. De-risk until it clears.** When operating out-of-distribution, lower K / position
sizes or lean on the regime filter — the signal is noisier than the backtest implies.

**Caveat:** on a short panel (e.g. Oslo's ~37 months) high drift can reflect limited
history and volatile momentum rather than a broken model. Confirm it persists across
several months before over-reacting.
        """
    )
    if st.button("Go to Alpha Model Lab →", type="primary", width="stretch"):
        st.switch_page("views/3_Alpha_Model_Lab.py")


if n_red >= 2:
    if st.button("What to do →", type="primary"):
        _retrain_guide(alerts)

theory_section("Distribution Shift", "distribution_shift")
theory_section("Alpha Decay and Retraining", "alpha_decay")

# --- Tabs ---
tab_drift, tab_decay, tab_stale = st.tabs(["Drift (KS)", "Alpha decay", "Signal staleness"])

# =========================================================================
# DRIFT TAB
# =========================================================================
with tab_drift:
    st.subheader("KS Test — Distribution Shift Detection")
    if _baseline_months:
        st.caption(
            f"Baseline = the model's most recent training window "
            f"({_baseline_months[0]} → {_baseline_months[-1]}, {len(_baseline_months)} months), "
            "compared against the latest month."
        )
    if ks_results is not None:
        metric_card_row([
            {"label": "Features Flagged", "value": f"{n_flagged}/{n_total} ({pct_flagged:.0%})",
             "accent": C["negative"] if pct_flagged > 0.20 else C["positive"], "variant": "bar"},
        ])
        render_interpretation(interpret_ks_shift(pct_flagged, n_flagged, n_total))
        st.dataframe(ks_results.head(20), width="stretch")

        # Real drift vs stale data: are the flagged features un-refreshed this month?
        if _baseline_months:
            flagged = ks_results.loc[ks_results["flag"], "feature"].tolist()
            stale = latest_month_staleness(member_df, _baseline_months, last_month, flagged)
            if stale["n_features"] > 0 and stale["n_newly_stale"] > 0:
                frac = stale["fraction"]
                tail = (
                    "Most of the flagged drift looks like a data artifact — verify "
                    "fundamentals have updated before treating it as a real shift or "
                    "retraining." if frac >= 0.5 else
                    "A minority looks like stale data; the rest appears to be a genuine shift."
                )
                banner(
                    "warning" if frac >= 0.5 else "info",
                    f'Data-freshness check — <span class="mono">{stale["n_newly_stale"]}/'
                    f'{stale["n_features"]}</span> flagged features are stale this month',
                    "These features collapsed to missing/zero in the latest month versus "
                    "training (common with thin free fundamentals), so their KS drift is "
                    "likely un-refreshed data, not the market moving. " + tail,
                )
            elif stale["n_features"] > 0:
                banner(
                    "success",
                    "Data-freshness check — flagged features are well-populated this month",
                    "The flagged features are no sparser than in training, so this drift "
                    "looks like a genuine distribution shift rather than a data artifact.",
                )

        if len(months) > 3 and available_features:
            train_data = drift_train_data
            ks_over_time = {}
            sample_months = months[::max(1, len(months) // 12)]
            for m in sample_months:
                month_data = member_df[member_df["ym"] == m]
                ks_m = feature_drift(train_data, month_data, available_features)
                if not ks_m.empty:
                    ks_over_time[m] = ks_m.set_index("feature")["D"]
            if ks_over_time:
                ks_df = pd.DataFrame(ks_over_time).T
                fig = go.Figure(data=go.Heatmap(
                    z=ks_df.values, x=ks_df.columns[:30], y=ks_df.index,
                    colorscale=[
                        [0, C["canvas"]], [0.33, C["primary"]],
                        [0.66, C["warning"]], [1, C["negative"]],
                    ],
                    zmin=0, zmax=0.3,
                ))
                fig.update_layout(**base_layout(
                    title="KS D-Statistic Over Time (top 30 features)",
                    height=300,
                ))
                st.plotly_chart(fig, width="stretch", theme=None)
    else:
        st.info(
            "Not enough overlapping feature data between the training window "
            "and the current month to compute distribution drift. This happens "
            "when the pre-out-of-sample window is empty or its features have no "
            "history yet."
        )

# =========================================================================
# ALPHA DECAY TAB
# =========================================================================
with tab_decay:
    st.subheader("Alpha Decay Curve")
    if not decay.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=decay.index, y=decay.values, mode="lines+markers",
            line=dict(color=C["primary"], width=2),
            marker=dict(size=8),
        ))
        if half_life:
            fig.add_vline(x=half_life, line_dash="dash", line_color=C["warning"],
                          annotation_text=f"t½ = {half_life}m",
                          annotation_font=dict(family="IBM Plex Mono", color=C["warning"]))
        fig.add_hline(y=0, line_dash="dot", line_color=C["text_muted"])
        fig.update_layout(**base_layout(
            title="IC at Forward Horizons", xaxis_title="Horizon (months)",
            yaxis_title="IC", height=300,
        ))
        st.plotly_chart(fig, width="stretch", theme=None)

        render_interpretation(interpret_alpha_decay(half_life, ic1))

# =========================================================================
# SIGNAL STALENESS TAB
# =========================================================================
with tab_stale:
    st.subheader("Signal Staleness")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=stale_df.index, y=stale_df["turnover"].values,
        marker_color=[C["negative"] if s else C["primary"] for s in stale_df["stale"]],
        name="Turnover",
    ))
    fig.add_hline(y=0.10, line_dash="dash", line_color=C["warning"],
                  annotation_text="Stale threshold (10%)")
    fig.update_layout(**base_layout(
        title="Monthly Turnover (red = stale signal)",
        yaxis_tickformat=".0%", height=260,
    ))
    st.plotly_chart(fig, width="stretch", theme=None)
