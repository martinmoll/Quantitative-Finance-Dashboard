# dashboard/pages/1_Data_Explorer.py
"""Page 1: Data Explorer — understand the dataset before modeling."""

import streamlit as st
import pandas as pd
import numpy as np
from components.charts import correlation_heatmap, bar_chart
from components.theory import theory_section
from components.workflow import render_next_steps
from components.theme import inject_graphite_theme, GRAPHITE, FONT_MONO
from components.metrics import metric_card_row
import plotly.graph_objects as go

st.set_page_config(page_title="Data Explorer", layout="wide")
inject_graphite_theme()

G = GRAPHITE


def _plot(fig):
    """Plot with the Graphite template.

    Even with theme=None, the Streamlit frontend writes the config.toml colors
    into the layout's backgrounds and font when the figure leaves them unset.
    Those win over the template, so they are set here explicitly.
    """
    fig.update_layout(
        paper_bgcolor=G["panel"], plot_bgcolor=G["panel"],
        font=dict(family="IBM Plex Mono, monospace", size=11, color=G["text_secondary"]),
    )
    st.plotly_chart(fig, use_container_width=True, theme=None)


st.markdown(
    f'<p style="margin:0;font-size:15px;color:{G["text"]};">'
    f'<span style="font-family:{FONT_MONO};color:{G["accent"]};">DATA</span> '
    f'<span style="font-weight:600;">Data Explorer</span></p>'
    f'<p style="margin:0 0 6px;font-size:12px;color:{G["text_secondary"]};">'
    f'Understand the dataset before modeling.</p>',
    unsafe_allow_html=True,
)

df = st.session_state.get("df")
if df is None:
    st.error("Dataset not loaded. Return to the home page.")
    st.stop()

theory_section("Cross-Sectional Standardization", "cross_sectional_standardization")

# --- Summary Statistics ---
st.subheader("Dataset Summary")
xs_cols = [c for c in df.columns if c.endswith("_xs") and c != "y_xs"]
metric_card_row([
    {"label": "Stocks", "value": f"{df['permno'].nunique():,}", "accent": G["info"], "variant": "bar"},
    {"label": "Months", "value": f"{df['ym'].nunique()}", "accent": G["info"], "variant": "bar"},
    {"label": "Date Range", "value": f"{df['ym'].min()} to {df['ym'].max()}", "accent": G["info"], "variant": "bar"},
    {"label": "Features", "value": f"{len(xs_cols)}", "accent": G["info"], "variant": "bar"},
])

# --- Universe Size Over Time ---
st.subheader("Universe Size Over Time")
universe = df.groupby("ym")["permno"].nunique().sort_index()
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=universe.index, y=universe.values, mode="lines",
    line=dict(color=G["info"], width=2),
))
fig.update_layout(
    template="graphite", height=230, margin=dict(t=20, b=30),
    yaxis_title="Number of Stocks",
)
_plot(fig)

# --- Feature Distribution Viewer ---
st.subheader("Feature Distribution")
dist_col1, dist_col2 = st.columns([1, 3])

with dist_col1:
    selected_feature = st.selectbox("Feature", xs_cols)
    months = sorted(df["ym"].unique())
    selected_month = st.selectbox("Month", months, index=len(months) - 1)

with dist_col2:
    month_data = df[df["ym"] == selected_month][selected_feature].dropna()
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=month_data.values, nbinsx=50, name="Distribution",
        marker_color=G["info"], opacity=0.7,
    ))
    fig.update_layout(
        title=f"{selected_feature} — {selected_month} (n={len(month_data)})",
        template="graphite", height=260, margin=dict(t=40, b=30),
    )
    _plot(fig)

# --- Correlation Heatmap ---
st.subheader("Feature Correlations (Spearman)")
n_features = st.slider("Number of features", min_value=5, max_value=40, value=20)

top_features = xs_cols[:n_features]
sample_month = df["ym"].max()
corr_data = df[df["ym"] == sample_month][top_features].dropna()
if len(corr_data) > 10:
    corr_matrix = corr_data.corr(method="spearman")
    fig = correlation_heatmap(corr_matrix)
    fig.update_xaxes(automargin=True)  # the feature names are clipped otherwise
    fig.update_yaxes(automargin=True)
    _plot(fig)

# --- Missing Data Summary ---
st.subheader("Missing Data Summary")
missing_pct = df[xs_cols].isnull().mean().sort_values(ascending=False)
missing_nonzero = missing_pct[missing_pct > 0]
if len(missing_nonzero) > 0:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=missing_nonzero.index[:30], y=missing_nonzero.values[:30] * 100,
        marker_color=G["warning"],
    ))
    fig.update_layout(
        title="% Missing by Feature (top 30)",
        yaxis_title="% Missing", template="graphite",
        height=260, margin=dict(t=40, b=80),
    )
    _plot(fig)
else:
    st.success("No missing data in feature columns.")

render_next_steps("explore")
