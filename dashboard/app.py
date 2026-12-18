# dashboard/app.py
"""Alpha Strategy Dashboard — multipage Streamlit app."""

import streamlit as st
from pathlib import Path
from core.data_loader import (
    load_dataset, compute_market_monthly, load_ff5_factors,
    available_datasets, region_for_label,
)
from core.portfolio import build_returns_history
from components.shell import PAGES, open_shell, finish_shell

st.set_page_config(
    page_title="Alpha Strategy Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

pg = st.navigation(
    [st.Page(p["path"], title=p["title"], default=(p["code"] == "HOME")) for p in PAGES],
    position="hidden",
)

shell, bar = open_shell()


@st.cache_data
def _load_all_data(dataset_path: str, load_ff5: bool):
    if dataset_path:
        df = load_dataset(path=dataset_path)
    else:
        df = load_dataset(auto_generate=True)  # first-run US build

    from features import precompute_features
    df = precompute_features(df)

    market = compute_market_monthly(df)

    ff5 = None
    if load_ff5:
        ff5_path = Path(__file__).parent.parent / "Data" / "ff5_factors.csv"
        if ff5_path.exists():
            ff5 = load_ff5_factors(ff5_path)

    # Realized-return panel for covariance estimation in ERC/MVO. Sliced to a
    # point-in-time window per month inside build_portfolio_series.
    returns_history = build_returns_history(df)

    return df, market, ff5, returns_history


# --- Region / dataset selection ---
_avail = available_datasets()
if not _avail:
    st.info(
        "No dataset found. Fetching live market data and building the dataset — "
        "this may take a few minutes on first run..."
    )

_labels = list(_avail.keys())
if len(_labels) >= 2:
    if st.session_state.get("active_region") not in _labels:
        st.session_state["active_region"] = _labels[0]
    region_label = bar[1].selectbox(
        "Dataset", _labels, key="active_region", label_visibility="collapsed",
    )
    st.session_state["_region_choice"] = region_label  # survives st.switch_page
    selected_path = str(_avail[region_label])
elif _labels:
    region_label = _labels[0]
    selected_path = str(_avail[region_label])
else:
    region_label = "US (S&P 500 / Nasdaq)"  # nothing built yet → auto-generate US
    selected_path = ""

region = region_for_label(region_label)
df, market_monthly, ff5_factors, returns_history = _load_all_data(
    selected_path, region == "US",
)

# Reset any prior backtest/pins when the active dataset changes (different universe).
if st.session_state.get("_loaded_region_label") != region_label:
    st.session_state._loaded_region_label = region_label
    for k in ["backtest_result", "backtest_predictions", "backtest_params",
              "backtest_feature_importance", "portfolio_weights"]:
        st.session_state[k] = None
    st.session_state.pinned_configs = []

st.session_state.df = df
st.session_state.market_monthly = market_monthly
st.session_state.ff5_factors = ff5_factors
st.session_state.returns_history = returns_history
st.session_state.setdefault("backtest_result", None)
st.session_state.setdefault("backtest_params", None)
st.session_state.setdefault("pinned_configs", [])
st.session_state.setdefault("portfolio_weights", None)

finish_shell(shell, bar, df, pg.title)

# Each page sets the flag with its inject function. Reset it, so a page that
# draws a shared component before its inject call gets the navy default, not
# the theme of the page before.
st.session_state["_page_theme"] = "navy"
pg.run()
