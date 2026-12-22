# dashboard/views/3_Alpha_Model_Lab.py
"""Page 3: Alpha Model Lab — configure, train, and launch backtests."""

import streamlit as st
import pandas as pd
from core.models import list_models, get_model, get_default_params, get_param_ranges, get_feature_tier
from core.backtest import run_walk_forward
from core.portfolio import build_portfolio_series
from core.diagnostics import compute_performance_metrics
from features import FEATURE_GROUPS, get_tier_defaults
import cache_manager as cache
from components.theory import theory_section
from components.workflow import render_next_steps, config_label
from components.theme import inject_graphite_theme, GRAPHITE, FONT_MONO
from components.shell import render_rules_rail

st.set_page_config(page_title="Alpha Model Lab", layout="wide")
inject_graphite_theme()

G = GRAPHITE
st.markdown(
    f'<p style="font-family:{FONT_MONO};font-size:13px;color:{G["text"]};margin:0;">'
    f'<span style="color:{G["accent"]};font-weight:600;">LAB</span>&nbsp; Alpha Model Lab</p>',
    unsafe_allow_html=True,
)
st.caption("Configure, train, and launch backtests.")


def _section(title):
    st.markdown(
        f'<p style="font-family:{FONT_MONO};font-size:12px;font-weight:600;'
        f'color:{G["accent"]};text-transform:uppercase;margin:0 0 4px;">{title}</p>',
        unsafe_allow_html=True,
    )


main_col, rail_col = st.columns([4, 1])

with main_col:
    df = st.session_state.get("df")
    market_monthly = st.session_state.get("market_monthly")
    if df is None:
        st.error("Dataset not loaded.")
        render_rules_rail(rail_col)
        st.stop()

    theory_section("Walk-Forward Validation", "walk_forward")
    theory_section("Regularization", "regularization")

    # --- Model Selection ---
    with st.container(key="gr-panel-model"):
        _section("Model Configuration")
        model_col1, model_col2 = st.columns([1, 2])

        with model_col1:
            model_name = st.selectbox("Model", list_models())
            tier = get_feature_tier(model_name)
            st.caption(f"Feature Tier: {tier} ({'~118 features' if tier == 2 else '~52 features'})")

        with model_col2:
            param_ranges = get_param_ranges(model_name)
            model_params = {}
            if param_ranges:
                cols = st.columns(min(len(param_ranges), 3))
                for i, (param, spec) in enumerate(param_ranges.items()):
                    with cols[i % len(cols)]:
                        if isinstance(spec["default"], float):
                            model_params[param] = st.slider(
                                param, min_value=spec["min"], max_value=spec["max"],
                                value=spec["default"], step=spec.get("step", 0.01),
                            )
                        else:
                            model_params[param] = st.slider(
                                param, min_value=spec["min"], max_value=spec["max"],
                                value=spec["default"], step=spec.get("step", 1),
                            )
            else:
                st.info("No tunable hyperparameters for this model.")
                model_params = get_default_params(model_name)

    # --- Feature Selection ---
    with st.container(key="gr-panel-features"):
        _section("Feature Selection")

        preset = st.selectbox("Preset", [
            "Tier default", "Momentum only", "Value only", "Quality only",
            "Kitchen sink (all 118)",
        ])

        if preset == "Tier default":
            selected_features = get_tier_defaults(tier)
        elif preset == "Momentum only":
            selected_features = FEATURE_GROUPS.get("momentum", [])
        elif preset == "Value only":
            selected_features = FEATURE_GROUPS.get("value", [])
        elif preset == "Quality only":
            selected_features = FEATURE_GROUPS.get("quality", [])
        else:
            selected_features = get_tier_defaults(2)

        with st.expander("Customize features", expanded=False):
            custom_features = []
            for group_name, group_cols in FEATURE_GROUPS.items():
                available = [c for c in group_cols if c in df.columns or c in selected_features]
                if available:
                    selected_in_group = st.multiselect(
                        group_name.capitalize(),
                        options=available,
                        default=[c for c in available if c in selected_features],
                        key=f"feat_{group_name}",
                    )
                    custom_features.extend(selected_in_group)
            if custom_features:
                selected_features = custom_features

        available_features = [f for f in selected_features if f in df.columns]
        st.caption(f"Selected: {len(available_features)} features")

    # --- Walk-Forward Configuration ---
    with st.container(key="gr-panel-walk-forward"):
        _section("Walk-Forward Configuration")
        # Datasets built before the index join dates existed have 1 in every row.
        if "in_sp500" not in df.columns or (df["in_sp500"] == 1).all():
            st.warning(
                "This dataset has no index join dates. The backtest can pick stocks "
                "before they joined the index, so the result is too good. Rebuild the "
                "dataset on the Data Pipeline page."
            )
        elif df["in_sp500"].isna().any():
            n_unknown = df.loc[df["in_sp500"].isna(), "permno"].nunique()
            st.warning(
                f"{n_unknown} of {df['permno'].nunique()} stocks have an unknown index "
                "join date. The backtest keeps them in all months."
            )
        wf_col1, wf_col2, wf_col3, wf_col4 = st.columns(4)

        all_months = sorted(df["ym"].unique())
        oos_candidates = [m for m in all_months if m >= "2010-01"]

        with wf_col1:
            # Default 2016-07: the panel jumps from 89 names to 468 that month. Before
            # it, the universe is only the handful of today's constituents with price
            # history that far back, so earlier start dates are severely survivorship-
            # biased even by this dataset's standards.
            _default_oos = "2016-07" if "2016-07" in oos_candidates else oos_candidates[0]
            oos_start = st.selectbox("OOS Start", oos_candidates,
                                     index=oos_candidates.index(_default_oos))
            if oos_start < "2016-07":
                st.caption(
                    ":warning: Before 2016-07 the universe is under 90 names — today's "
                    "survivors only. Results from that window are not credible."
                )
        with wf_col2:
            retrain_freq = st.selectbox("Retrain Every (months)", [6, 12, 24], index=1)
        with wf_col3:
            window_type = st.selectbox("Window Type", ["expanding", "rolling"])
        with wf_col4:
            rolling_window = None
            if window_type == "rolling":
                rolling_window = st.slider("Rolling Window (months)", 24, 120, 60)

        auto_tune = st.checkbox("Auto-tune hyperparameters", value=False,
                                 help="Inner time-series CV to select HPs at each retrain point")

    # --- Portfolio Configuration ---
    with st.container(key="gr-panel-portfolio"):
        _section("Portfolio Configuration")
        port_col1, port_col2, port_col3, port_col4, port_col5 = st.columns(5)

        with port_col1:
            strategy_type = st.selectbox("Strategy", ["Long Only", "Long-Short"])
            strategy_key = "long_short" if strategy_type == "Long-Short" else "long_only"
        with port_col2:
            K = st.slider("K (stocks)", min_value=5, max_value=50, step=5, value=10)
        with port_col3:
            K_short = K
            if strategy_key == "long_short":
                K_short = st.slider("K short", min_value=5, max_value=50, step=5, value=K)
        with port_col4:
            vol_tilt = st.slider("Vol tilt", min_value=0.0, max_value=0.50, step=0.01, value=0.05)
        with port_col5:
            regime_lookback = st.slider(
                "Regime lookback", min_value=0, max_value=12, value=6,
                help="Goes to cash when trailing SPY over this window is negative. It "
                     "cannot help when one theme unwinds inside a flat index: it was "
                     "on through June and July 2026 because the market was up while "
                     "the book fell 31%.",
            )

        construction_method = st.selectbox(
            "Construction Method",
            ["equal_weight", "score_weight", "inverse_vol", "erc", "mvo"],
        )

        cap_on = st.checkbox(
            "Cap idiosyncratic volatility (recommended)", value=True,
            help="Without a cap the model puts ~91% of the book in the top two "
                 "volatility deciles, where the survivor-only universe is most "
                 "distorted. Capping barely moves the Sharpe but roughly halves the "
                 "return and the drawdown.",
        )
        max_ivol_xs = st.slider("Max ivol (cross-sectional z)", min_value=-1.0,
                                max_value=3.0, value=1.0, step=0.5) if cap_on else None

        sector_cap_on = st.checkbox(
            "Cap names per sector (recommended)", value=True,
            help="Hard count cap per sector. The book still holds K names: a name whose "
                 "sector is full is skipped and the next-best name takes its place. "
                 "Measured at K=10, cap 4: worst month -30.9% to -20.2% and Sharpe "
                 "1.26 to 1.40, with no cost to return. It does not move the max "
                 "drawdown, which is a multi-month path rather than a single event.",
        )
        max_per_sector = st.slider("Max names per sector", min_value=1, max_value=max(K, 1),
                                   value=min(4, K), step=1) if sector_cap_on else None

        hold_on = st.checkbox(
            "Keep a stock while it stays in the top N", value=True,
            help="A stock of last month's book stays while it still ranks in the top N. "
                 "New names fill the open places. Shorts use the same rule at the bottom. "
                 "N is at most half of the universe. After a cash month the book is new. "
                 "Off: select the best K again each month. "
                 "Measured at K=10, top 50, equal weight, no caps: turnover 65% to 41% a "
                 "month (rolling 60) and 53% to 32% (expanding). Sharpe 0.68 to 0.67 and "
                 "0.81 to 0.92: these differences can be chance. With score weight, "
                 "turnover falls only about 5 to 7 points. With equal weight, the max "
                 "drawdown was up to about 5 points deeper.",
        )
        hold_rank = st.slider("Keep while in the top", min_value=K, max_value=200,
                              value=50, step=5) if hold_on else None

        cost_bps = st.slider(
            "Transaction cost (bps, one way)", min_value=0, max_value=50, value=10, step=5,
            help="Charged against realized returns every month, on the notional traded. "
                 "Set to 0 for a frictionless (unrealistic) run.",
        )

        # Separate knob: MVO can also penalize turnover *inside* the optimizer, which
        # is a different thing from charging the realized cost above.
        tc_bps = 0.0
        if construction_method == "mvo":
            tc_bps = st.slider("MVO turnover penalty (bps)", min_value=0, max_value=50,
                               value=10, step=5)

    # --- Action Buttons ---
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        run_clicked = st.button("Run Backtest", type="primary")
    with btn_col2:
        pin_clicked = st.button("Pin Config")

    # --- Run Backtest ---
    if run_clicked:
        pred_key = cache.prediction_key(
            model_name, model_params, retrain_freq,
            feature_cols=available_features, window_type=window_type,
            auto_tune=auto_tune, data_fingerprint=cache.dataset_fingerprint(df),
            oos_start=oos_start, rolling_window=rolling_window,
        )
        # The cache keeps the whole run, so a cached run restores the same
        # session state as a fresh one.
        run = cache.get_predictions(pred_key)

        if run is None:
            model = get_model(model_name, model_params)
            progress = st.progress(0, text="Running walk-forward backtest...")
            result = run_walk_forward(
                data=df, model=model, feature_cols=available_features,
                oos_start=oos_start, retrain_freq=retrain_freq,
                window_type=window_type, rolling_window=rolling_window,
                auto_tune=auto_tune,
                progress_callback=lambda step, total, month: progress.progress(
                    step / total, text=f"Training... {month} ({step}/{total})",
                ),
            )
            progress.empty()
            run = {
                "predictions": result.predictions,
                "feature_importance": result.feature_importance,
                "train_dates": result.train_dates,
                "tuned_params": result.tuned_params,
            }
            cache.save_predictions(pred_key, run)
        predictions = run["predictions"]
        st.session_state.backtest_feature_importance = run["feature_importance"]
        st.session_state.backtest_train_dates = run["train_dates"]
        st.session_state.backtest_tuned_params = run["tuned_params"]

        port_key = cache.portfolio_key(
            pred_key, K, vol_tilt, regime_lookback,
            strategy_key, K_short, construction_method, tc_bps=tc_bps,
            cost_bps=cost_bps, max_ivol_xs=max_ivol_xs,
            max_per_sector=max_per_sector, hold_rank=hold_rank,
        )
        portfolio = cache.get_portfolio(port_key)

        if portfolio is None:
            portfolio = build_portfolio_series(
                predictions=predictions, method=construction_method,
                K=K, strategy_type=strategy_key, K_short=K_short,
                vol_tilt=vol_tilt, regime_lookback=regime_lookback,
                market_monthly=market_monthly, tc_bps=tc_bps,
                returns_history=st.session_state.get("returns_history"),
                cost_bps=cost_bps, max_ivol_xs=max_ivol_xs,
                max_per_sector=max_per_sector, hold_rank=hold_rank,
            )
            cache.save_portfolio(port_key, portfolio)

        st.session_state.backtest_result = portfolio
        st.session_state.backtest_predictions = predictions
        st.session_state.backtest_params = {
            "model_name": model_name, "model_params": model_params,
            "retrain_freq": retrain_freq, "K": K, "K_short": K_short,
            "vol_tilt": vol_tilt, "regime_lookback": regime_lookback,
            "strategy_type": strategy_key, "construction_method": construction_method,
            "features": available_features, "window_type": window_type,
            "oos_start": oos_start, "rolling_window": rolling_window,
            "cost_bps": cost_bps, "max_ivol_xs": max_ivol_xs,
            "max_per_sector": max_per_sector, "hold_rank": hold_rank,
        }
        st.success("Backtest complete!")
        render_next_steps("model")

    # --- Pin Config ---
    if pin_clicked:
        result = st.session_state.get("backtest_result")
        params = st.session_state.get("backtest_params")
        pinned = st.session_state.get("pinned_configs", [])
        if result is not None and len(pinned) < 4:
            label = config_label(params)
            pinned.append({
                "label": label, "result": result, "params": params,
                "predictions": st.session_state.get("backtest_predictions"),
            })
            st.session_state.pinned_configs = pinned
            st.success(f"Pinned: {label}")

    # --- Show pinned configs ---
    pinned = st.session_state.get("pinned_configs", [])
    if pinned:
        st.markdown("**Pinned configs:**")
        chip_cols = st.columns(len(pinned))
        to_remove = None
        for i, p in enumerate(pinned):
            with chip_cols[i]:
                if st.button(f"X {p['label']}", key=f"rm_pin_{i}"):
                    to_remove = i
        if to_remove is not None:
            pinned.pop(to_remove)
            st.session_state.pinned_configs = pinned
            st.rerun()

# Draw the rail last: a run on this page sets backtest_params above.
render_rules_rail(rail_col)
