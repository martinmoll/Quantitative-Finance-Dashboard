"""AppTest for the Monitoring page on the Graphite theme (ticket T10)."""

from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

PAGE = str(Path(__file__).parent.parent / "dashboard" / "views" / "6_Monitoring.py")
MONTHS = [f"{y}-{m:02d}" for y in range(2015, 2020) for m in range(1, 13)]
OOS = [m for m in MONTHS if m >= "2018-01"]
NAVY_HEX = ["#0B375D", "#4FC3E8", "#AFC6DD", "#7C97B4", "#1C6299", "#195379"]


def _state():
    rng = np.random.default_rng(0)
    permnos = list(range(1, 31))
    df = pd.DataFrame(
        [(p, m) for m in MONTHS for p in permnos], columns=["permno", "ym"]
    )
    df["f1"] = rng.normal(size=len(df))
    df["f2"] = rng.normal(size=len(df))
    predictions = {
        m: pd.DataFrame({"permno": permnos, "pred": rng.normal(size=30),
                         "y_raw": rng.normal(size=30)})
        for m in OOS
    }
    # IC near zero and a negative last month: two red alerts, so the
    # "What to do" button is drawn too.
    ic = pd.Series(0.0, index=OOS)
    ic.iloc[-1] = -0.05
    result = {
        "ic": ic,
        "turnover": pd.Series(0.05, index=OOS),
        "monthly_returns": pd.Series(0.01, index=OOS),
    }
    params = {"features": ["f1", "f2"], "oos_start": "2018-01", "retrain_freq": 12,
              "window_type": "expanding", "rolling_window": None}
    return df, result, predictions, params


def _page():
    df, result, predictions, params = _state()
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.session_state["df"] = df
    at.session_state["backtest_result"] = result
    at.session_state["backtest_predictions"] = predictions
    at.session_state["backtest_params"] = params
    at.session_state["pinned_configs"] = [
        {"label": "Pin A", "result": result, "predictions": predictions, "params": params}
    ]
    return at.run()


def _output(at):
    html = " ".join(m.value for m in at.markdown)
    figs = " ".join(e.proto.spec for e in at.get("plotly_chart"))
    return html + figs


def test_page_runs_on_graphite_with_no_navy_and_no_sidebar():
    at = _page()

    assert not at.exception, at.exception
    assert any("background-color: #121417" in m.value for m in at.markdown)  # Graphite CSS is injected
    assert len(at.get("plotly_chart")) == 3
    out = _output(at).upper()
    for hex_ in NAVY_HEX:
        assert hex_ not in out, hex_
    assert len(at.sidebar.children) == 0
    # The frontend paints unset backgrounds with the navy config colours.
    for chart in at.get("plotly_chart"):
        assert chart.proto.theme == ""
        assert '"paper_bgcolor":"#1A1D22"' in chart.proto.spec


def test_view_config_selectbox_is_in_the_page_body():
    at = _page()

    box = at.main.selectbox[0]
    assert box.label == "View config"
    assert box.options == ["Current Run", "Pin A"]
    box.set_value("Pin A").run()
    assert not at.exception, at.exception


def test_drift_ignores_rows_before_the_index_join():
    """The model never sees a stock before it joined the index. Extreme values
    in those rows, in the baseline or the last month, are not drift."""
    df, result, predictions, params = _state()
    df["in_sp500"] = 1.0
    not_member = ((df["permno"] <= 15) & (df["ym"] < "2018-01")) | (
        (df["permno"] > 20) & (df["ym"] == MONTHS[-1]))
    df.loc[not_member, "in_sp500"] = 0.0
    # Members have the values -1 and 1 only, half each, so they show no drift.
    df["f1"] = df["f2"] = np.where(df["permno"] % 2 == 0, 1.0, -1.0)
    df.loc[not_member, ["f1", "f2"]] = -50.0
    df.loc[not_member & (df["ym"] == MONTHS[-1]), ["f1", "f2"]] = 50.0
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.session_state["df"] = df
    at.session_state["backtest_result"] = result
    at.session_state["backtest_predictions"] = predictions
    at.session_state["backtest_params"] = params
    at.run()

    assert not at.exception, at.exception
    assert "drift KS 0.00" in _hero(at)
    assert at.dataframe[0].value["D"].max() < 0.1


def test_data_freshness_check_ignores_rows_before_the_index_join():
    """Empty rows before the join must not hide that the members' data is
    missing in the last month."""
    df, result, predictions, params = _state()
    df["in_sp500"] = 1.0
    not_member = (df["permno"] > 10) & (df["ym"] < MONTHS[-1])
    df.loc[not_member, "in_sp500"] = 0.0
    df.loc[not_member | ((df["permno"] % 5 < 3) & (df["ym"] == MONTHS[-1])), ["f1", "f2"]] = 0.0
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.session_state["df"] = df
    at.session_state["backtest_result"] = result
    at.session_state["backtest_predictions"] = predictions
    at.session_state["backtest_params"] = params
    at.run()

    assert not at.exception, at.exception
    assert "flagged features are stale this month" in _output(at)


def _healthy_page(result_update, ff5=None, params_update=None):
    """Every alert green unless ``result_update`` or ``ff5`` makes one red."""
    df, result, predictions, params = _state()
    result = {**result, "ic": pd.Series(0.05, index=OOS),
              "turnover": pd.Series(0.5, index=OOS), **result_update}
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.session_state["df"] = df
    at.session_state["backtest_result"] = result
    at.session_state["backtest_predictions"] = predictions
    at.session_state["backtest_params"] = {**params, "features": [],  # no OOD alert
                                           **(params_update or {})}
    at.session_state["pinned_configs"] = []
    at.session_state["ff5_factors"] = ff5
    return at.run()


def _hero(at):
    return next(m.value for m in at.markdown if "drift KS" in m.value)


def test_healthy_fixture_is_healthy():
    at = _healthy_page({})
    assert not at.exception, at.exception
    assert "Healthy" in _hero(at)


def test_factor_drift_ignores_the_market_beta():
    """A long-only book has a market beta near 1 by design. Factor drift
    watches the style tilts only, so a pure market book stays green."""
    rng = np.random.default_rng(2)
    ff5 = pd.DataFrame(rng.normal(0, 0.03, (len(MONTHS), 5)), index=MONTHS,
                       columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA"]).assign(RF=0.002)
    book = (ff5["Mkt-RF"] + ff5["RF"]).shift(-1).loc[OOS]  # formation m earns m+1
    at = _healthy_page({"monthly_returns": book}, ff5)
    assert not at.exception, at.exception
    assert "Healthy" in _hero(at)


def test_factor_drift_watches_the_market_beta_of_a_long_short_book():
    """A long-short book is market-neutral by design. A market beta of 0.3
    is a real risk, so Factor Drift is red although the style betas are 0."""
    rng = np.random.default_rng(2)
    ff5 = pd.DataFrame(rng.normal(0, 0.03, (len(MONTHS), 5)), index=MONTHS,
                       columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA"]).assign(RF=0.002)
    book = (0.3 * ff5["Mkt-RF"]).shift(-1).loc[OOS]  # formation m earns m+1
    at = _healthy_page({"monthly_returns": book}, ff5, {"strategy_type": "long_short"})
    assert not at.exception, at.exception
    assert "Watch" in _hero(at)  # one red alert


def test_cash_months_do_not_count_as_a_stale_signal():
    """A cash month (regime filter off, or too few names) trades nothing by
    design. Zero turnover there is not a stale signal."""
    turnover = pd.Series(0.5, index=OOS)
    turnover.iloc[-3:] = 0.0
    cash = pd.Series(False, index=OOS)
    cash.iloc[-3:] = True
    at = _healthy_page({"turnover": turnover, "cash": cash})
    assert not at.exception, at.exception
    assert "stale signal" not in _hero(at)
    assert "Healthy" in _hero(at)
