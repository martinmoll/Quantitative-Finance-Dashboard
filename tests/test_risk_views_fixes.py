"""Page 5 and page 7 bug fixes: costs charged once, and risk from a real covariance."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from core.diagnostics import compute_performance_metrics
from core.portfolio import build_portfolio_series
from core.risk import transaction_cost_drag

VIEWS = Path(__file__).parent.parent / "dashboard" / "views"
MONTHS = [f"{y}-{m:02d}" for y in range(2015, 2020) for m in range(1, 13)]
PARAMS = {"model_name": "HGB", "K": 10, "K_short": 10, "strategy_type": "long_only",
          "vol_tilt": 0.0, "regime_lookback": 6, "construction_method": "equal_weight",
          "cost_bps": 10.0}


def _predictions():
    rng = np.random.default_rng(0)
    return {
        m: pd.DataFrame({
            "permno": range(10001, 10041),
            "pred": rng.normal(0, 0.1, 40),
            "y_raw": rng.normal(0.01, 0.08, 40),
            "vol_12m_xs": rng.normal(0, 1, 40),
        })
        for m in MONTHS[:36]
    }


def _two_vol_history():
    # 10% and 2% monthly vol, uncorrelated.
    s1 = np.tile([1.0, -1.0], len(MONTHS) // 2)
    s2 = np.tile([1.0, 1.0, -1.0, -1.0], len(MONTHS) // 4)
    return pd.DataFrame({10001: 0.10 * s1, 10002: 0.02 * s2}, index=MONTHS)


def test_compare_methods_charges_the_cost_once():
    preds = _predictions()
    at = AppTest.from_file(str(VIEWS / "5_Portfolio_Construction.py"), default_timeout=120)
    at.session_state["backtest_result"] = build_portfolio_series(preds, K=10)
    at.session_state["backtest_predictions"] = preds
    at.session_state["backtest_params"] = PARAMS
    at.session_state["df"] = pd.DataFrame({"permno": range(10001, 10041), "ticker": "T"})
    at.run()
    assert not at.exception, at.exception

    table = next(d.value for d in at.dataframe if "Net SR" in d.value.columns)
    port = build_portfolio_series(preds, method="equal_weight", K=10, cost_bps=10.0)
    gross = port["monthly_returns_gross"]
    tc = transaction_cost_drag(port["turnover"], 10.0, gross.std() * np.sqrt(12))
    expected = compute_performance_metrics(gross)["SR"] - tc["Cost_SR"]
    assert table.loc["equal_weight", "Net SR"] == f"{expected:.2f}"
    assert table.loc["equal_weight", "Gross SR"] == f"{compute_performance_metrics(gross)['SR']:.2f}"
    # Every column computed from the gross series says so.
    assert {"Gross Ann Return", "Gross MDD"} <= set(table.columns)
    assert not {"SR", "Ann Return", "MDD"} & set(table.columns)


def test_compare_methods_uses_the_hold_rule_of_the_run():
    preds = _predictions()
    at = _page5(preds, params={**PARAMS, "hold_rank": 20})
    assert not at.exception, at.exception

    table = next(d.value for d in at.dataframe if "Net SR" in d.value.columns)
    shown = table.loc["equal_weight", "Gross SR"]
    kept, new = (
        f"{compute_performance_metrics(build_portfolio_series(preds, K=10, hold_rank=h)['monthly_returns_gross'])['SR']:.2f}"
        for h in (20, None)
    )
    assert kept != new
    assert shown == kept


def _risk_values(at, title_part):
    for chart in at.get("plotly_chart"):
        spec = json.loads(chart.proto.spec)
        if title_part in json.dumps(spec.get("layout", {}).get("title", ""), ensure_ascii=False):
            return spec["data"][0]
    raise AssertionError(f"no chart titled {title_part}")


def _numbers(arr):
    if isinstance(arr, dict):  # plotly packs numeric arrays as base64
        import base64
        return np.frombuffer(base64.b64decode(arr["bdata"]), dtype=arr["dtype"])
    return np.asarray(arr, dtype=float)


def test_risk_contribution_uses_the_holdings_covariance():
    from core.portfolio import holdings_cov
    from core.risk import risk_contribution
    preds = _predictions()
    rng = np.random.default_rng(5)
    vols = np.linspace(0.01, 0.15, 40)
    hist = pd.DataFrame(rng.normal(0, 1, (len(MONTHS), 40)) * vols,
                        index=MONTHS, columns=range(10001, 10041))
    at = AppTest.from_file(str(VIEWS / "5_Portfolio_Construction.py"), default_timeout=120)
    at.session_state["backtest_result"] = build_portfolio_series(preds, K=10)
    at.session_state["backtest_predictions"] = preds
    at.session_state["backtest_params"] = PARAMS
    at.session_state["returns_history"] = hist
    at.session_state["df"] = pd.DataFrame({"permno": range(10001, 10041), "ticker": "T"})
    at.run()
    assert not at.exception, at.exception

    pie = _risk_values(at, "Risk Contribution — equal_weight")
    port = build_portfolio_series(preds, method="equal_weight", K=10, returns_history=hist)
    last = sorted(port["holdings"])[-1]
    held = port["holdings"][last]
    expected = risk_contribution(held["weight"].to_numpy(),
                                 holdings_cov(held["permno"].to_numpy(), hist, last))
    # One sampled correlation is negative here, so the page draws bars, not a pie.
    vals = _numbers(pie["values"] if pie["type"] == "pie" else pie["x"])
    np.testing.assert_allclose(np.sort(vals), np.sort(expected.to_numpy()))
    assert vals.std() > 0.01  # not the flat w^2 answer


def test_component_var_uses_the_holdings_covariance():
    held = pd.DataFrame({"permno": [10001, 10002], "weight": [0.5, 0.5]})
    rets = pd.Series(np.random.default_rng(0).normal(0.01, 0.04, len(MONTHS)), index=MONTHS)
    at = AppTest.from_file(str(VIEWS / "7_VaR_Tail_Risk.py"), default_timeout=120)
    at.session_state["backtest_result"] = {"monthly_returns": rets, "holdings": {MONTHS[-1]: held}}
    at.session_state["pinned_configs"] = []
    at.session_state["returns_history"] = _two_vol_history()
    at.run()
    assert not at.exception, at.exception

    bar = _risk_values(at, "Component VaR")
    shares = dict(zip(bar["x"], _numbers(bar["y"])))
    # 0.081 / (0.081 + 0.003): the 10%-vol name carries ~96% of the VaR.
    assert shares["10001"] > 95.0
    assert shares["10002"] < 5.0


def _page5(preds, hist=None, params=PARAMS):
    at = AppTest.from_file(str(VIEWS / "5_Portfolio_Construction.py"), default_timeout=120)
    at.session_state["backtest_result"] = build_portfolio_series(
        preds, K=params["K"], strategy_type=params["strategy_type"], K_short=params["K_short"])
    at.session_state["backtest_predictions"] = preds
    at.session_state["backtest_params"] = params
    if hist is not None:
        at.session_state["returns_history"] = hist
    at.session_state["df"] = pd.DataFrame({"permno": range(10001, 10041), "ticker": "T"})
    return at.run()


def test_holdings_say_which_month_the_return_was_earned():
    """Holdings of formation month m earn y_raw over m+1. The page must say so."""
    at = _page5(_predictions())
    assert not at.exception, at.exception
    head = next(m.value for m in at.markdown if "positions)" in m.value)
    assert "2017-12" in head and "2018-01" in head, head


def test_risk_contribution_with_a_hedge_is_a_bar_chart():
    """A name that moves against the book has a negative risk contribution.
    A pie cannot show that, so the page draws bars, one per name."""
    from core.portfolio import holdings_cov
    from core.risk import risk_contribution
    preds = _predictions()
    rng = np.random.default_rng(6)
    factor = rng.normal(0, 0.05, len(MONTHS))
    load = np.where(np.arange(40) < 30, 1.0, -1.0)  # the last 10 names hedge
    hist = pd.DataFrame(np.outer(factor, load) + rng.normal(0, 0.01, (len(MONTHS), 40)),
                        index=MONTHS, columns=range(10001, 10041))
    port = build_portfolio_series(preds, method="equal_weight", K=10, returns_history=hist)
    last = sorted(port["holdings"])[-1]
    held = port["holdings"][last]
    rc = risk_contribution(held["weight"].to_numpy(),
                           holdings_cov(held["permno"].to_numpy(), hist, last))
    assert (rc < 0).any(), "fixture must hold a hedge"

    at = _page5(preds, hist)
    assert not at.exception, at.exception
    chart = _risk_values(at, "Risk Contribution — equal_weight")
    assert chart["type"] == "bar" and chart["orientation"] == "h"
    np.testing.assert_allclose(np.sort(_numbers(chart["x"])), np.sort(rc.to_numpy()))


def test_sortino_with_no_losing_month_shows_a_dash():
    """Sortino divides by the downside deviation, which is 0 when no month
    loses. The card must say so, not show nan."""
    rets = pd.Series(np.random.default_rng(1).uniform(0.001, 0.03, len(MONTHS)), index=MONTHS)
    at = AppTest.from_file(str(VIEWS / "7_VaR_Tail_Risk.py"), default_timeout=120)
    at.session_state["backtest_result"] = {"monthly_returns": rets, "holdings": {}}
    at.session_state["pinned_configs"] = []
    at.run()
    assert not at.exception, at.exception
    card = next(m.value for m in at.markdown if "Sortino Ratio" in m.value)
    assert "nan" not in card
    assert "—" in card and "no losing month" in card
