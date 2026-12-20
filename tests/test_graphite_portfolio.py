"""AppTest for page 5 (Portfolio Construction) on the Graphite theme (T9)."""

from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from core.portfolio import build_portfolio_series

PAGE = str(Path(__file__).parent.parent / "dashboard" / "views" / "5_Portfolio_Construction.py")
MONTHS = [f"{y}-{m:02d}" for y in range(2015, 2018) for m in range(1, 13)]
NAVY = ["#0B375D", "#4FC3E8", "#AFC6DD", "#7C97B4", "#1C6299", "#195379"]
PARAMS = {"model_name": "HGB", "K": 10, "K_short": 10, "strategy_type": "long_only",
          "vol_tilt": 0.0, "regime_lookback": 6, "construction_method": "equal_weight",
          "cost_bps": 10.0}


def _predictions():
    rng = np.random.default_rng(0)
    sectors = ["Tech", "Finance", "Health", "Energy", "Consumer"]
    return {
        m: pd.DataFrame({
            "permno": range(10001, 10041),
            "sector": [sectors[i % 5] for i in range(40)],
            "pred": rng.normal(0, 0.1, 40),
            "y_raw": rng.normal(0.01, 0.08, 40),
            "vol_12m_xs": rng.uniform(0.5, 1.0, 40),
        })
        for m in MONTHS
    }


def _ff5():
    rng = np.random.default_rng(1)
    cols = {c: rng.normal(0, 0.03, len(MONTHS)) for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]}
    cols["RF"] = np.full(len(MONTHS), 0.002)
    return pd.DataFrame(cols, index=MONTHS)


def _page():
    preds = _predictions()
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.session_state["backtest_result"] = build_portfolio_series(preds, K=10)
    at.session_state["backtest_predictions"] = preds
    at.session_state["backtest_params"] = PARAMS
    at.session_state["ff5_factors"] = _ff5()
    at.session_state["df"] = pd.DataFrame({"permno": range(10001, 10041), "ticker": "T"})
    return at.run()


def _page_text(at):
    parts = [m.value for m in at.markdown]
    parts += [str(e.proto) for e in at.get("plotly_chart")]
    return "\n".join(parts).upper()


def test_page_runs_without_exception():
    at = _page()
    assert not at.exception, at.exception


def test_page_has_no_navy_colours():
    text = _page_text(_page())
    for hex_ in NAVY:
        assert hex_ not in text, hex_


def test_methods_control_is_on_the_page_not_in_a_sidebar():
    at = _page()
    assert len(at.sidebar.children) == 0
    ms = next(w for w in at.multiselect if w.label == "Methods to compare")
    assert ms.value == ["equal_weight", "inverse_vol"]


def test_one_method_names_the_control_strip():
    at = _page()
    next(w for w in at.multiselect if w.label == "Methods to compare").set_value(["mvo"]).run()
    assert not at.exception, at.exception
    msg = " ".join(i.value for i in at.info)
    assert "sidebar" not in msg
    assert "control strip" in msg


def test_effective_n_is_set_for_long_short_book():
    """Long-short weights add to about 0. Effective N must use gross weights,
    so 10 long and 10 short at equal weight reads 20, not 0."""
    preds = _predictions()
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.session_state["backtest_result"] = build_portfolio_series(
        preds, K=10, strategy_type="long_short", K_short=10)
    at.session_state["backtest_predictions"] = preds
    at.session_state["backtest_params"] = {**PARAMS, "strategy_type": "long_short"}
    at.session_state["ff5_factors"] = _ff5()
    at.session_state["df"] = pd.DataFrame({"permno": range(10001, 10041), "ticker": "T"})
    at.run()

    assert not at.exception, at.exception
    card = next(m.value for m in at.markdown if ">Effective N<" in m.value)
    assert ">20.0<" in card, card


CASH_NOTE = "Current book is cash (regime filter off or too few names): no positions."


def _cash_market():
    """SPY rises every month, but falls hard in 2017-11. With a 6-month
    lookback, only the last month (2017-12) has the regime filter off."""
    idx = [f"{y}-{m:02d}" for y in range(2014, 2018) for m in range(1, 13)]
    spy = pd.Series(0.01, index=idx)
    spy["2017-11"] = -0.2
    return pd.DataFrame({"spy_ret": spy})


def _cash_page(drop_cash_flag=False, keep_cash_book=False):
    preds = _predictions()
    market = _cash_market()
    result = build_portfolio_series(preds, K=10, regime_lookback=6, market_monthly=market)
    assert bool(result["cash"].iloc[-1]) and not result["cash"].iloc[:-1].any()
    if drop_cash_flag:
        # An old saved or pinned result has no "cash" key.
        result = {k: v for k, v in result.items() if k != "cash"}
    if keep_cash_book:
        # A v4/v5 pinned result has the "cash" key and also a book for the cash month.
        result["holdings"]["2017-12"] = result["holdings"]["2017-11"]
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.session_state["backtest_result"] = result
    at.session_state["backtest_predictions"] = preds
    at.session_state["backtest_params"] = PARAMS
    at.session_state["ff5_factors"] = _ff5()
    at.session_state["market_monthly"] = market
    at.session_state["df"] = pd.DataFrame({"permno": range(10001, 10041), "ticker": "T"})
    return at.run()


def test_cash_last_month_shows_cash_note_and_no_older_book():
    at = _cash_page()
    assert not at.exception, at.exception
    notes = [i.value for i in at.info if CASH_NOTE in i.value]
    # One note in Allocation, one per compared method in Risk Decomposition.
    assert len(notes) == 3, notes
    # No position cards and no risk pie from an older book.
    assert not any(">Positions<" in m.value for m in at.markdown)
    assert not any("Risk Contribution" in str(c.proto) for c in at.get("plotly_chart"))


def test_cash_last_month_holdings_tab_counts_cash_months():
    at = _cash_page()
    assert not at.exception, at.exception
    month_box = next(s for s in at.selectbox if s.label == "Month")
    assert "2017-12" not in month_box.options
    assert any("1 cash month" in c.value for c in at.caption)


def test_old_result_without_cash_flag_keeps_last_book():
    at = _cash_page(drop_cash_flag=True)
    assert not at.exception, at.exception
    assert any(">Positions<" in m.value for m in at.markdown)
    assert not any("cash month" in c.value for c in at.caption)


def test_cash_caption_counts_only_cash_months_missing_from_list():
    at = _cash_page(keep_cash_book=True)
    assert not at.exception, at.exception
    month_box = next(s for s in at.selectbox if s.label == "Month")
    assert "2017-12" in month_box.options
    assert not any("cash month" in c.value for c in at.caption)
