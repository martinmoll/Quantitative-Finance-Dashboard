"""AppTests for the Home page in the Graphite theme (ticket T3)."""

from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

PAGE = str(Path(__file__).parent.parent / "dashboard" / "home.py")
MONTHS = [f"{y}-{m:02d}" for y in range(2015, 2020) for m in range(1, 13)]
NAVY = ["#0B375D", "#4FC3E8", "#AFC6DD", "#7C97B4", "#1C6299", "#195379"]


def _page(with_run):
    at = AppTest.from_file(PAGE, default_timeout=60)
    at.session_state["df"] = pd.DataFrame(
        {"permno": [1, 2, 1, 2], "ym": ["2015-01", "2015-01", "2015-02", "2015-02"]}
    )
    if with_run:
        rets = pd.Series(np.random.default_rng(0).normal(0.01, 0.04, len(MONTHS)), index=MONTHS)
        at.session_state["backtest_result"] = {"monthly_returns": rets}
        at.session_state["backtest_params"] = {"model_name": "HGB", "K": 10}
    return at.run()


def _html(at):
    return " ".join(m.value for m in at.markdown)


def _check_graphite(at):
    assert not at.exception, at.exception
    html = _html(at).upper()
    for hex_ in NAVY:
        assert hex_ not in html, hex_
    assert "rgba(79,195,232" not in html.lower()
    assert len(at.sidebar.children) == 0


def test_home_without_run_is_graphite():
    at = _page(with_run=False)
    _check_graphite(at)
    assert "No backtest run yet" in _html(at)
    assert [b.label for b in at.button] == ["Explore data →", "Build a model"]


def test_home_with_run_is_graphite():
    at = _page(with_run=True)
    _check_graphite(at)
    html = _html(at)
    assert "Last run" in html and "HGB" in html
    assert [b.label for b in at.button] == ["Explore data →", "Build a model", "View full results →"]


def _page_with_returns(values):
    at = AppTest.from_file(PAGE, default_timeout=60)
    at.session_state["df"] = pd.DataFrame(
        {"permno": [1, 2, 1, 2], "ym": ["2015-01", "2015-01", "2015-02", "2015-02"]}
    )
    rets = pd.Series(values, index=MONTHS[:len(values)])
    at.session_state["backtest_result"] = {"monthly_returns": rets}
    at.session_state["backtest_params"] = {"model_name": "HGB", "K": 10}
    return at.run()


def test_last_run_loss_shows_minus_sign_in_negative_colour():
    from components.theme import GRAPHITE as G
    at = _page_with_returns([-0.10, -0.10])
    assert not at.exception, at.exception
    html = _html(at)
    assert "+-" not in html
    assert f'color:{G["negative"]};margin:2px 0 8px;">-19%' in html


def test_last_run_gain_shows_plus_sign_in_positive_colour():
    from components.theme import GRAPHITE as G
    at = _page_with_returns([0.10, 0.10])
    assert f'color:{G["positive"]};margin:2px 0 8px;">+21%' in _html(at)


def test_last_run_mdd_counts_loss_from_start_value():
    at = _page_with_returns([-0.10, 0.05])
    assert "-10.0%" in _html(at)


def test_last_run_sharpe_says_raw_returns():
    at = _page_with_returns([0.01, -0.02, 0.03])
    assert "raw returns, no RF" in _html(at)
