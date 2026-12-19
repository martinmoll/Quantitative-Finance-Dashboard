"""Graphite tests for the Backtest Results page (ticket T8)."""

from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from core.portfolio import net_returns_at_cost

PAGE = str(Path(__file__).parent.parent / "dashboard" / "views" / "4_Backtest_Results.py")
MONTHS = [f"{y}-{m:02d}" for y in range(2015, 2020) for m in range(1, 13)]
NAVY = ["#0B375D", "#4FC3E8", "#AFC6DD", "#7C97B4", "#1C6299", "#195379"]


def _result(cost_bps=10.0):
    gross = pd.Series(np.random.default_rng(0).normal(0.01, 0.04, len(MONTHS)), index=MONTHS)
    turnover = pd.Series(0.4, index=MONTHS)
    turnover.iloc[0] = 0.5  # the build from cash
    return {
        "monthly_returns": net_returns_at_cost(gross, turnover, cost_bps),
        "monthly_returns_gross": gross,
        "turnover": turnover,
        "ic": pd.Series(0.02, index=MONTHS),
        "holdings": {},
        "cost_bps": cost_bps,
    }


def _run():
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.session_state["backtest_result"] = _result()
    at.session_state["backtest_params"] = {"model_name": "HGB", "K": 10}
    at.session_state["pinned_configs"] = [{"label": "Pin 15 bps", "result": _result(15.0), "params": {}}]
    return at.run()


def _output(at):
    html = " ".join(m.value for m in at.markdown)
    charts = " ".join(str(c.proto) for c in at.get("plotly_chart"))
    return html + " " + charts


def test_page_runs_in_graphite_with_no_navy_colours():
    at = _run()

    assert not at.exception, at.exception
    out = _output(at).upper()
    assert "BACKGROUND-COLOR: #121417" in out  # Graphite canvas CSS is injected
    assert "#F4F4F1" not in out  # no Ledger canvas
    for hex_ in NAVY:
        assert hex_ not in out, hex_


def test_page_has_no_sidebar_widgets():
    at = _run()

    assert not at.exception, at.exception
    assert len(at.sidebar.children) == 0
    assert at.select_slider[0].label == "Display from"
    assert [n.label for n in at.number_input][:2] == ["Starting value ($)", "Cash flow/period ($)"]


def test_page_shows_the_rules_rail():
    at = _run()

    assert not at.exception, at.exception
    rail = next(m.value for m in at.markdown if "RULES IN FORCE" in m.value)
    assert "HGB" in rail
