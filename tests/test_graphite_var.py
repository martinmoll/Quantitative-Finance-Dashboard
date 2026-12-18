"""AppTests for the VaR & Tail Risk page on the Graphite theme (ticket T11)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from components.theme import GRAPHITE

PAGE = str(Path(__file__).parent.parent / "dashboard" / "pages" / "7_VaR_Tail_Risk.py")
MONTHS = [f"{y}-{m:02d}" for y in range(2015, 2020) for m in range(1, 13)]
NAVY = ["#0B375D", "#4FC3E8", "#AFC6DD", "#7C97B4", "#1C6299", "#195379"]


def _result(seed=0):
    rets = pd.Series(np.random.default_rng(seed).normal(0.01, 0.04, len(MONTHS)), index=MONTHS)
    held = pd.DataFrame({"permno": [10001, 10002, 10003, 10004], "weight": [0.3, 0.3, -0.2, -0.2]})
    return {"monthly_returns": rets, "holdings": {MONTHS[-1]: held}}


def _page(with_result=True, pinned=()):
    at = AppTest.from_file(PAGE, default_timeout=120)
    if with_result:
        at.session_state["backtest_result"] = _result()
    at.session_state["pinned_configs"] = list(pinned)
    return at.run()


def _elements(node):
    """Yield every element below a node of the AppTest tree."""
    children = getattr(node, "children", None)
    if children is None:
        yield node
        return
    for child in children.values():
        yield from _elements(child)


def _output(at):
    """Return the text of every element proto (markdown, charts, widgets)."""
    return " ".join(str(getattr(el, "proto", "")) for el in _elements(at._tree))


def test_page_runs_with_controls_in_the_page_body():
    pin = {"label": "Pin A", "result": _result(seed=1), "params": {}}
    at = _page(pinned=[pin])

    assert not at.exception, at.exception
    assert [s.label for s in at.main.selectbox] == ["View config", "Confidence Level"]
    assert at.main.selectbox[1].value == 0.95
    assert at.main.slider[0].label == "Rolling Window (months)"
    assert at.main.slider[0].value == 24
    assert at.main.number_input[0].label == "Monte Carlo Simulations"
    assert at.main.number_input[0].value == 10_000
    assert any(h.value == "VaR Settings" for h in at.main.header)


def test_no_sidebar_widgets():
    pin = {"label": "Pin A", "result": _result(seed=1), "params": {}}
    at = _page(pinned=[pin])

    assert not at.exception, at.exception
    assert list(_elements(at.sidebar)) == []


def test_controls_still_drive_the_page():
    at = _page()
    at.main.selectbox[0].set_value(0.99)
    at.main.slider[0].set_value(36)
    at.run()

    assert not at.exception, at.exception
    assert any("36-month rolling window at 99% confidence" in c.value for c in at.caption)


def test_no_navy_colours_in_page_output():
    at = _page()

    assert not at.exception, at.exception
    out = _output(at).upper()
    for hex_code in NAVY:
        assert hex_code not in out, hex_code


def test_empty_state_is_graphite():
    at = _page(with_result=False)

    assert not at.exception, at.exception
    out = _output(at).upper()
    assert "NO BACKTEST RESULTS YET" in out
    for hex_code in NAVY:
        assert hex_code not in out, hex_code


def test_charts_and_table_draw_on_the_graphite_panel():
    """With the Streamlit chart theme, or with no background in the figure, the
    frontend paints the navy config.toml colours. The dataframe grid also uses
    them, so the comparison is an HTML table."""
    at = _page()

    assert not at.exception, at.exception
    charts = [e for e in _elements(at._tree) if getattr(e, "type", "") == "plotly_chart"]
    assert len(charts) == 3
    for chart in charts:
        assert chart.proto.theme == ""
        layout = json.loads(chart.proto.spec)["layout"]
        assert layout["paper_bgcolor"] == layout["plot_bgcolor"] == GRAPHITE["panel"]
    assert len(at.dataframe) == 0
    assert list(at.table[0].value.columns[:2]) == ["VaR", "CVaR"]
