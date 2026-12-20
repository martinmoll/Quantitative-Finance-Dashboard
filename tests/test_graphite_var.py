"""AppTests for the VaR & Tail Risk page on the Graphite theme (ticket T11)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from components.theme import GRAPHITE

PAGE = str(Path(__file__).parent.parent / "dashboard" / "views" / "7_VaR_Tail_Risk.py")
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


def _page_with_returns(values):
    at = AppTest.from_file(PAGE, default_timeout=120)
    rets = pd.Series(values, index=[f"{2010 + i // 12}-{i % 12 + 1:02d}" for i in range(len(values))])
    held = pd.DataFrame({"permno": [10001, 10002, 10003, 10004], "weight": [0.3, 0.3, -0.2, -0.2]})
    at.session_state["backtest_result"] = {"monthly_returns": rets, "holdings": {rets.index[-1]: held}}
    at.session_state["pinned_configs"] = []
    return at.run()


def _card(at, label):
    return next(m.value for m in at.markdown if f">{label}<" in m.value)


def test_sortino_uses_downside_deviation():
    """Repeated [3%, -2%, 4%, -2%, 5%, -2%]: all losses are equal, so the std of
    the losses is 0. Downside deviation is sqrt(0.0002), so Sortino is 2.45."""
    at = _page_with_returns([0.03, -0.02, 0.04, -0.02, 0.05, -0.02] * 10)

    assert not at.exception, at.exception
    assert ">2.45<" in _card(at, "Sortino Ratio")


def test_monte_carlo_cards_show_dash_below_24_months():
    at = _page_with_returns(list(np.random.default_rng(0).normal(0.01, 0.04, 12)))

    assert not at.exception, at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "nan%" not in html
    for label in ["Monte Carlo VaR", "Monte Carlo CVaR"]:
        card = _card(at, label)
        assert ">—<" in card and "&lt; 24 months" in card, card
    table = at.table[0].value
    assert table.loc["Monte Carlo", "VaR"] == "—"
    assert table.loc["Cornish-Fisher", "CVaR"] == "—"


def test_monte_carlo_cvar_shows_dash_for_heavy_tailed_fit():
    """Cauchy returns give a t fit with df <= 2, so the CVaR is NaN by design."""
    at = _page_with_returns(list(np.random.default_rng(0).standard_cauchy(60) * 0.01))

    assert not at.exception, at.exception
    card = _card(at, "Monte Carlo CVaR")
    assert ">—<" in card and "df ≤ 2" in card, card
    assert "nan%" not in " ".join(m.value for m in at.markdown)


def test_decomposition_axis_is_categorical():
    """Permnos as text look like numbers to Plotly, so the axis must be a category axis."""
    at = _page()

    assert not at.exception, at.exception
    charts = [e for e in _elements(at._tree) if getattr(e, "type", "") == "plotly_chart"]
    decomp = next(c for c in charts if "Component VaR" in c.proto.spec)
    assert json.loads(decomp.proto.spec)["layout"]["xaxis"]["type"] == "category"


CASH_NOTE = "Current book is cash (regime filter off or too few names): no positions."


def _cash_result():
    """The last month is cash; the month before it has a book."""
    out = _result()
    held = out["holdings"].pop(MONTHS[-1])
    out["holdings"][MONTHS[-2]] = held
    out["cash"] = pd.Series([False] * (len(MONTHS) - 1) + [True], index=MONTHS)
    return out


def test_cash_last_month_shows_cash_note_in_decomposition():
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.session_state["backtest_result"] = _cash_result()
    at.session_state["pinned_configs"] = []
    at.run()

    assert not at.exception, at.exception
    assert any(CASH_NOTE in i.value for i in at.info)
    assert not any("Component VaR" in c.proto.spec for c in at.get("plotly_chart"))


def test_old_result_without_cash_flag_keeps_component_var():
    at = _page()

    assert not at.exception, at.exception
    assert not any(CASH_NOTE in i.value for i in at.info)
    assert any("Component VaR" in c.proto.spec for c in at.get("plotly_chart"))
