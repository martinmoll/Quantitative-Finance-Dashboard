"""The Factor Analysis page in the Graphite theme (docs/specs/graphite-ui.md, T6)."""

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from components.theme import GRAPHITE
from core.data_loader import compute_market_monthly

PAGE = str(Path(__file__).parent.parent / "dashboard" / "views" / "2_Factor_Analysis.py")
NAVY_HEX = ["#0B375D", "#4FC3E8", "#AFC6DD", "#7C97B4", "#1C6299", "#195379"]
NAVY_PRIMARY_RGB = "79,195,232"


def _page(sample_panel, ff5):
    if "ret_1" not in sample_panel.columns:  # the real dataset always has it
        sample_panel = sample_panel.assign(ret_1=sample_panel["y_raw"])
    at = AppTest.from_file(PAGE, default_timeout=60)
    at.session_state["df"] = sample_panel
    at.session_state["market_monthly"] = compute_market_monthly(sample_panel)
    at.session_state["ff5_factors"] = ff5
    return at.run()


def _output(at):
    """All page HTML and the JSON of every Plotly chart, in upper case."""
    html = " ".join(m.value for m in at.markdown)
    figs = " ".join(c.proto.spec for c in at.get("plotly_chart"))
    return (html + figs).upper()


@pytest.mark.parametrize("with_ff5", [False, True], ids=["capm", "ff5"])
def test_page_runs_in_graphite_with_no_navy_and_no_sidebar(sample_panel, sample_ff5, with_ff5):
    at = _page(sample_panel, sample_ff5 if with_ff5 else None)

    assert not at.exception, at.exception
    assert any("background-color: #121417" in m.value for m in at.markdown)  # Graphite CSS is injected
    assert len(at.sidebar.children) == 0
    out = _output(at)
    for navy in NAVY_HEX:
        assert navy.upper() not in out, navy
    assert NAVY_PRIMARY_RGB not in out
    # The rolling beta chart uses the "graphite" template: panel background.
    figs = " ".join(c.proto.spec for c in at.get("plotly_chart"))
    assert figs and GRAPHITE["panel"].upper() in figs.upper()


def test_stock_list_follows_the_sector_filter(sample_panel):
    at = _page(sample_panel, None)
    sector = next(s for s in at.selectbox if s.label == "Filter by Sector")
    stock = next(s for s in at.selectbox if s.label == "Stock (permno)")
    assert sector.value == "All"
    assert len(stock.options) == sample_panel["permno"].nunique()

    sector.set_value("Tech").run()

    assert not at.exception, at.exception
    stock = next(s for s in at.selectbox if s.label == "Stock (permno)")
    tech = sample_panel.loc[sample_panel["sector"] == "Tech", "permno"].unique()
    assert sorted(int(o) for o in stock.options) == sorted(tech)


def test_regression_uses_the_return_of_the_same_month(sample_panel, sample_ff5):
    """y_raw under label m is the return over m+1, but the factors under m are
    over m. The page must regress ret_1 (the return over m) on them."""
    mkt = (sample_ff5["Mkt-RF"] + sample_ff5["RF"]).rename("mkt")
    panel = sample_panel.join(mkt, on="ym")
    panel["ret_1"] = np.where(panel["permno"] == 10001, panel["mkt"], panel["y_raw"])
    at = _page(panel.drop(columns="mkt"), sample_ff5)

    assert not at.exception, at.exception
    r2 = next(m.value for m in at.markdown if "R²" in m.value and "Adj" not in m.value)
    assert "1.0000" in r2, r2
