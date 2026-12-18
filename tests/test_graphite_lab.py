"""The Alpha Model Lab page (page 3) uses the Graphite theme (ticket T7)."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PAGE = str(Path(__file__).parent.parent / "dashboard" / "pages" / "3_Alpha_Model_Lab.py")
NAVY_HEX = ["#0B375D", "#4FC3E8", "#AFC6DD", "#7C97B4", "#1C6299", "#195379"]
MONTHS = [f"{y}-{m:02d}" for y in range(2008, 2020) for m in range(1, 13)]


def _df():
    return pd.DataFrame(
        [(p, ym) for ym in MONTHS for p in (1, 2, 3)], columns=["permno", "ym"],
    )


def _page(df=None, params=None):
    at = AppTest.from_file(PAGE, default_timeout=120)
    if df is not None:
        at.session_state["df"] = df
    if params is not None:
        at.session_state["backtest_params"] = params
    return at.run()


def _html(at):
    return " ".join(m.value for m in at.markdown).upper()


@pytest.mark.parametrize("df", [None, _df()], ids=["no-data", "data"])
def test_page_runs_without_navy_or_sidebar(df):
    at = _page(df)

    assert not at.exception, at.exception
    html = _html(at)
    for hex_ in NAVY_HEX:
        assert hex_ not in html
    assert len(at.sidebar.children) == 0


def test_controls_keep_their_labels_and_defaults():
    at = _page(_df())

    assert not at.exception, at.exception
    labels = {w.label: w.value for w in list(at.selectbox) + list(at.slider) + list(at.checkbox)}
    assert labels["OOS Start"] == "2016-07"
    assert labels["Retrain Every (months)"] == 12
    assert labels["K (stocks)"] == 10
    assert labels["Transaction cost (bps, one way)"] == 10
    assert labels["Cap idiosyncratic volatility (recommended)"] is True
    assert [b.label for b in at.button][:2] == ["Run Backtest", "Pin Config"]


def test_rules_rail_shows_the_run_settings():
    at = _page(_df(), params={"model_name": "HGB", "K": 10, "K_short": 10, "cost_bps": 15})

    assert not at.exception, at.exception
    html = _html(at)
    assert "RULES IN FORCE" in html
    assert "HGB" in html
