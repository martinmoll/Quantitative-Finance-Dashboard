"""Behaviour tests for the Graphite shell: status bar, key row and command line."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import core.data_loader
import features

APP = str(Path(__file__).parent.parent / "dashboard" / "app.py")
US = "US (S&P 500 / Nasdaq)"
NO = "Norway (Oslo Børs)"
MONTHS = [f"2020-{m:02d}" for m in range(1, 13)] + ["2021-01"]
PERMNOS = list(range(10001, 10008))


def _panel():
    rng = np.random.default_rng(0)
    rows = [
        {"ym": ym, "permno": p, "sector": "Tech", "ret_1": rng.normal(0, 0.05),
         "y_xs": rng.normal(0, 0.05), "y_raw": rng.normal(0, 0.05),
         "Mkt_RF": 0.01, "rf_ff": 0.001}
        for ym in MONTHS for p in PERMNOS
    ]
    return pd.DataFrame(rows)


@pytest.fixture(autouse=True)
def fake_data(monkeypatch):
    """Data/ is not in git. Serve two fake datasets with one small panel."""
    monkeypatch.setattr(core.data_loader, "available_datasets",
                        lambda: {US: Path("fake_us.parquet"), NO: Path("fake_no.parquet")})
    monkeypatch.setattr(core.data_loader, "load_dataset", lambda **kw: _panel())
    monkeypatch.setattr(features, "precompute_features", lambda df: df)
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _app():
    return AppTest.from_file(APP, default_timeout=60).run()


def _text(at):
    return " ".join(m.value for m in at.markdown)


def _key(at, digit):
    return at.button(key=f"gr-key-{digit}")


def _result():
    rets = pd.Series([0.01, -0.02, 0.03], index=MONTHS[:3])
    return {"monthly_returns": rets}


def test_app_runs_and_shows_status_bar_figures():
    at = _app()

    assert not at.exception, at.exception
    text = _text(at)
    assert "HOME" in text
    assert "7" in text and "13" in text
    assert "2020-01" in text and "2021-01" in text
    assert "NO RUN" in text
    assert at.selectbox(key="active_region").value == US


def test_app_name_links_to_home():
    """Answer O2: the app name opens Home."""
    at = _app()

    # AppTest cannot click a page link. The browser check confirms that it opens Home.
    links = [e.proto for e in at.get("page_link")]
    assert [l.label for l in links if l.page_script_hash] == ["RMBI ALPHA"], links


@pytest.mark.parametrize("typed", ["bt", "4", " BT "])
def test_known_code_switches_page(typed):
    at = _app()
    at.text_input(key="gr-cmd").input(typed).run()

    assert not at.exception, at.exception
    text = _text(at)
    assert "No Backtest Results Yet" in text
    assert "Backtest Results" in text
    assert at.text_input(key="gr-cmd").value == ""


def test_unknown_code_shows_error_line():
    at = _app()
    at.text_input(key="gr-cmd").input("xyz").run()

    assert not at.exception, at.exception
    assert "UNKNOWN CODE: xyz" in _text(at)


def test_key_button_check_mark_follows_stage():
    at = _app()

    assert "✓" in _key(at, "0").label       # df is loaded
    assert "✓" not in _key(at, "3").label   # no backtest yet
    assert "✓" not in _key(at, "2").label   # page 2 has no stage

    at.session_state["backtest_result"] = _result()
    at.session_state["backtest_params"] = {"model_name": "HGB"}
    at.run()

    assert not at.exception, at.exception
    assert "✓" in _key(at, "3").label
    assert "HGB" in _text(at)
    assert "NO RUN" not in _text(at)


def test_current_page_key_is_primary():
    at = _app()
    assert _key(at, "4").proto.type == "secondary"
    at.text_input(key="gr-cmd").input("bt").run()
    assert _key(at, "4").proto.type == "primary"


def test_pending_region_is_applied_before_the_selector():
    """Page 0 stores _pending_region. The shell applies it before the selector exists."""
    at = _app()
    at.session_state["_pending_region"] = NO
    at.run()

    assert not at.exception, at.exception
    assert at.selectbox(key="active_region").value == NO


def test_returns_history_is_set():
    at = _app()

    hist = at.session_state["returns_history"]
    assert hist.shape == (len(MONTHS), len(PERMNOS))


@pytest.mark.parametrize("move", ["key", "command"])
def test_page_change_keeps_dataset_and_results(move):
    """st.switch_page clears widget state. The dataset choice and the backtest
    must survive a page change, or every key press resets them."""
    at = _app()
    at.selectbox(key="active_region").set_value(NO).run()
    at.session_state["backtest_result"] = _result()
    at.run()

    # Page 8 needs no data, so the fake panel cannot break the target page.
    if move == "key":
        _key(at, "8").click().run()
    else:
        at.text_input(key="gr-cmd").input("thry").run()

    assert not at.exception, at.exception
    assert at.selectbox(key="active_region").value == NO
    assert at.session_state["backtest_result"] is not None


def test_dataset_selector_is_in_the_status_bar():
    at = _app()

    assert not at.sidebar.selectbox
    assert at.main.selectbox(key="active_region").value == US


def test_returns_history_is_built_once_per_dataset(monkeypatch):
    """Risk B: the pivot runs inside the cache, not on every rerun."""
    import core.portfolio
    calls = []
    real = core.portfolio.build_returns_history
    monkeypatch.setattr(core.portfolio, "build_returns_history",
                        lambda df: calls.append(1) or real(df))
    at = _app()
    at.run()
    at.run()

    assert len(calls) == 1


def _rail_script():
    import streamlit as st
    from components.shell import render_rules_rail
    render_rules_rail(st)


def test_rules_rail_shows_run_settings_or_no_run():
    at = AppTest.from_function(_rail_script).run()
    assert not at.exception, at.exception
    assert "NO RUN" in _text(at)

    at.session_state["backtest_params"] = {
        "model_name": "HGB", "features": ["a", "b", "c"], "window_type": "rolling",
        "rolling_window": 60, "retrain_freq": 12, "K": 10, "K_short": 10,
        "construction_method": "equal_weight", "vol_tilt": 0.05, "regime_lookback": 6,
        "max_ivol_xs": None, "max_per_sector": 4, "hold_rank": 45, "cost_bps": 10.0,
    }
    at.run()
    text = _text(at)
    assert not at.exception, at.exception
    assert "NO RUN" not in text
    for shown in ("HGB", "rolling 60m", "equal_weight", "10.0", "—"):
        assert shown in text
    assert ">3<" in text and ">4<" in text  # three features, four per sector
    assert "KEEP IN TOP" in text and ">45<" in text


def test_shell_rules_outrank_the_graphite_page_rules():
    # The Graphite page CSS uses [stMain] [stMarkdownContainer] :is(p, ...):
    # specificity (0,2,1), and it comes later in the page. Each shell rule must
    # have one more attribute selector, so that it wins (the mono status bar).
    import re
    from components.shell import _SHELL_CSS
    selectors = [s.strip() for sel in re.findall(r"([^{}]+)\{[^{}]*\}", _SHELL_CSS.replace("<style>", ""))
                 for s in re.split(r",(?![^()]*\))", sel) if s.strip()]  # not commas in :is()
    assert selectors
    for s in selectors:
        assert s.startswith('[data-testid="stMain"] .st-key-gr-shell'), s


def test_status_bar_mdd_counts_loss_from_start_value():
    at = _app()
    at.session_state["backtest_result"] = {
        "monthly_returns": pd.Series([-0.10, 0.05], index=MONTHS[:2])}
    at.session_state["backtest_params"] = {"model_name": "HGB"}
    at.run()

    assert not at.exception, at.exception
    assert "MDD <span class=\"gr-neg\">-10.0%</span>" in _text(at)


@pytest.mark.parametrize("label", [US, NO])
def test_single_dataset_sets_active_region(monkeypatch, label):
    """With one dataset there is no selector. active_region must still name
    that dataset, or page 4 takes an Oslo book for a US book."""
    monkeypatch.setattr(core.data_loader, "available_datasets",
                        lambda: {label: Path("fake.parquet")})
    at = _app()

    assert not at.exception, at.exception
    assert not at.selectbox
    assert at.session_state["active_region"] == label
