"""The Alpha Model Lab page (page 3) uses the Graphite theme (ticket T7)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PAGE = str(Path(__file__).parent.parent / "dashboard" / "views" / "3_Alpha_Model_Lab.py")
NAVY_HEX = ["#0B375D", "#4FC3E8", "#AFC6DD", "#7C97B4", "#1C6299", "#195379"]
MONTHS = [f"{y}-{m:02d}" for y in range(2008, 2020) for m in range(1, 13)]
HOLD_BOX = "Keep a stock while it stays in the top N"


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


def _feature_df():
    rng = np.random.default_rng(0)
    rows = [(p, ym, f"S{p % 3}") for ym in MONTHS for p in range(1, 31)]
    df = pd.DataFrame(rows, columns=["permno", "ym", "sector"])
    for col in ("ret_1_xs", "ret_2_12_xs", "bm_xs", "ivol_xs"):
        df[col] = rng.normal(size=len(df))
    df["y_xs"] = rng.normal(size=len(df))
    df["y_raw"] = df["y_xs"] * 0.05
    df["ret_1"] = df["y_raw"]
    return df


def test_rules_rail_shows_the_new_run_after_run_backtest(tmp_path, monkeypatch):
    """The rail is drawn in the same run that sets backtest_params. It must show
    the new run, not "NO RUN", without one more rerun."""
    import cache_manager
    # Keep the run out of the real cache folder.
    monkeypatch.setattr(cache_manager, "PRED_DIR", tmp_path / "predictions")
    monkeypatch.setattr(cache_manager, "PORT_DIR", tmp_path / "portfolios")
    at = _page(_feature_df())
    next(s for s in at.selectbox if s.label == "Model").set_value("Ridge")
    next(b for b in at.button if b.label == "Run Backtest").click()
    at.run()

    assert not at.exception, at.exception
    assert at.session_state["backtest_params"]["model_name"] == "Ridge"
    rail = next(m.value for m in at.markdown if "RULES IN FORCE" in m.value)
    assert "NO RUN" not in rail
    assert "Ridge" in rail


def test_hold_rule_reaches_the_run_and_the_cache_key(tmp_path, monkeypatch):
    """With the box on, the slider value goes into the run. With the box off, the
    same page makes a different book, not the cached one."""
    import cache_manager
    monkeypatch.setattr(cache_manager, "PRED_DIR", tmp_path / "predictions")
    monkeypatch.setattr(cache_manager, "PORT_DIR", tmp_path / "portfolios")
    at = _page(_feature_df())
    next(s for s in at.selectbox if s.label == "Model").set_value("Ridge")
    next(b for b in at.button if b.label == "Run Backtest").click()
    at.run()

    assert not at.exception, at.exception
    assert at.session_state["backtest_params"]["hold_rank"] == 50
    kept = at.session_state["backtest_result"]["turnover"].mean()

    next(c for c in at.checkbox if c.label == HOLD_BOX).uncheck()
    next(b for b in at.button if b.label == "Run Backtest").click()
    at.run()

    assert not at.exception, at.exception
    assert at.session_state["backtest_params"]["hold_rank"] is None
    assert not [s for s in at.slider if s.label == "Keep while in the top"]
    assert kept < at.session_state["backtest_result"]["turnover"].mean()


def test_hold_slider_is_valid_at_the_largest_book():
    at = _page(_df())
    next(s for s in at.slider if s.label == "K (stocks)").set_value(50).run()

    assert not at.exception, at.exception
    hold = next(s for s in at.slider if s.label == "Keep while in the top")
    assert (hold.min, hold.value, hold.max) == (50, 50, 200)


@pytest.mark.parametrize("in_sp500", [None, 1], ids=["no-column", "all-ones"])
def test_dataset_without_join_dates_shows_a_warning(in_sp500):
    df = _df()
    if in_sp500 is not None:
        df["in_sp500"] = in_sp500
    at = _page(df)

    assert not at.exception, at.exception
    assert [w.value for w in at.warning if "no index join dates" in w.value]


def test_unknown_join_dates_show_the_number_of_stocks():
    df = _df()
    df["in_sp500"] = df["permno"].map({1: 1.0, 2: np.nan, 3: np.nan})
    at = _page(df)

    assert not at.exception, at.exception
    assert len(at.warning) == 1
    assert "2 of 3 stocks" in at.warning[0].value


def test_known_join_dates_show_no_warning():
    df = _df()
    df["in_sp500"] = 1.0
    df.loc[(df["permno"] == 3) & (df["ym"] < "2015-01"), "in_sp500"] = 0.0
    at = _page(df)

    assert not at.exception, at.exception
    assert len(at.warning) == 0
