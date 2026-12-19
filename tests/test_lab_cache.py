"""Page 3: a cached run must restore what a fresh run sets."""

import cache_manager
from streamlit.testing.v1 import AppTest

from test_graphite_lab import PAGE, _feature_df


def _run_ridge(at):
    next(s for s in at.selectbox if s.label == "Model").set_value("Ridge")
    next(b for b in at.button if b.label == "Run Backtest").click()
    at.run()
    assert not at.exception, at.exception


def test_cached_run_restores_importance_dates_and_clears_tuned_params(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_manager, "PRED_DIR", tmp_path / "predictions")
    monkeypatch.setattr(cache_manager, "PORT_DIR", tmp_path / "portfolios")
    df = _feature_df()

    fresh = AppTest.from_file(PAGE, default_timeout=120)
    fresh.session_state["df"] = df
    fresh.run()
    _run_ridge(fresh)
    importance = fresh.session_state["backtest_feature_importance"]
    dates = fresh.session_state["backtest_train_dates"]
    assert importance is not None and dates

    cached = AppTest.from_file(PAGE, default_timeout=120)
    cached.session_state["df"] = df
    cached.session_state["backtest_tuned_params"] = {"2017-01": {"max_depth": 3}}
    cached.run()
    _run_ridge(cached)
    assert cached.session_state["backtest_feature_importance"].equals(importance)
    assert cached.session_state["backtest_train_dates"] == dates
    assert cached.session_state["backtest_tuned_params"] == {}
