import numpy as np
import pandas as pd
import pytest
from core.backtest import run_walk_forward, BacktestResult
from core.models import get_model, get_default_params


def test_backtest_result_dataclass():
    from dataclasses import fields
    names = {f.name for f in fields(BacktestResult)}
    assert "predictions" in names
    assert "feature_importance" in names
    assert "train_dates" in names
    assert "model_params" in names
    assert "tuned_params" in names


def test_run_walk_forward_expanding(sample_panel):
    feature_cols = ["ret_1_xs", "ret_2_12_xs", "bm_xs", "vol_12m_xs", "sue_xs"]
    model = get_model("Lasso", {"cv": 3, "max_iter": 1000})
    result = run_walk_forward(
        data=sample_panel,
        model=model,
        feature_cols=feature_cols,
        oos_start="2015-01",
        retrain_freq=6,
        window_type="expanding",
    )
    assert isinstance(result, BacktestResult)
    assert len(result.predictions) > 0
    assert all(m >= "2015-01" for m in result.predictions.keys())


def test_run_walk_forward_rolling(sample_panel):
    feature_cols = ["ret_1_xs", "ret_2_12_xs", "bm_xs"]
    model = get_model("Lasso", {"cv": 3, "max_iter": 1000})
    result = run_walk_forward(
        data=sample_panel,
        model=model,
        feature_cols=feature_cols,
        oos_start="2015-01",
        retrain_freq=6,
        window_type="rolling",
        rolling_window=36,
    )
    assert isinstance(result, BacktestResult)
    assert len(result.predictions) > 0


@pytest.mark.parametrize("window_type", ["expanding", "rolling"])
def test_no_lookahead(sample_panel, monkeypatch, window_type):
    """Each fit at retrain month m may only see months strictly before m."""
    import core.backtest as bt

    fitted_on = []
    real_fit = bt._fit_model

    def spy_fit(model, train, feature_cols):
        fitted_on.append(set(train["ym"]))
        return real_fit(model, train, feature_cols)

    monkeypatch.setattr(bt, "_fit_model", spy_fit)
    model = get_model("Lasso", {"cv": 3, "max_iter": 1000})
    result = run_walk_forward(
        data=sample_panel,
        model=model,
        feature_cols=["ret_1_xs", "bm_xs"],
        oos_start="2015-01",
        retrain_freq=6,
        window_type=window_type,
        rolling_window=36,
    )

    assert result.train_dates == ["2015-01", "2015-07"]
    assert len(fitted_on) == len(result.train_dates)
    for retrain_month, months in zip(result.train_dates, fitted_on):
        assert max(months) < retrain_month
    for m in result.predictions:
        assert m >= "2015-01"


def test_auto_tune(sample_panel):
    feature_cols = ["ret_1_xs", "ret_2_12_xs", "bm_xs", "vol_12m_xs", "sue_xs"]
    model = get_model("HGB", get_default_params("HGB"))
    result = run_walk_forward(
        data=sample_panel,
        model=model,
        feature_cols=feature_cols,
        oos_start="2015-01",
        retrain_freq=12,
        window_type="expanding",
        auto_tune=True,
    )
    assert isinstance(result, BacktestResult)
    assert len(result.predictions) > 0
    assert isinstance(result.tuned_params, dict)


# --- fabricated-zero guard --------------------------------------------------
# X = train[feature_cols].fillna(0.0), and feature_cols was filtered on column
# *existence* only. An all-NaN column therefore entered every fit as a column
# of constant zeros, which for a cross-sectionally standardized feature reads
# as "exactly average" for every stock. At the first Tier 1 retrain 33 of 52
# feature columns were constant like this.

def _panel_with(sample_panel, **cols):
    panel = sample_panel.copy()
    for name, value in cols.items():
        panel[name] = value
    return panel


def _fitted_features(result):
    assert result.feature_importance is not None
    return set(result.feature_importance.index)


def _run(panel, feature_cols, **kw):
    return run_walk_forward(
        data=panel, model=get_model("Lasso", {"cv": 3, "max_iter": 1000}),
        feature_cols=feature_cols, oos_start="2015-01", retrain_freq=6,
        **kw,
    )


def test_all_nan_column_never_reaches_the_fit(sample_panel):
    panel = _panel_with(sample_panel, dead_xs=np.nan)
    result = _run(panel, ["ret_1_xs", "bm_xs", "dead_xs"])
    assert "dead_xs" not in _fitted_features(result)
    assert "ret_1_xs" in _fitted_features(result)


def test_constant_column_never_reaches_the_fit(sample_panel):
    """Zero variance, no missing values — still no information to split on."""
    panel = _panel_with(sample_panel, flat_xs=0.7)
    result = _run(panel, ["ret_1_xs", "flat_xs"])
    assert "flat_xs" not in _fitted_features(result)


def test_the_guard_is_point_in_time(sample_panel):
    """A column that is dead early and real later must be used once it is real.

    The fundamentals block behaves exactly this way: empty until 2025, real
    after. A guard applied to the whole panel would keep it out forever.
    """
    panel = sample_panel.copy()
    late = panel["ym"] >= "2015-01"
    panel["late_xs"] = np.where(late, np.random.RandomState(0).randn(len(panel)),
                                np.nan)
    early = _run(panel, ["ret_1_xs", "late_xs"], oos_start_ignored=None) \
        if False else None
    result = _run(panel, ["ret_1_xs", "late_xs"])
    # The last retrain trains on months that include the live period.
    assert "late_xs" in _fitted_features(result)


def test_predictions_still_produced_when_columns_are_dropped(sample_panel):
    """The fit and the predict frame must agree on columns after filtering."""
    panel = _panel_with(sample_panel, dead_xs=np.nan, flat_xs=1.0)
    result = _run(panel, ["ret_1_xs", "bm_xs", "dead_xs", "flat_xs"])
    assert len(result.predictions) > 0
    for frame in result.predictions.values():
        assert frame["pred"].notna().all()


def test_a_window_with_nothing_informative_skips_the_retrain(sample_panel):
    """Reachable from the UI: the "Value only" preset is bm/ep/cfp/sp, and the
    fundamentals block is empty before 2025. Fitting on no columns raises, so
    skip the retrain the way a too-short training window is skipped."""
    panel = _panel_with(sample_panel, dead_a_xs=np.nan, dead_b_xs=np.nan)
    result = _run(panel, ["dead_a_xs", "dead_b_xs"])
    assert result.predictions == {}
    assert result.train_dates == []


# --- Fama-MacBeth in the walk-forward -----------------------------------------
# run_walk_forward fitted on train[feature_cols], which has no "ym" column. The
# model then had no months to group by and set every slope to 0, so it predicted
# a constant 0 for every stock.

def test_fama_macbeth_walk_forward_learns_the_slope(sample_panel):
    panel = sample_panel.copy()
    rng = np.random.default_rng(1)
    panel["y_xs"] = 0.5 * panel["ret_1_xs"] + 0.1 * rng.normal(size=len(panel))
    result = run_walk_forward(
        data=panel, model=get_model("FamaMacBeth", {}), feature_cols=["ret_1_xs"],
        oos_start="2015-01", retrain_freq=12,
    )
    preds = pd.concat(
        [p.assign(ym=m) for m, p in result.predictions.items()]
    ).merge(panel[["ym", "permno", "ret_1_xs"]], on=["ym", "permno"])
    assert preds["pred"].std() > 0
    slope = np.polyfit(preds["ret_1_xs"], preds["pred"], 1)[0]
    assert slope == pytest.approx(0.5, abs=0.05)


# --- auto-tune keeps the user's other hyperparameters -------------------------
# The tuned model was built from the grid point alone, so every hyperparameter
# that is not on the grid fell back to its default.

def test_auto_tune_keeps_non_grid_params(sample_panel, monkeypatch):
    import core.backtest as bt
    monkeypatch.setattr(bt, "_tune_hyperparams", lambda *a, **k: {"max_depth": 3})
    params = {**get_default_params("HGB"), "max_iter": 50, "l2_regularization": 0.7}
    result = run_walk_forward(
        data=sample_panel, model=get_model("HGB", params),
        feature_cols=["ret_1_xs", "bm_xs"], oos_start="2015-01", retrain_freq=12,
        auto_tune=True,
    )
    assert result.model_params["max_depth"] == 3
    assert result.model_params["max_iter"] == 50
    assert result.model_params["l2_regularization"] == 0.7


def test_auto_tune_scores_each_grid_point_with_the_users_other_params(sample_panel, monkeypatch):
    import core.backtest as bt
    import core.models as models
    seen = []

    def recording_get_model(name, params):
        seen.append(dict(params))
        return models.RidgeModel()

    monkeypatch.setattr(models, "get_model", recording_get_model)
    params = {**get_default_params("HGB"), "max_iter": 50}
    bt._tune_hyperparams(models.HGBModel(**params), sample_panel, ["ret_1_xs", "bm_xs"])
    assert seen
    assert all(p["max_iter"] == 50 for p in seen)


# --- auto-tune skips NaN folds -----------------------------------------------
# A fold where the model predicts a constant has a NaN Spearman IC. The mean
# over folds must skip it, or the combo can never win.

def test_auto_tune_mean_ic_skips_constant_fold(monkeypatch):
    import core.models
    from core.backtest import _tune_hyperparams

    rng = np.random.default_rng(0)
    months = [f"{2010 + i // 12}-{i % 12 + 1:02d}" for i in range(48)]
    train = pd.DataFrame([
        {"ym": m, "permno": p, "f": rng.normal(), "y_xs": 0.0, "y_raw": 0.0}
        for m in months for p in range(30)
    ])
    train["y_raw"] = train["f"] + rng.normal(0, 0.1, len(train))
    train["y_xs"] = train["y_raw"]

    calls = {"good_once_flat": 0}

    class Fake:
        def __init__(self, kind):
            self.kind = kind

        def get_params(self):
            return {"model_type": "FAKE"}

        def fit(self, X, y):
            return self

        def predict(self, X):
            if self.kind == "good_once_flat":
                calls["good_once_flat"] += 1
                if calls["good_once_flat"] == 1:
                    return np.zeros(len(X))
                return X["f"].values
            return X["f"].values + rng.normal(0, 3.0, len(X))

    monkeypatch.setattr(core.models, "get_hp_grid",
                        lambda name: {"kind": ["good_once_flat", "noisy"]})
    monkeypatch.setattr(core.models, "get_model", lambda name, params: Fake(params["kind"]))

    best = _tune_hyperparams(Fake("noisy"), train, ["f"])
    assert best == {"kind": "good_once_flat"}


# --- Point-in-time index membership -----------------------------------------
# The panel holds today's S&P 500 members for all past months. A row with
# in_sp500 == 0 is a month before the stock joined the index: nobody could pick
# it from the index then, so it must not train the model or be predicted.


def test_walk_forward_uses_no_stock_before_it_joined_the_index(sample_panel, monkeypatch):
    import core.backtest as bt

    panel = sample_panel.copy()
    late = panel["permno"].unique()[0]
    unknown = panel["permno"].unique()[1]
    months = sorted(panel["ym"].unique())
    oos, join = months[-12], months[-6]
    panel["in_sp500"] = 1.0
    panel.loc[(panel["permno"] == late) & (panel["ym"] < join), "in_sp500"] = 0.0
    panel.loc[panel["permno"] == unknown, "in_sp500"] = np.nan

    trained = []
    real_fit = bt._clone_and_fit

    def spy(model, train, cols):
        trained.append(train)
        return real_fit(model, train, cols)

    monkeypatch.setattr(bt, "_clone_and_fit", spy)
    from core.models import get_model
    features = [c for c in panel.columns if c.endswith("_xs") and c != "y_xs"]
    result = run_walk_forward(
        data=panel, model=get_model("Ridge", {"alpha": 1.0}), feature_cols=features,
        oos_start=oos, retrain_freq=3,
    )

    assert len(trained) == 4
    for train in trained:
        assert (train["ym"][train["permno"] == late] >= join).all()
        assert unknown in set(train["permno"])  # unknown join date: kept
    held = {m for m, p in result.predictions.items() if late in set(p["permno"])}
    assert held == {m for m in months if m >= join}
    assert all(unknown in set(p["permno"]) for p in result.predictions.values())
