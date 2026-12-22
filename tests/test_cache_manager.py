import pandas as pd
import cache_manager as cache


def _panel(permnos, n_months=3):
    rows = []
    for i in range(n_months):
        for p in permnos:
            rows.append({"ym": f"2020-{i + 1:02d}", "permno": p})
    return pd.DataFrame(rows)


def test_dataset_fingerprint_stable():
    df = _panel([1, 2, 3])
    assert cache.dataset_fingerprint(df) == cache.dataset_fingerprint(df.copy())


def test_dataset_fingerprint_changes_with_universe():
    a = _panel([1, 2, 3])
    b = _panel([1, 2, 4])  # different permno set (different universe)
    assert cache.dataset_fingerprint(a) != cache.dataset_fingerprint(b)


def test_dataset_fingerprint_changes_with_rows():
    a = _panel([1, 2, 3], n_months=3)
    b = _panel([1, 2, 3], n_months=4)  # more history
    assert cache.dataset_fingerprint(a) != cache.dataset_fingerprint(b)


def test_prediction_key_includes_dataset():
    base = dict(model_type="HGB", model_params={"depth": 4}, retrain_every=12,
                feature_cols=["a", "b"], window_type="expanding", auto_tune=False)
    k1 = cache.prediction_key(**base, data_fingerprint="aaaa")
    k2 = cache.prediction_key(**base, data_fingerprint="bbbb")
    assert k1 != k2


def test_prediction_key_includes_oos_start_and_window():
    # Both change the walk-forward output, so both must change the cache key.
    base = dict(model_type="HGB", model_params={"depth": 4}, retrain_every=12,
                feature_cols=["a", "b"], window_type="rolling")
    k_2015 = cache.prediction_key(**base, oos_start="2015-01", rolling_window=60)
    k_2021 = cache.prediction_key(**base, oos_start="2021-01", rolling_window=60)
    k_win36 = cache.prediction_key(**base, oos_start="2015-01", rolling_window=36)
    assert k_2015 != k_2021    # different OOS start -> different key
    assert k_2015 != k_win36   # different rolling window -> different key


def test_fingerprint_changes_when_index_join_dates_are_added():
    """The rebuild keeps the same rows, but the backtest result changes."""
    old = pd.DataFrame({"permno": [1, 2], "ym": ["2020-01"] * 2, "in_sp500": [1, 1]})
    new = old.assign(in_sp500=[1, 0])
    assert cache.dataset_fingerprint(old) != cache.dataset_fingerprint(new)


def test_fingerprint_changes_when_only_a_feature_value_changes():
    """A rebuild with corrected features has the same rows, stocks and months."""
    old = _panel([1, 2]).assign(log_me_xs=0.0)
    new = old.assign(log_me_xs=[0.0] * 5 + [1.0])
    assert cache.dataset_fingerprint(old) != cache.dataset_fingerprint(new)
