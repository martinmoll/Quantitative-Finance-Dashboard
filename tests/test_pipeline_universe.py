"""Tests for the S&P 500 join months: universe, assembler and pipeline wiring."""
import numpy as np
import pandas as pd
import pytest

import pipeline
import pipeline.assembler as assembler
import pipeline.universe as universe


@pytest.fixture
def wiki(tmp_path, monkeypatch):
    """Serve a small Wikipedia table and use an empty cache. Returns the calls."""
    calls = []

    def fake_read(url):
        calls.append(url)
        return [pd.DataFrame({
            "Symbol": ["MMM", "BRK.B", "TSLA", "XYZ"],
            "Date added": ["1957-03-04", "2010-02-16", "2020-12-21", "unclear"],
        })]

    monkeypatch.setattr(universe, "_CACHE_DIR", tmp_path)
    monkeypatch.setattr(universe, "_read_wiki", fake_read)
    return calls


JOIN_MONTHS = {"MMM": "1957-03", "BRK-B": "2010-02", "TSLA": "2020-12"}


def test_join_months_from_wikipedia_and_from_cache(wiki):
    assert universe.get_sp500_join_months() == JOIN_MONTHS
    assert universe.get_sp500_join_months() == JOIN_MONTHS
    assert universe.get_sp500_tickers() == ["BRK-B", "MMM", "TSLA", "XYZ"]
    assert len(wiki) == 1  # the later calls read the cache


def test_old_one_column_cache_is_downloaded_again(wiki, tmp_path):
    (tmp_path / "sp500_tickers.csv").write_text("ticker\nOLD\n")
    assert universe.get_sp500_tickers() == ["BRK-B", "MMM", "TSLA", "XYZ"]
    assert universe.get_sp500_join_months() == JOIN_MONTHS
    assert len(wiki) == 1


@pytest.fixture
def tmp_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(assembler, "DATA_DIR", tmp_path)
    monkeypatch.setattr(assembler, "dataset_paths",
                        lambda region: (tmp_path / "d.parquet", tmp_path / "d.csv"))
    return tmp_path


def _panel(months, tickers=("TSLA", "UNK"), **cols):
    rows = [{"permno": i, "ticker": t, "ym": ym, "ret_1": 0.01 * i,
             "y_raw": np.nan, "y_xs": np.nan, "in_sp500": np.nan}
            for ym in months for i, t in enumerate(tickers, start=1)]
    return pd.DataFrame(rows).assign(**cols)


def _flags(df, permno):
    return df[df["permno"] == permno].set_index("ym")["in_sp500"]


def test_member_from_the_join_month_and_not_before(tmp_dataset):
    new = _panel(["2020-11", "2020-12", "2021-01"])
    out = assembler.append_to_dataset(new, join_months={"TSLA": "2020-12"})
    # A 1 in 2020-11 is knowledge of the future.
    assert _flags(out, 1).to_dict() == {"2020-11": 0.0, "2020-12": 1.0, "2021-01": 1.0}
    assert _flags(out, 2).isna().all()


def test_wrong_flag_in_old_months_is_corrected(tmp_dataset):
    _panel(["2020-10", "2020-11"], in_sp500=1).to_parquet(tmp_dataset / "d.parquet")
    assembler.append_to_dataset(_panel(["2020-12"]), join_months={"TSLA": "2020-12"})
    saved = pd.read_parquet(tmp_dataset / "d.parquet")
    assert _flags(saved, 1).to_dict() == {"2020-10": 0.0, "2020-11": 0.0, "2020-12": 1.0}
    assert _flags(saved, 2).isna().all()


def test_stock_that_left_the_index_keeps_its_months_before_the_join(tmp_dataset):
    months = {"TSLA": "2020-12"}
    assembler.append_to_dataset(_panel(["2020-11", "2020-12"]), join_months=months)
    # TSLA left the index: today's list has no join month for it.
    out = assembler.append_to_dataset(_panel(["2021-01"]), join_months={"UNK": "2020-01"})
    assert _flags(out, 1)["2020-11"] == 0.0


def test_old_rows_without_ticker_and_no_join_months_are_unknown(tmp_dataset):
    old = _panel(["2020-11"], in_sp500=1).drop(columns="ticker")
    old.to_parquet(tmp_dataset / "d.parquet")
    out = assembler.append_to_dataset(_panel(["2020-12"]), join_months={"TSLA": "2020-12"})
    assert _flags(out, 1).isna()["2020-11"]
    assert _flags(out, 1)["2020-12"] == 1.0

    out = assembler.append_to_dataset(_panel(["2021-01"]))
    assert out["in_sp500"].isna().all()


def test_assemble_month_does_not_claim_membership():
    feats = pd.DataFrame({"ticker": ["A", "B"], "ym": "2020-12", "ret_1": [0.1, 0.2]})
    out = assembler.assemble_month(feats, None, feats, pd.DataFrame(), pd.DataFrame(),
                                   ticker_to_permno={"A": 1, "B": 2})
    assert out["in_sp500"].isna().all()


@pytest.mark.parametrize("region, name, expected", [
    ("US", "S&P 500", {"TSLA": "2020-12"}),
    ("US", "Nasdaq-100", {"TSLA": "2020-12"}),
    ("NO", "Oslo Børs", None),
])
def test_run_pipeline_passes_join_months_for_us_only(monkeypatch, region, name, expected):
    from pipeline.features import (fundamental_features, macro_features,
                                   peer_features, price_features)
    from pipeline.fetchers import factors, fundamentals, macro, market, prices

    feats = _panel(["2020-12"])
    empty = lambda *a, **k: pd.DataFrame()
    got = {}

    def fake_append(new_data, region="US", join_months=None):
        got["join_months"] = join_months
        return new_data

    monkeypatch.setattr(pipeline, "ensure_cache_dirs", lambda: None)
    monkeypatch.setattr(universe, "get_tickers", lambda u: ["TSLA"])
    monkeypatch.setattr(universe, "get_sp500_join_months",
                        lambda: {"TSLA": "2020-12"}, raising=False)
    monkeypatch.setattr(prices, "fetch_prices", empty)
    monkeypatch.setattr(market, "fetch_market_daily", empty)
    monkeypatch.setattr(market, "fetch_capm_factors", empty)
    monkeypatch.setattr(factors, "fetch_factors", empty)
    monkeypatch.setattr(macro, "fetch_macro", empty)
    monkeypatch.setattr(fundamentals, "fetch_fundamentals",
                        lambda *a, **k: {"TSLA": {"income": None}})
    monkeypatch.setattr(price_features, "compute_price_features", lambda *a: feats)
    monkeypatch.setattr(fundamental_features, "compute_fundamental_features", empty)
    monkeypatch.setattr(peer_features, "compute_peer_features", empty)
    monkeypatch.setattr(macro_features, "compute_macro_features", empty)
    monkeypatch.setattr(assembler, "assemble_month", lambda **k: feats)
    monkeypatch.setattr(assembler, "append_to_dataset", fake_append)

    result = pipeline.run_pipeline(universe=name, region=region)

    assert result.success, result.error
    assert got["join_months"] == expected
