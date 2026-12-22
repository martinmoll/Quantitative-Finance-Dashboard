"""Tests for the share history: split basis, fetchers and pipeline wiring."""
import logging

import numpy as np
import pandas as pd
import pytest

import pipeline
from pipeline import assembler, universe
from pipeline.features.shares import shares_on_price_basis
from pipeline.fetchers import factors, fundamentals, macro, market, prices


def _series(*pairs, tz="America/New_York"):
    return pd.Series([float(v) for _, v in pairs],
                     index=pd.DatetimeIndex([d for d, _ in pairs], tz=tz))


def test_a_count_before_a_split_is_multiplied_by_the_ratio():
    """The price is on today's basis, so a count before a 4:1 split needs x4."""
    out = shares_on_price_basis(
        _series(("2019-01-10", 100), ("2021-01-10", 440)),
        _series(("2020-01-15", 4)))
    assert out.index.tz is None
    assert out.to_dict() == {pd.Timestamp("2019-01-10"): 400.0,
                             pd.Timestamp("2021-01-10"): 440.0}


def test_reverse_split():
    out = shares_on_price_basis(
        _series(("2019-01-10", 1000), ("2020-02-10", 1000), ("2020-06-10", 101)),
        _series(("2020-01-15", 0.1)))
    assert out.tolist() == pytest.approx([100, 100, 101])


def test_counts_that_change_basis_late_are_repaired():
    """AAPL 2020: Yahoo gave the old count for weeks after the 4:1 split."""
    out = shares_on_price_basis(
        _series(("2020-08-03", 4275), ("2020-08-31", 4275), ("2020-10-20", 4250),
                ("2020-10-23", 17001)),
        _series(("2020-08-31", 4)))
    assert out.tolist() == [17100, 17100, 17000, 17001]


def test_a_count_multiplied_twice_is_repaired():
    """TSLA 2022: the count was multiplied by the 3:1 ratio two times."""
    out = shares_on_price_basis(
        _series(("2022-07-25", 1044), ("2022-08-25", 9399), ("2022-10-24", 3158)),
        _series(("2022-08-25", 3)))
    assert out.tolist() == pytest.approx([3132, 3133, 3158])


def test_a_spin_off_ratio_does_not_cause_a_repair():
    """The product uses a ratio of 1.281, but a real change in the count near
    1.281 must stay."""
    out = shares_on_price_basis(
        _series(("2023-01-10", 100), ("2023-04-10", 128), ("2023-05-10", 100)),
        _series(("2023-04-04", 1.281)))
    assert out.tolist() == pytest.approx([128.1, 128, 100])


def test_a_count_on_the_split_day_is_on_the_new_basis():
    out = shares_on_price_basis(
        _series(("2020-01-15", 400)), _series(("2020-01-15", 4)))
    assert out.tolist() == [400]


def test_a_split_more_than_a_year_away_does_not_cause_a_repair():
    out = shares_on_price_basis(
        _series(("2018-01-10", 100), ("2018-06-10", 200)),
        _series(("2020-01-15", 2)))
    assert out.tolist() == [200, 400]


def test_a_real_share_issue_near_a_split_stays():
    """+25% near a 3:2 split and +45% near a 2:1 split are real changes. The
    repaired value would also be far from the previous count."""
    out = shares_on_price_basis(
        _series(("2020-02-10", 100), ("2020-05-10", 125)), _series(("2020-01-15", 1.5)))
    assert out.tolist() == [100, 125]
    out = shares_on_price_basis(
        _series(("2020-02-10", 100), ("2020-05-10", 145)), _series(("2021-01-15", 2)))
    assert out.tolist() == [200, 290]


def test_bad_values_are_dropped_and_the_last_value_per_date_stays():
    counts = _series(("2021-03-02", 130), ("2021-01-05", 100), ("2021-02-01", np.nan),
                     ("2021-02-02", 0), ("2021-01-05", 110))
    out = shares_on_price_basis(counts, None)
    assert out.to_dict() == {pd.Timestamp("2021-01-05"): 110.0,
                             pd.Timestamp("2021-03-02"): 130.0}


@pytest.mark.parametrize("counts", [None, pd.Series(dtype=float), pd.Series(dtype=object)])
def test_no_counts_gives_an_empty_series(counts):
    out = shares_on_price_basis(counts, pd.Series(dtype=object))
    assert out.empty
    assert isinstance(out.index, pd.DatetimeIndex)


def test_fetch_prices_keeps_adjusted_and_unadjusted_close(monkeypatch, tmp_path):
    fields = ["Open", "Close", "Adj Close", "Volume"]
    raw = pd.DataFrame(
        [[1.0, 10.0, 9.0, 100.0] * 2],
        index=pd.DatetimeIndex(["2024-01-02"]),
        columns=pd.MultiIndex.from_product([["AAA", "BBB"], fields]))
    got = {}

    def fake_download(batch, **kwargs):
        got.update(kwargs)
        return raw

    monkeypatch.setattr(prices.yf, "download", fake_download)
    monkeypatch.setattr(prices, "PRICES_CACHE", tmp_path)
    out = prices.fetch_prices(["AAA", "BBB"])

    assert got["auto_adjust"] is False
    for t in ["AAA", "BBB"]:
        assert out[(t, "Close")].iloc[0] == 9.0
        assert out[(t, "Unadj Close")].iloc[0] == 10.0
        assert "Adj Close" not in out[t].columns


def test_fetch_fundamentals_returns_share_counts_and_splits(monkeypatch, tmp_path):
    counts = _series(("2020-01-10", 100))
    history = pd.DataFrame({"Stock Splits": [0.0, 2.0]}, index=pd.DatetimeIndex(
        ["2021-01-08", "2021-01-11"], tz="America/New_York"))

    class FakeTicker:
        info = {"sector": "Tech", "industry": "Chips",
                "sharesOutstanding": 999, "marketCap": 999}
        dividends = pd.Series(dtype=float)

        def __init__(self, ticker):
            pass

        def history(self, period):
            return history

        def get_income_stmt(self, freq):
            return pd.DataFrame()

        get_balance_sheet = get_cashflow = get_income_stmt

        def get_shares_full(self, start):
            return counts

    monkeypatch.setattr(fundamentals.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(fundamentals, "FUNDAMENTALS_CACHE", tmp_path)
    monkeypatch.setattr(fundamentals, "FUNDAMENTALS_DELAY", 0)
    data = fundamentals.fetch_fundamentals(["AAA"])["AAA"]

    assert data["share_counts"] is counts
    assert data["splits"].to_dict() == {history.index[1]: 2.0}
    assert not {"shares_outstanding", "market_cap"} & set(data)
    assert fundamentals.load_cached_meta("AAA") == {
        "ticker": "AAA", "sector": "Tech", "industry": "Chips"}


def _failing_ticker(calls, history, get_shares_full):
    class FakeTicker:
        info, dividends = {"sector": "Tech"}, None

        def __init__(self, ticker):
            calls.append(ticker)

        def get_income_stmt(self, freq):
            return pd.DataFrame()

        get_balance_sheet = get_cashflow = get_income_stmt

        def history(self, period):
            return history

        def get_shares_full(self, start):
            return get_shares_full()

    return FakeTicker


def test_a_failed_split_download_is_not_read_as_no_splits(monkeypatch):
    """yfinance gives an empty history, and no error, when the download fails.
    Without the splits, an old market cap is wrong by the split ratio."""
    calls = []
    fake = _failing_ticker(calls, pd.DataFrame(),
                           lambda: _series(("2020-01-10", 100)))
    monkeypatch.setattr(fundamentals.yf, "Ticker", fake)
    monkeypatch.setattr(fundamentals, "FUNDAMENTALS_DELAY", 0)
    assert fundamentals._fetch_one_ticker("AAA") is None
    assert len(calls) == fundamentals.FUNDAMENTALS_RETRIES


def test_an_empty_share_count_reply_does_not_lose_the_statements(monkeypatch):
    """yfinance raises IndexError when Yahoo has no result for the ticker."""
    history = pd.DataFrame({"Stock Splits": [0.0]},
                           index=pd.DatetimeIndex(["2021-01-08"]))
    monkeypatch.setattr(fundamentals.yf, "Ticker",
                        _failing_ticker([], history, lambda: [][0]))
    monkeypatch.setattr(fundamentals, "FUNDAMENTALS_DELAY", 0)
    data = fundamentals._fetch_one_ticker("AAA")
    assert data["share_counts"] is None
    assert data["sector"] == "Tech"


def test_run_pipeline_uses_the_share_history(monkeypatch, caplog):
    """End to end without network: AAA has a history, BBB has none."""
    dates = pd.bdate_range("2023-01-02", "2023-12-29")
    frame = pd.DataFrame({"Close": 9.0, "Unadj Close": 10.0, "Volume": 1e6},
                         index=dates)
    quarters = pd.DatetimeIndex(["2023-03-31"])
    base = {
        "income": pd.DataFrame([[10.0]], index=["NetIncome"], columns=quarters),
        "balance": pd.DataFrame([[200.0]], index=["TotalEquityGrossMinorityInterest"],
                                columns=quarters),
        "cashflow": None, "sector": "Tech", "industry": "Chips",
        "dividends": None, "splits": _series(("2023-09-01", 2)),
    }
    fund = {"AAA": {**base, "share_counts": _series(("2023-02-10", 100))},
            "BBB": {**base, "share_counts": None}}
    empty = lambda *a, **k: pd.DataFrame()
    got = {}

    def fake_append(new_data, region="US", join_months=None):
        got["data"] = new_data
        return new_data

    monkeypatch.setattr(pipeline, "ensure_cache_dirs", lambda: None)
    monkeypatch.setattr(universe, "get_tickers", lambda u: ["AAA", "BBB"])
    monkeypatch.setattr(universe, "get_sp500_join_months", lambda: {})
    monkeypatch.setattr(prices, "fetch_prices",
                        lambda *a, **k: pd.concat({"AAA": frame, "BBB": frame}, axis=1))
    monkeypatch.setattr(market, "fetch_market_daily",
                        lambda *a, **k: pd.Series(400.0, index=dates))
    monkeypatch.setattr(factors, "fetch_factors", empty)
    monkeypatch.setattr(macro, "fetch_macro", empty)
    monkeypatch.setattr(fundamentals, "fetch_fundamentals", lambda *a, **k: fund)
    monkeypatch.setattr(assembler, "assign_permnos", lambda t: {"AAA": 1, "BBB": 2})
    monkeypatch.setattr(assembler, "append_to_dataset", fake_append)

    with caplog.at_level(logging.WARNING, logger="pipeline"):
        result = pipeline.run_pipeline()

    assert result.success, result.error
    out = got["data"].set_index(["ticker", "ym"])
    assert np.isnan(out.loc[("AAA", "2023-01"), "me"])
    assert out.loc[("AAA", "2023-05"), "me"] == pytest.approx(10.0 * 100 * 2)
    assert out.loc[("AAA", "2023-05"), "bm"] == pytest.approx(200.0 / 2000.0)
    assert out.loc["BBB", ["me", "bm"]].isna().all().all()
    assert "1 of 2 tickers have no share history" in caplog.text
