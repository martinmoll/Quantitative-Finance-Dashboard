"""Tests for pipeline feature computation modules."""
import pytest
import pandas as pd
import numpy as np

from pipeline.features.price_features import compute_price_features
from pipeline.features.fundamental_features import compute_fundamental_features
from pipeline.features.peer_features import compute_peer_features
from pipeline.features.macro_features import compute_macro_features


def _constant_shares(count):
    return pd.Series([float(count)], index=pd.DatetimeIndex(["2015-10-01"]))


def _caps(me=1000.0, tickers=("AAA",)):
    """The same market cap in each month, for tests that do not examine it."""
    months = pd.period_range("2020-01", "2026-12", freq="M").strftime("%Y-%m")
    return pd.DataFrame([{"ticker": t, "ym": ym, "me": me}
                         for t in tickers for ym in months])


@pytest.fixture
def synthetic_daily_prices():
    np.random.seed(42)
    dates = pd.bdate_range("2023-01-01", "2025-12-31")
    tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META"]

    frames = {}
    for ticker in tickers:
        price = 100 * np.exp(np.cumsum(np.random.randn(len(dates)) * 0.01))
        volume = np.random.randint(1_000_000, 50_000_000, size=len(dates)).astype(float)
        frames[ticker] = pd.DataFrame({
            "Open": price * (1 + np.random.randn(len(dates)) * 0.005),
            "High": price * (1 + np.abs(np.random.randn(len(dates)) * 0.01)),
            "Low": price * (1 - np.abs(np.random.randn(len(dates)) * 0.01)),
            "Close": price,
            "Unadj Close": price,
            "Volume": volume,
        }, index=dates)

    combined = pd.concat(frames, axis=1)
    return combined


@pytest.fixture
def synthetic_market_daily(synthetic_daily_prices):
    dates = synthetic_daily_prices.index
    np.random.seed(99)
    price = 400 * np.exp(np.cumsum(np.random.randn(len(dates)) * 0.008))
    return pd.Series(price, index=dates, name="SPY")


@pytest.fixture
def synthetic_shares():
    return {
        "AAPL": _constant_shares(15_000_000_000),
        "MSFT": _constant_shares(7_500_000_000),
        "GOOG": _constant_shares(6_000_000_000),
        "AMZN": _constant_shares(10_300_000_000),
        "META": _constant_shares(2_500_000_000),
    }


def test_compute_price_features_shape(
    synthetic_daily_prices, synthetic_market_daily, synthetic_shares
):
    result = compute_price_features(
        synthetic_daily_prices, synthetic_market_daily, synthetic_shares
    )
    assert isinstance(result, pd.DataFrame)
    assert "ticker" in result.columns
    assert "ym" in result.columns
    assert "ret_1" in result.columns
    assert "vol_12m" in result.columns
    assert "beta" in result.columns
    assert "rsi_14" in result.columns
    assert len(result) > 0


def test_momentum_features_present(
    synthetic_daily_prices, synthetic_market_daily, synthetic_shares
):
    result = compute_price_features(
        synthetic_daily_prices, synthetic_market_daily, synthetic_shares
    )
    for col in ["ret_1", "ret_2_12", "ret_2_6", "prc_52w_high"]:
        assert col in result.columns, f"Missing {col}"


def test_technical_features_present(
    synthetic_daily_prices, synthetic_market_daily, synthetic_shares
):
    result = compute_price_features(
        synthetic_daily_prices, synthetic_market_daily, synthetic_shares
    )
    for col in ["rsi_14", "macd_hist", "bb_position", "prc_ma6", "prc_ma12"]:
        assert col in result.columns, f"Missing {col}"


def test_fundamental_features_shape():
    np.random.seed(42)
    tickers = ["AAPL", "MSFT", "GOOG"]
    data = {}
    quarters = pd.date_range("2024-01-01", periods=5, freq="QE")

    for ticker in tickers:
        np.random.seed(abs(hash(ticker)) % 2**31)
        n = len(quarters)
        data[ticker] = {
            "income": {
                "TotalRevenue": np.random.uniform(50e9, 100e9, n),
                "GrossProfit": np.random.uniform(20e9, 50e9, n),
                "OperatingIncome": np.random.uniform(10e9, 30e9, n),
                "NetIncome": np.random.uniform(5e9, 25e9, n),
                "DilutedEPS": np.random.uniform(1.0, 5.0, n),
            },
            "balance": {
                "TotalAssets": np.random.uniform(200e9, 400e9, n),
                "TotalEquityGrossMinorityInterest": np.random.uniform(50e9, 150e9, n),
                "TotalDebt": np.random.uniform(20e9, 100e9, n),
                "CashAndCashEquivalents": np.random.uniform(10e9, 50e9, n),
            },
            "cashflow": {
                "OperatingCashFlow": np.random.uniform(10e9, 30e9, n),
            },
            "quarters": quarters,
        }

    result = compute_fundamental_features(data, _caps(2e12, tickers))
    assert isinstance(result, pd.DataFrame)
    assert "ticker" in result.columns
    assert "ym" in result.columns
    assert "bm" in result.columns
    assert "roe" in result.columns
    assert len(result) > 0


def test_fundamental_features_value_ratios():
    np.random.seed(42)
    quarters = pd.date_range("2024-01-01", periods=5, freq="QE")
    data = {
        "TEST": {
            "income": {
                "TotalRevenue": [100e9] * 5,
                "GrossProfit": [40e9] * 5,
                "OperatingIncome": [20e9] * 5,
                "NetIncome": [15e9] * 5,
                "DilutedEPS": [3.0] * 5,
            },
            "balance": {
                "TotalAssets": [500e9] * 5,
                "TotalEquityGrossMinorityInterest": [200e9] * 5,
                "TotalDebt": [100e9] * 5,
                "CashAndCashEquivalents": [50e9] * 5,
            },
            "cashflow": {
                "OperatingCashFlow": [25e9] * 5,
            },
            "quarters": quarters,
        }
    }

    result = compute_fundamental_features(data, _caps(2e12, ["TEST"]))
    for col in ["bm", "ep", "cfp", "sp"]:
        assert col in result.columns
        valid = result[col].dropna()
        assert len(valid) > 0


def test_peer_features_sector_columns(
    synthetic_daily_prices, synthetic_market_daily, synthetic_shares
):
    price_feats = compute_price_features(
        synthetic_daily_prices, synthetic_market_daily, synthetic_shares
    )
    sectors = {t: "Tech" if i % 2 == 0 else "Finance"
               for i, t in enumerate(["AAPL", "MSFT", "GOOG", "AMZN", "META"])}
    result = compute_peer_features(price_feats, sectors)
    assert "sector_ret_avg" in result.columns
    assert "ret_vs_sector" in result.columns
    assert "sector" in result.columns


def test_macro_features_shape():
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", "2025-12-31", freq="B")
    macro = pd.DataFrame({
        "vix": np.random.uniform(12, 35, len(dates)),
        "fin_stress": np.random.randn(len(dates)) * 0.5,
    }, index=dates)
    months = ["2025-06", "2025-07", "2025-08"]
    result = compute_macro_features(macro, months)
    assert len(result) == 3
    assert "macro_unc_1m" in result.columns
    assert "fin_unc_1m" in result.columns


def test_fundamentals_apply_reporting_lag():
    """Quarterly features are stamped to (quarter-end + reporting lag), not the
    quarter-end month itself — otherwise the backtest sees filings early."""
    from pipeline.config import REPORTING_LAG_MONTHS
    quarters = pd.DatetimeIndex(["2020-03-31", "2020-06-30"])
    fundamentals = {
        "AAA": {
            "quarters": quarters,
            "income": {"TotalRevenue": [100.0, 110.0], "NetIncome": [10.0, 11.0],
                       "GrossProfit": [40.0, 44.0], "OperatingIncome": [20.0, 22.0],
                       "DilutedEPS": [1.0, 1.1]},
            "balance": {"TotalAssets": [500.0, 510.0],
                        "TotalEquityGrossMinorityInterest": [200.0, 210.0]},
            "cashflow": {"OperatingCashFlow": [15.0, 16.0]},
        }
    }
    out = compute_fundamental_features(fundamentals, _caps())
    yms = set(out["ym"])
    expected = (pd.Timestamp("2020-03-31")
                + pd.DateOffset(months=REPORTING_LAG_MONTHS)).strftime("%Y-%m")
    assert expected in yms                 # available after the filing lag
    assert "2020-03" not in yms            # never on the quarter-end month


def _two_quarter_filer():
    return {
        "AAA": {
            "quarters": pd.DatetimeIndex(["2020-03-31", "2020-06-30"]),
            "income": {"TotalRevenue": [100.0, 110.0], "NetIncome": [10.0, 11.0],
                       "GrossProfit": [40.0, 44.0], "OperatingIncome": [20.0, 22.0],
                       "DilutedEPS": [1.0, 1.1]},
            "balance": {"TotalAssets": [500.0, 510.0],
                        "TotalEquityGrossMinorityInterest": [200.0, 210.0]},
            "cashflow": {"OperatingCashFlow": [15.0, 16.0]},
        }
    }


def test_fundamentals_stay_current_between_filings():
    """A filing is the newest public figure until the next one supersedes it.

    Each quarter was stamped to one month only, so two months in every three
    had no fundamentals at all and the model saw them as fabricated zeros.
    """
    out = compute_fundamental_features(_two_quarter_filer(), _caps())
    q1 = out[out["ym"].isin(["2020-05", "2020-06", "2020-07"])]
    assert len(q1) == 3
    assert q1["bm"].nunique() == 1                 # the same filing, repeated
    assert q1["bm"].iloc[0] == pytest.approx(200.0 / 1000.0)


def test_next_filing_supersedes_the_carried_one():
    out = compute_fundamental_features(_two_quarter_filer(), _caps()).set_index("ym")
    assert out.loc["2020-07", "bm"] == pytest.approx(200.0 / 1000.0)   # Q1
    assert out.loc["2020-08", "bm"] == pytest.approx(210.0 / 1000.0)   # Q2


def test_a_filer_that_stops_does_not_carry_forever():
    """Stale figures must expire, or a delisted name keeps reporting."""
    out = compute_fundamental_features(_two_quarter_filer(), _caps())
    assert out["ym"].max() == "2020-10"            # Q2 published 08, carried 3


def _one_filer(net_income, eps=None):
    n = len(net_income)
    return {
        "AAA": {
            "quarters": pd.date_range("2024-01-01", periods=n, freq="QE"),
            "income": {"NetIncome": net_income,
                       "DilutedEPS": eps if eps is not None else [1.0] * n},
            "balance": {"TotalAssets": [500.0] * n,
                        "TotalEquityGrossMinorityInterest": [200.0] * n},
            "cashflow": {},
        }
    }


def _by_filing(out):
    """One row per filing: the month each quarter is first published."""
    return out.drop_duplicates("ym").set_index("ym")


def test_ttm_is_nan_until_four_quarters_are_known():
    """A single quarter is not a trailing-twelve-month figure. It made ep
    about 4x too small for the first three filings."""
    out = _by_filing(compute_fundamental_features(_one_filer([100.0] * 5), _caps()))
    for ym in ["2024-05", "2024-08", "2024-11"]:
        assert np.isnan(out.loc[ym, "ep"])
    assert out.loc["2025-02", "ep"] == pytest.approx(400.0 / 1000.0)
    assert out.loc["2025-05", "ep"] == pytest.approx(400.0 / 1000.0)


def test_ttm_is_nan_when_a_quarter_in_the_window_is_missing():
    out = _by_filing(compute_fundamental_features(
        _one_filer([100.0, 100.0, np.nan, 100.0, 100.0]), _caps()))
    assert np.isnan(out.loc["2025-02", "ep"])
    assert np.isnan(out.loc["2025-05", "ep"])


def test_ttm_counts_a_zero_quarter():
    out = _by_filing(compute_fundamental_features(
        _one_filer([100.0, 0.0, 100.0, 100.0, 100.0]), _caps()))
    assert out.loc["2025-02", "ep"] == pytest.approx(300.0 / 1000.0)


def test_eps_growth_from_a_loss_is_positive():
    """EPS -1 -> +1 is an improvement, not a -200% fall."""
    out = _by_filing(compute_fundamental_features(
        _one_filer([1.0] * 5, eps=[-1.0, 0.5, 0.5, 0.5, 1.0]), _caps()))
    assert out.loc["2025-05", "earn_growth_yoy"] == pytest.approx(2.0)


def test_eps_growth_to_zero_and_from_zero():
    out = _by_filing(compute_fundamental_features(
        _one_filer([1.0] * 5, eps=[1.0, 0.5, 0.5, 0.5, 0.0]), _caps()))
    assert out.loc["2025-05", "earn_growth_yoy"] == pytest.approx(-1.0)
    out = _by_filing(compute_fundamental_features(
        _one_filer([1.0] * 5, eps=[0.0, 0.5, 0.5, 0.5, 1.0]), _caps()))
    assert "earn_growth_yoy" not in out.columns or np.isnan(
        out.loc["2025-05", "earn_growth_yoy"])


def _daily_prices(end):
    dates = pd.bdate_range("2023-01-02", end)
    price = np.linspace(100.0, 150.0, len(dates))
    frame = pd.DataFrame({"Close": price, "Unadj Close": price, "Volume": 1e6}, index=dates)
    market = pd.Series(np.linspace(400.0, 450.0, len(dates)), index=dates)
    return pd.concat({"AAA": frame}, axis=1), market


def test_price_features_drop_the_month_in_progress():
    """A half-finished month gives a partial ret_1. The assembler uses it as
    y_raw of the previous month, so that month would train on a part-month."""
    prices, market = _daily_prices("2024-03-15")
    out = compute_price_features(prices, market, {"AAA": _constant_shares(1e6)})
    assert "2024-03" not in set(out["ym"])
    assert out["ym"].max() == "2024-02"


def test_technicals_do_not_change_when_a_later_split_rescales_the_price():
    """Yahoo divides all old prices by a later split or dividend. A technical
    feature in price units would show the model that this event comes."""
    names = ["rsi_14", "macd_hist", "bb_position", "prc_ma6", "prc_ma12",
             "prc_ma24", "roc_3", "roc_6"]
    prices, market = _daily_prices("2025-06-30")
    wave = 10 * np.sin(np.arange(len(prices)) / 15)
    prices[("AAA", "Close")] += wave
    before = compute_price_features(prices, market, {})[names]
    prices[("AAA", "Close")] /= 20
    after = compute_price_features(prices, market, {})[names]
    assert before["macd_hist"].abs().max() > 0
    pd.testing.assert_frame_equal(before, after)


def test_price_features_keep_a_month_that_ends_on_its_last_business_day():
    prices, market = _daily_prices("2024-02-29")
    out = compute_price_features(prices, market, {"AAA": _constant_shares(1e6)})
    assert out["ym"].max() == "2024-02"


def _peer_frame():
    return pd.DataFrame({
        "ticker": ["A", "B", "C", "D"],
        "ym": ["2024-01"] * 4,
        "ret_1": [0.10, 0.20, -0.10, 0.00],
        "me": [10.0, 20.0, np.nan, np.nan],
    })


def test_leader_ret_when_a_sector_has_no_market_cap():
    """idxmax raises on an all-NaN group under pandas 3 (a ticker can have
    no share history)."""
    sectors = {"A": "Tech", "B": "Tech", "C": "Fin", "D": "Fin"}
    out = compute_peer_features(_peer_frame(), sectors).set_index("ticker")
    assert out.loc["A", "leader_ret"] == pytest.approx(0.20)
    assert np.isnan(out.loc["C", "leader_ret"])


def test_sector_rel_mom_is_sector_mean_minus_market_mean():
    sectors = {"A": "Tech", "B": "Tech", "C": "Fin", "D": "Fin"}
    out = compute_peer_features(_peer_frame(), sectors).set_index("ticker")
    market_mean = 0.05
    assert out.loc["A", "sector_rel_mom"] == pytest.approx(0.15 - market_mean)
    assert out.loc["C", "sector_rel_mom"] == pytest.approx(-0.05 - market_mean)


def _oi_filer(op_income):
    data = _one_filer([1.0] * 5)
    data["AAA"]["income"]["OperatingIncome"] = op_income
    return data


def test_oi_growth_from_a_loss_is_positive():
    """Operating income -10 -> +10 is an improvement, not a -200% fall."""
    out = _by_filing(compute_fundamental_features(
        _oi_filer([-10.0, 5.0, 5.0, 5.0, 10.0]), _caps()))
    assert out.loc["2025-05", "oi_growth_yoy"] == pytest.approx(2.0)


def test_oi_growth_from_zero_is_nan():
    out = _by_filing(compute_fundamental_features(
        _oi_filer([0.0, 5.0, 5.0, 5.0, 10.0]), _caps()))
    assert "oi_growth_yoy" not in out.columns or np.isnan(
        out.loc["2025-05", "oi_growth_yoy"])


def test_mom_of_mom_is_the_change_in_6_month_momentum():
    """mom_of_mom at month m is ret_2_6[m] - ret_2_6[m-1] for the same ticker.
    A diff that used month m+1 gives different values and fails this test."""
    panel = pd.DataFrame({
        "ticker": ["A", "B", "A", "B", "A", "B"],
        "ym": ["2024-01", "2024-01", "2024-02", "2024-02", "2024-03", "2024-03"],
        "ret_1": [0.01, 0.02, 0.03, -0.01, 0.00, 0.02],
        "ret_2_6": [0.10, 0.50, 0.30, 0.20, 0.25, 0.60],
        "ret_2_12": [0.00, 0.10, 0.05, 0.40, 0.45, 0.30],
    })
    out = compute_peer_features(panel, {"A": "Tech", "B": "Fin"})
    out = out.set_index(["ticker", "ym"])

    assert np.isnan(out.loc[("A", "2024-01"), "mom_of_mom"])
    assert np.isnan(out.loc[("B", "2024-01"), "mom_of_mom"])
    assert out.loc[("A", "2024-02"), "mom_of_mom"] == pytest.approx(0.20)
    assert out.loc[("A", "2024-03"), "mom_of_mom"] == pytest.approx(-0.05)
    assert out.loc[("B", "2024-02"), "mom_of_mom"] == pytest.approx(-0.30)
    assert out.loc[("B", "2024-03"), "mom_of_mom"] == pytest.approx(0.40)

    later = out.xs("2024-03", level="ym")
    assert not np.allclose(later["mom_of_mom"], later["mom_accel"])


def _share_history(*pairs):
    return pd.Series([float(v) for _, v in pairs],
                     index=pd.DatetimeIndex([d for d, _ in pairs]))


def _by_month(prices, market, shares, dividends=None):
    return compute_price_features(
        prices, market, {"AAA": shares}, dividends).set_index("ym")


def test_me_uses_only_the_share_count_public_in_that_month():
    """The count changes from 100 to 150 on 2023-04-03. If March reads one month
    of future data, it gets 150 and this test fails."""
    prices, market = _daily_prices("2023-06-30")
    out = _by_month(prices, market,
                    _share_history(("2023-02-10", 100), ("2023-04-03", 150)))
    unadj = prices["AAA"]["Unadj Close"]

    assert np.isnan(out.loc["2023-01", "me"])      # no count is public yet
    assert np.isnan(out.loc["2023-01", "log_me"])
    assert np.isnan(out.loc["2023-01", "turnover"])
    for ym, count in [("2023-02", 100), ("2023-03", 100), ("2023-04", 150),
                      ("2023-06", 150)]:
        me = unadj[ym].iloc[-1] * count
        assert out.loc[ym, "me"] == pytest.approx(me)
        assert out.loc[ym, "log_me"] == pytest.approx(np.log(me))
        assert out.loc[ym, "turnover"] == pytest.approx(1e6 / count)


def test_me_ignores_a_count_after_the_last_trading_day_of_the_month():
    """2023-04-28 is the last trading day of April. 04-30 is a Sunday."""
    prices, market = _daily_prices("2023-05-31")
    out = _by_month(prices, market,
                    _share_history(("2023-04-28", 100), ("2023-04-30", 150)))
    close = prices["AAA"]["Unadj Close"]
    assert out.loc["2023-04", "me"] == pytest.approx(close["2023-04-28"] * 100)
    assert out.loc["2023-05", "me"] == pytest.approx(close["2023-05-31"] * 150)


def test_me_is_nan_without_a_share_history():
    prices, market = _daily_prices("2023-06-30")
    out = compute_price_features(prices, market, {})
    assert out[["me", "log_me", "turnover"]].isna().all().all()


def test_later_dividends_do_not_change_size_or_dividend_yield():
    """A dividend paid after month m lowers the adjusted Close of month m.
    Size, price level and yield must not move. Returns must use Close."""
    prices, market = _daily_prices("2023-06-30")
    shares = _share_history(("2023-01-02", 100))
    divs = {"AAA": _share_history(("2023-02-01", 2))}
    before = _by_month(prices, market, shares, divs)

    adjusted = prices.copy()
    factor = np.where(prices.index < "2023-05-15", 0.9, 1.0)
    adjusted[("AAA", "Close")] = prices[("AAA", "Close")] * factor
    after = _by_month(adjusted, market, shares, divs)

    for col in ["me", "log_me", "prc_abs", "dp_ratio"]:
        pd.testing.assert_series_equal(before[col], after[col])
    monthly = adjusted["AAA"]["Close"].resample("ME").last()
    assert after.loc["2023-05", "ret_1"] == pytest.approx(
        monthly["2023-05-31"] / monthly["2023-04-30"] - 1)


def test_value_ratios_use_the_market_cap_of_the_same_month():
    """The Q1 filing is public in 05, 06 and 07. The market cap changes each
    month, so bm must change too. The cap of 07 must not reach 06."""
    caps = pd.DataFrame({
        "ticker": "AAA",
        "ym": ["2020-05", "2020-06", "2020-07"],
        "me": [1000.0, 2000.0, 4000.0],
    })
    out = compute_fundamental_features(_two_quarter_filer(), caps).set_index("ym")
    assert out.loc["2020-05", "bm"] == pytest.approx(200.0 / 1000.0)
    assert out.loc["2020-06", "bm"] == pytest.approx(200.0 / 2000.0)
    assert out.loc["2020-07", "bm"] == pytest.approx(200.0 / 4000.0)
    assert np.isnan(out.loc["2020-08", "bm"])      # no market cap for 08
    assert out.loc["2020-08", "roe_q"] == pytest.approx(11.0 / 210.0)
    assert "me" not in out.columns                 # the merge has its own me


def test_all_value_ratios_divide_by_me():
    data = _one_filer([10.0] * 5)
    data["AAA"]["income"]["TotalRevenue"] = [100.0] * 5
    data["AAA"]["cashflow"]["OperatingCashFlow"] = [15.0] * 5
    out = _by_filing(compute_fundamental_features(data, _caps(500.0)))
    row = out.loc["2025-02"]
    assert row["bm"] == pytest.approx(200.0 / 500.0)
    assert row["ep"] == pytest.approx(40.0 / 500.0)
    assert row["cfp"] == pytest.approx(60.0 / 500.0)
    assert row["sp"] == pytest.approx(400.0 / 500.0)
