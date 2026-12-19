"""Tests for pipeline feature computation modules."""
import pytest
import pandas as pd
import numpy as np

from pipeline.features.price_features import compute_price_features
from pipeline.features.fundamental_features import compute_fundamental_features
from pipeline.features.peer_features import compute_peer_features
from pipeline.features.macro_features import compute_macro_features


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
        "AAPL": 15_000_000_000,
        "MSFT": 7_500_000_000,
        "GOOG": 6_000_000_000,
        "AMZN": 10_300_000_000,
        "META": 2_500_000_000,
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
            "market_cap": np.random.uniform(1e12, 3e12),
            "quarters": quarters,
        }

    result = compute_fundamental_features(data)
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
            "market_cap": 2e12,
            "quarters": quarters,
        }
    }

    result = compute_fundamental_features(data)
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
            "market_cap": 1000.0,
        }
    }
    out = compute_fundamental_features(fundamentals)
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
            "market_cap": 1000.0,
        }
    }


def test_fundamentals_stay_current_between_filings():
    """A filing is the newest public figure until the next one supersedes it.

    Each quarter was stamped to one month only, so two months in every three
    had no fundamentals at all and the model saw them as fabricated zeros.
    """
    out = compute_fundamental_features(_two_quarter_filer())
    q1 = out[out["ym"].isin(["2020-05", "2020-06", "2020-07"])]
    assert len(q1) == 3
    assert q1["bm"].nunique() == 1                 # the same filing, repeated
    assert q1["bm"].iloc[0] == pytest.approx(200.0 / 1000.0)


def test_next_filing_supersedes_the_carried_one():
    out = compute_fundamental_features(_two_quarter_filer()).set_index("ym")
    assert out.loc["2020-07", "bm"] == pytest.approx(200.0 / 1000.0)   # Q1
    assert out.loc["2020-08", "bm"] == pytest.approx(210.0 / 1000.0)   # Q2


def test_a_filer_that_stops_does_not_carry_forever():
    """Stale figures must expire, or a delisted name keeps reporting."""
    out = compute_fundamental_features(_two_quarter_filer())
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
            "market_cap": 1000.0,
        }
    }


def _by_filing(out):
    """One row per filing: the month each quarter is first published."""
    return out.drop_duplicates("ym").set_index("ym")


def test_ttm_is_nan_until_four_quarters_are_known():
    """A single quarter is not a trailing-twelve-month figure. It made ep
    about 4x too small for the first three filings."""
    out = _by_filing(compute_fundamental_features(_one_filer([100.0] * 5)))
    for ym in ["2024-05", "2024-08", "2024-11"]:
        assert np.isnan(out.loc[ym, "ep"])
    assert out.loc["2025-02", "ep"] == pytest.approx(400.0 / 1000.0)
    assert out.loc["2025-05", "ep"] == pytest.approx(400.0 / 1000.0)


def test_ttm_is_nan_when_a_quarter_in_the_window_is_missing():
    out = _by_filing(compute_fundamental_features(
        _one_filer([100.0, 100.0, np.nan, 100.0, 100.0])))
    assert np.isnan(out.loc["2025-02", "ep"])
    assert np.isnan(out.loc["2025-05", "ep"])


def test_ttm_counts_a_zero_quarter():
    out = _by_filing(compute_fundamental_features(
        _one_filer([100.0, 0.0, 100.0, 100.0, 100.0])))
    assert out.loc["2025-02", "ep"] == pytest.approx(300.0 / 1000.0)


def test_eps_growth_from_a_loss_is_positive():
    """EPS -1 -> +1 is an improvement, not a -200% fall."""
    out = _by_filing(compute_fundamental_features(
        _one_filer([1.0] * 5, eps=[-1.0, 0.5, 0.5, 0.5, 1.0])))
    assert out.loc["2025-05", "earn_growth_yoy"] == pytest.approx(2.0)


def test_eps_growth_to_zero_and_from_zero():
    out = _by_filing(compute_fundamental_features(
        _one_filer([1.0] * 5, eps=[1.0, 0.5, 0.5, 0.5, 0.0])))
    assert out.loc["2025-05", "earn_growth_yoy"] == pytest.approx(-1.0)
    out = _by_filing(compute_fundamental_features(
        _one_filer([1.0] * 5, eps=[0.0, 0.5, 0.5, 0.5, 1.0])))
    assert "earn_growth_yoy" not in out.columns or np.isnan(
        out.loc["2025-05", "earn_growth_yoy"])


def _daily_prices(end):
    dates = pd.bdate_range("2023-01-02", end)
    price = np.linspace(100.0, 150.0, len(dates))
    frame = pd.DataFrame({"Close": price, "Volume": 1e6}, index=dates)
    market = pd.Series(np.linspace(400.0, 450.0, len(dates)), index=dates)
    return pd.concat({"AAA": frame}, axis=1), market


def test_price_features_drop_the_month_in_progress():
    """A half-finished month gives a partial ret_1. The assembler uses it as
    y_raw of the previous month, so that month would train on a part-month."""
    prices, market = _daily_prices("2024-03-15")
    out = compute_price_features(prices, market, {"AAA": 1e6})
    assert "2024-03" not in set(out["ym"])
    assert out["ym"].max() == "2024-02"


def test_price_features_keep_a_month_that_ends_on_its_last_business_day():
    prices, market = _daily_prices("2024-02-29")
    out = compute_price_features(prices, market, {"AAA": 1e6})
    assert out["ym"].max() == "2024-02"


def _peer_frame():
    return pd.DataFrame({
        "ticker": ["A", "B", "C", "D"],
        "ym": ["2024-01"] * 4,
        "ret_1": [0.10, 0.20, -0.10, 0.00],
        "me": [10.0, 20.0, np.nan, np.nan],
    })


def test_leader_ret_when_a_sector_has_no_market_cap():
    """idxmax raises on an all-NaN group under pandas 3 (yfinance often has
    no sharesOutstanding)."""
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
        _oi_filer([-10.0, 5.0, 5.0, 5.0, 10.0])))
    assert out.loc["2025-05", "oi_growth_yoy"] == pytest.approx(2.0)


def test_oi_growth_from_zero_is_nan():
    out = _by_filing(compute_fundamental_features(
        _oi_filer([0.0, 5.0, 5.0, 5.0, 10.0])))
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
