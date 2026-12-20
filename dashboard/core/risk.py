"""Risk analysis: VaR, CVaR, risk contribution, factor exposure, turnover, costs."""

from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sp_stats
from scipy.special import xlogy

from core.diagnostics import realized_returns


def parametric_var(
    returns: pd.Series, confidence: float = 0.95,
) -> dict:
    """Parametric (Gaussian) VaR and CVaR."""
    mu = returns.mean()
    sigma = returns.std()
    z = sp_stats.norm.ppf(1 - confidence)
    var = -(mu + z * sigma)
    cvar = -(mu - sigma * sp_stats.norm.pdf(z) / (1 - confidence))
    return {"VaR": float(var), "CVaR": float(cvar), "method": "Parametric"}


def historical_var(
    returns: pd.Series, confidence: float = 0.95,
) -> dict:
    """Historical (empirical quantile) VaR and CVaR."""
    sorted_rets = returns.sort_values()
    var = -sorted_rets.quantile(1 - confidence)
    tail = sorted_rets[sorted_rets <= -var]
    cvar = -tail.mean() if len(tail) > 0 else var
    return {"VaR": float(var), "CVaR": float(cvar), "method": "Historical"}


def monte_carlo_var(
    returns: pd.Series, confidence: float = 0.95, n_sims: int = 10_000,
    seed: int = 42,
) -> dict:
    """Monte Carlo VaR and CVaR from a Student-t fitted to the returns.

    A normal fit would only repeat parametric VaR with noise, and a bootstrap
    of a 1-month horizon would only repeat historical VaR. The t fit (maximum
    likelihood) has fat tails, so it can show a loss worse than any month in
    the sample. On normal data the fitted df is large and the result is close
    to the normal one.

    Below 24 months the fit is unstable and can show less risk than the other
    methods, so VaR and CVaR are NaN. If df <= 2 the tail variance is infinite
    (no finite mean if df <= 1), so a simulated CVaR is mostly noise. The fit
    then also squeezes the scale to fit a few outliers, so the VaR reads far
    below the other methods. Both VaR and CVaR are NaN.
    """
    r = returns.dropna().values
    if len(r) < 24:
        return {"VaR": np.nan, "CVaR": np.nan, "method": "Monte Carlo"}
    rng = np.random.default_rng(seed)
    df, loc, scale = sp_stats.t.fit(r)
    if df <= 2:
        return {"VaR": np.nan, "CVaR": np.nan, "method": "Monte Carlo"}
    simulated = loc + scale * rng.standard_t(df, n_sims)
    var = -np.percentile(simulated, (1 - confidence) * 100)
    tail = simulated[simulated <= -var]
    cvar = -tail.mean() if len(tail) > 0 else var
    return {"VaR": float(var), "CVaR": float(cvar), "method": "Monte Carlo"}


def cornish_fisher_var(
    returns: pd.Series, confidence: float = 0.95,
) -> dict:
    """Cornish-Fisher VaR adjusting for skewness and kurtosis."""
    mu = returns.mean()
    sigma = returns.std()
    skew = float(sp_stats.skew(returns.dropna()))
    kurt = float(sp_stats.kurtosis(returns.dropna()))
    z = sp_stats.norm.ppf(1 - confidence)
    z_cf = (z
            + (z**2 - 1) * skew / 6
            + (z**3 - 3 * z) * kurt / 24
            - (2 * z**3 - 5 * z) * skew**2 / 36)
    var = -(mu + z_cf * sigma)
    return {
        "VaR": float(var), "CVaR": float(np.nan),
        "method": "Cornish-Fisher", "skewness": skew, "excess_kurtosis": kurt,
    }


def compute_all_var(
    returns: pd.Series, confidence: float = 0.95, n_sims: int = 10_000,
) -> pd.DataFrame:
    """Compute VaR and CVaR across all methods. Returns a summary DataFrame."""
    results = [
        parametric_var(returns, confidence),
        historical_var(returns, confidence),
        monte_carlo_var(returns, confidence, n_sims),
        cornish_fisher_var(returns, confidence),
    ]
    return pd.DataFrame(results).set_index("method")


def component_var(
    weights: np.ndarray, cov_matrix: np.ndarray, confidence: float = 0.95,
    mu: np.ndarray | None = None,
) -> pd.Series:
    """Decompose portfolio VaR into per-position contributions.

    Component VaR_i = w_i * (Sigma @ w)_i * z / port_vol
    Sum of component VaRs = total parametric VaR.
    """
    z = sp_stats.norm.ppf(confidence)
    port_var = weights @ cov_matrix @ weights
    if port_var <= 0:
        return pd.Series(np.zeros(len(weights)))
    port_vol = np.sqrt(port_var)
    marginal_var = z * (cov_matrix @ weights) / port_vol
    comp = weights * marginal_var
    return pd.Series(comp)


def rolling_var(
    returns: pd.Series, window: int = 24, confidence: float = 0.95,
) -> pd.DataFrame:
    """Compute rolling parametric and historical VaR over a sliding window.

    Each VaR is placed on the month it predicts: the value on month ``i`` is
    estimated from the ``window`` months before it, as in ``var_backtest``. The
    window never includes the month it is compared with, so a large loss cannot
    widen its own VaR and hide the breach.
    """
    param_vars = []
    hist_vars = []
    idx = []
    for i in range(window, len(returns)):
        chunk = returns.iloc[i - window:i]
        pv = parametric_var(chunk, confidence)
        hv = historical_var(chunk, confidence)
        param_vars.append(pv["VaR"])
        hist_vars.append(hv["VaR"])
        idx.append(returns.index[i])
    return pd.DataFrame(
        {"Parametric": param_vars, "Historical": hist_vars}, index=idx,
    )


def var_backtest(
    returns: pd.Series, window: int = 24, confidence: float = 0.95,
) -> dict:
    """Backtest VaR: count breaches and run Kupiec POF test."""
    breaches = 0
    total = 0
    breach_dates = []
    for i in range(window, len(returns)):
        train = returns.iloc[i - window:i]
        var_est = parametric_var(train, confidence)["VaR"]
        actual = returns.iloc[i]
        total += 1
        if actual < -var_est:
            breaches += 1
            breach_dates.append(returns.index[i])

    if total == 0:
        return {"breaches": 0, "total": 0, "breach_rate": 0.0,
                "expected_rate": 1 - confidence, "kupiec_p": np.nan,
                "breach_dates": []}

    breach_rate = breaches / total
    expected_rate = 1 - confidence

    # Kupiec proportion-of-failures (POF) likelihood ratio test. xlogy treats
    # 0 * log(0) as 0, so zero breaches (or all breaches) get a real p-value
    # instead of an automatic reject, and log-likelihoods never underflow.
    x, n = breaches, total
    ll_null = xlogy(n - x, 1 - expected_rate) + xlogy(x, expected_rate)
    ll_alt = xlogy(n - x, 1 - breach_rate) + xlogy(x, breach_rate)
    lr = -2 * (ll_null - ll_alt)
    kupiec_p = float(sp_stats.chi2.sf(lr, df=1))

    return {
        "breaches": breaches,
        "total": total,
        "breach_rate": breach_rate,
        "expected_rate": expected_rate,
        "kupiec_p": kupiec_p,
        "breach_dates": breach_dates,
    }


def risk_contribution(weights: np.ndarray, cov_matrix: np.ndarray) -> pd.Series:
    port_var = weights @ cov_matrix @ weights
    if port_var <= 0:
        return pd.Series(np.ones(len(weights)) / len(weights))

    port_vol = np.sqrt(port_var)
    marginal = cov_matrix @ weights
    rc = weights * marginal / port_vol
    rc_frac = rc / rc.sum()
    return pd.Series(rc_frac)


def _ff5_available(ff5_factors: pd.DataFrame) -> list[str]:
    return [c for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA"] if c in ff5_factors.columns]


def _excess_realized(portfolio_returns: pd.Series, ff5_factors: pd.DataFrame) -> pd.Series:
    """Strategy returns on the month earned, less RF when the frame has RF.

    The factors are excess returns, so the left side must be one too, or the
    intercept absorbs RF. Without an RF column (Norway CAPM) the raw return
    stays, as in ``bootstrap_alpha_ci``.
    """
    r = realized_returns(portfolio_returns)
    if "RF" in ff5_factors.columns:
        r = r - ff5_factors["RF"].reindex(r.index)
    return r


def factor_exposure(
    portfolio_returns: pd.Series,
    ff5_factors: pd.DataFrame,
) -> pd.Series:
    available = _ff5_available(ff5_factors)
    from core.factor_models import _align_and_regress
    portfolio_returns = _excess_realized(portfolio_returns, ff5_factors)
    common = portfolio_returns.dropna().index.intersection(ff5_factors.dropna().index)
    if len(common) < 10:
        return pd.Series(dtype=float)

    model = _align_and_regress(portfolio_returns, ff5_factors, available)
    return model.params.drop("const", errors="ignore")


def factor_alpha(
    portfolio_returns: pd.Series,
    ff5_factors: pd.DataFrame,
) -> dict | None:
    """Run FF5 regression and return alpha (intercept) with statistical tests.

    ``portfolio_returns`` is keyed by formation month. It is relabelled to the
    month earned and regressed as an excess return (less RF, if present).
    """
    available = _ff5_available(ff5_factors)
    portfolio_returns = _excess_realized(portfolio_returns, ff5_factors)
    common = portfolio_returns.dropna().index.intersection(ff5_factors.dropna().index)
    if len(common) < 10:
        return None

    from core.factor_models import _align_and_regress
    model = _align_and_regress(portfolio_returns, ff5_factors, available)

    monthly_alpha = model.params["const"]
    return {
        "monthly_alpha": float(monthly_alpha),
        "annual_alpha": float(monthly_alpha * 12),
        "t_stat": float(model.tvalues["const"]),
        "p_value": float(model.pvalues["const"]),
        "r_squared": float(model.rsquared),
        "r_squared_adj": float(model.rsquared_adj),
        "n_months": len(common),
    }


def rolling_factor_exposure(
    portfolio_returns: pd.Series,
    ff5_factors: pd.DataFrame,
    window: int = 36,
) -> pd.DataFrame:
    available = _ff5_available(ff5_factors)
    portfolio_returns = _excess_realized(portfolio_returns, ff5_factors)
    common = portfolio_returns.dropna().index.intersection(ff5_factors.dropna().index)

    y_all = portfolio_returns.loc[common]
    X_all = ff5_factors.loc[common, available]

    results = pd.DataFrame(np.nan, index=common, columns=available)

    for i in range(window, len(common) + 1):
        idx = common[i - window : i]
        y = y_all.loc[idx]
        X = sm.add_constant(X_all.loc[idx])
        try:
            model = sm.OLS(y, X).fit()
            betas = model.params.drop("const", errors="ignore")
            results.iloc[i - 1] = betas
        except Exception:
            continue

    return results


def compute_turnover(
    current_weights: pd.Series,
    previous_weights: pd.Series,
) -> float:
    aligned_c, aligned_p = current_weights.align(previous_weights, fill_value=0.0)
    return 0.5 * (aligned_c - aligned_p).abs().sum()


def transaction_cost_drag(
    turnover_series: pd.Series,
    cost_bps: float = 10.0,
    portfolio_vol: float = 0.15,
) -> dict:
    mean_monthly_to = turnover_series.dropna().mean()
    tc_monthly = mean_monthly_to * cost_bps / 10000 * 2
    tc_annual = tc_monthly * 12
    cost_sr = tc_annual / portfolio_vol if portfolio_vol > 0 else np.nan

    return {
        "TC_annual": float(tc_annual),
        "Cost_SR": float(cost_sr),
        "net_SR_reduction": float(cost_sr),
        "mean_monthly_turnover": float(mean_monthly_to),
    }


def market_impact_bps(
    participation: float,
    ann_vol: float,
    spread_bps: float = 5.0,
    impact_coef: float = 0.1,
) -> float:
    """One-way trading cost (bps): half the bid-ask spread + square-root impact.

    A trade that is a larger fraction of daily volume moves the price more. The
    empirical square-root law (Almgren et al. 2005) makes impact scale with the
    stock's volatility and the square root of the participation rate
    (participation = trade notional / average daily dollar volume):

        impact ≈ impact_coef · σ_daily · √participation
    """
    participation = np.maximum(participation, 0.0)
    daily_vol = ann_vol / np.sqrt(252)
    impact_frac = impact_coef * daily_vol * np.sqrt(participation)
    return spread_bps / 2.0 + impact_frac * 1e4


def capacity_curve(
    gross_ann_return: float,
    ann_vol: float,
    mean_monthly_turnover: float,
    aum_grid,
    adv_usd: float,
    n_names: int,
    spread_bps: float = 5.0,
    impact_coef: float = 0.1,
) -> pd.DataFrame:
    """Net Sharpe as a function of AUM (strategy capacity).

    As AUM grows, each rebalance trades a larger dollar amount per name, so
    participation (trade / ADV) and hence square-root impact rise — costs grow
    and net return falls. Answers "how big can this get before the edge is eaten
    by trading costs". Returns a DataFrame with cost and net-Sharpe per AUM.
    """
    rows = []
    for aum in aum_grid:
        per_name_trade = mean_monthly_turnover * aum / max(n_names, 1)
        participation = per_name_trade / adv_usd if adv_usd > 0 else 0.0
        cost_bps = market_impact_bps(participation, ann_vol, spread_bps, impact_coef)
        # round-trip (buy + sell) monthly cost, annualized
        ann_cost = 2.0 * mean_monthly_turnover * (cost_bps / 1e4) * 12.0
        net_ret = gross_ann_return - ann_cost
        rows.append({
            "aum": float(aum),
            "participation": float(participation),
            "cost_bps": float(cost_bps),
            "cost_annual": float(ann_cost),
            "net_return": float(net_ret),
            "net_sr": float(net_ret / ann_vol) if ann_vol > 0 else np.nan,
        })
    return pd.DataFrame(rows)
