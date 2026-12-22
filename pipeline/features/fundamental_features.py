"""Compute fundamental features from quarterly financial statements."""

import numpy as np
import pandas as pd

from pipeline.config import REPORTING_LAG_MONTHS


def compute_fundamental_features(
    fundamentals: dict[str, dict],
    market_caps: pd.DataFrame,
) -> pd.DataFrame:
    """Fundamental features per ticker and month.

    ``market_caps`` has the columns ticker, ym and me. The value ratios divide
    the latest public figure by the ``me`` of the same month.
    """
    all_rows = []

    for ticker, data in fundamentals.items():
        quarters = data.get("quarters")
        if quarters is None:
            continue

        inc = data.get("income", {})
        bal = data.get("balance", {})
        cf = data.get("cashflow", {})

        n_q = len(quarters)
        prev_sue = np.nan

        for i in range(n_q):
            # Reporting lag: a quarter's fundamentals are only public once the
            # filing lands, so make them available quarter-end + the lag, not on
            # the quarter-end month (which would be look-ahead).
            available = quarters[i] + pd.DateOffset(months=REPORTING_LAG_MONTHS)
            ym = available.strftime("%Y-%m")
            row = {"ticker": ticker, "ym": ym}

            total_assets = _safe_get(bal, "TotalAssets", i)
            equity = _safe_get(bal, "TotalEquityGrossMinorityInterest", i)
            debt = _safe_get(bal, "TotalDebt", i)
            cash = _safe_get(bal, "CashAndCashEquivalents", i)

            revenue = _safe_get(inc, "TotalRevenue", i)
            gross_profit = _safe_get(inc, "GrossProfit", i)
            op_income = _safe_get(inc, "OperatingIncome", i)
            net_income = _safe_get(inc, "NetIncome", i)
            eps = _safe_get(inc, "DilutedEPS", i)

            ocf = _safe_get(cf, "OperatingCashFlow", i)

            rev_ttm = _ttm(inc, "TotalRevenue", i)
            ni_ttm = _ttm(inc, "NetIncome", i)
            gp_ttm = _ttm(inc, "GrossProfit", i)
            ocf_ttm = _ttm(cf, "OperatingCashFlow", i)

            # Numerators only. _divide_by_market_cap makes them ratios.
            row["bm"] = np.nan if equity is None else equity
            row["ep"] = ni_ttm
            row["cfp"] = ocf_ttm
            row["sp"] = rev_ttm

            if total_assets and total_assets > 0:
                row["gpa"] = _safe_div(gp_ttm, total_assets)
                row["roa"] = _safe_div(ni_ttm, total_assets)
                row["ato"] = _safe_div(rev_ttm, total_assets)
                row["cash_at"] = _safe_div(cash, total_assets)

                if ocf is not None and net_income is not None:
                    row["acc"] = (net_income - ocf) / total_assets

                if i >= 4:
                    prev_assets = _safe_get(bal, "TotalAssets", i - 4)
                    if prev_assets and prev_assets > 0:
                        row["ag"] = total_assets / prev_assets - 1

            if equity and equity > 0:
                row["roe"] = _safe_div(ni_ttm, equity)
                row["lev"] = _safe_div(debt, equity)

            shares_issued = _safe_get(bal, "ShareIssued", i)
            if i >= 4 and shares_issued is not None:
                prev_shares = _safe_get(bal, "ShareIssued", i - 4)
                if prev_shares and prev_shares > 0:
                    row["nsi"] = shares_issued / prev_shares - 1

            if i >= 4:
                prev_rev = _safe_get(inc, "TotalRevenue", i - 4)
                if prev_rev and prev_rev > 0 and revenue:
                    row["sgr"] = revenue / prev_rev - 1

            if i >= 1:
                prev_rev_qq = _safe_get(inc, "TotalRevenue", i - 1)
                if prev_rev_qq and prev_rev_qq > 0 and revenue:
                    row["rev_growth_qq"] = revenue / prev_rev_qq - 1

            if i >= 4:
                prev_eps = _safe_get(inc, "DilutedEPS", i - 4)
                # Divide by |prev_eps| so a move from a loss to a profit is positive.
                if prev_eps and eps is not None:
                    row["earn_growth_yoy"] = (eps - prev_eps) / abs(prev_eps)

            if revenue and revenue > 0:
                row["gm_q"] = _safe_div(gross_profit, revenue)
                row["op_margin_q"] = _safe_div(op_income, revenue)
                row["ato_q"] = _safe_div(revenue, total_assets) if total_assets else np.nan

            if i >= 1:
                prev_gp = _safe_get(inc, "GrossProfit", i - 1)
                prev_rev_1 = _safe_get(inc, "TotalRevenue", i - 1)
                if prev_rev_1 and prev_rev_1 > 0 and prev_gp is not None:
                    prev_gm = prev_gp / prev_rev_1
                    curr_gm = row.get("gm_q", np.nan)
                    if not np.isnan(curr_gm):
                        row["gm_chg"] = curr_gm - prev_gm

                prev_op = _safe_get(inc, "OperatingIncome", i - 1)
                if prev_rev_1 and prev_rev_1 > 0 and prev_op is not None:
                    prev_opm = prev_op / prev_rev_1
                    curr_opm = row.get("op_margin_q", np.nan)
                    if not np.isnan(curr_opm):
                        row["op_margin_chg"] = curr_opm - prev_opm

            if i >= 4 and eps is not None:
                prev_eps_4 = _safe_get(inc, "DilutedEPS", i - 4)
                if prev_eps_4 is not None:
                    diffs = []
                    for j in range(max(0, i - 12), i):
                        e_j = _safe_get(inc, "DilutedEPS", j)
                        e_j4 = _safe_get(inc, "DilutedEPS", j - 4) if j >= 4 else None
                        if e_j is not None and e_j4 is not None:
                            diffs.append(e_j - e_j4)
                    std_diff = np.std(diffs) if len(diffs) > 1 else np.nan
                    if std_diff and std_diff > 0:
                        sue_val = (eps - prev_eps_4) / std_diff
                        row["sue_q"] = sue_val
                        row["sue"] = sue_val
                        if not np.isnan(prev_sue):
                            row["sue_chg"] = sue_val - prev_sue
                        prev_sue = sue_val

            if total_assets and total_assets > 0 and ocf is not None and net_income is not None:
                row["cfo_at"] = ocf / total_assets
                row["earn_quality"] = (ocf - net_income) / total_assets

            sga = _safe_get(inc, "SellingGeneralAndAdministration", i)
            if i >= 1 and sga is not None:
                prev_sga = _safe_get(inc, "SellingGeneralAndAdministration", i - 1)
                if prev_sga and prev_sga > 0:
                    row["sga_chg"] = sga / prev_sga - 1

            if equity and equity > 0 and net_income is not None:
                row["roe_q"] = net_income / equity
                if i >= 1:
                    prev_ni = _safe_get(inc, "NetIncome", i - 1)
                    prev_eq = _safe_get(bal, "TotalEquityGrossMinorityInterest", i - 1)
                    if prev_ni is not None and prev_eq and prev_eq > 0:
                        row["roe_chg"] = (net_income / equity) - (prev_ni / prev_eq)

            if total_assets and total_assets > 0 and ocf is not None and net_income is not None:
                row["acc_q"] = (net_income - ocf) / total_assets

            rd = _safe_get(inc, "ResearchAndDevelopment", i)
            if rd is not None and revenue and revenue > 0:
                row["rd_intensity"] = rd / revenue

            if i >= 4 and op_income is not None:
                prev_oi = _safe_get(inc, "OperatingIncome", i - 4)
                # Divide by |prev_oi| so a move from a loss to a profit is positive.
                if prev_oi:
                    row["oi_growth_yoy"] = (op_income - prev_oi) / abs(prev_oi)

            inventory = _safe_get(bal, "Inventory", i)
            if i >= 1 and inventory is not None and total_assets and total_assets > 0:
                prev_inv = _safe_get(bal, "Inventory", i - 1)
                if prev_inv is not None:
                    row["inv_chg"] = (inventory - prev_inv) / total_assets

            receivables = _safe_get(bal, "AccountsReceivable", i)
            if receivables is None:
                receivables = _safe_get(bal, "Receivables", i)
            if i >= 1 and receivables is not None and total_assets and total_assets > 0:
                prev_rec = _safe_get(bal, "AccountsReceivable", i - 1)
                if prev_rec is None:
                    prev_rec = _safe_get(bal, "Receivables", i - 1)
                if prev_rec is not None:
                    row["rec_chg"] = (receivables - prev_rec) / total_assets

            all_rows.append(row)

    rows = _carry_between_filings(pd.DataFrame(all_rows))
    return _divide_by_market_cap(rows, market_caps)


def _divide_by_market_cap(
    rows: pd.DataFrame, market_caps: pd.DataFrame
) -> pd.DataFrame:
    """Divide the value numerators by the market cap of the same month.

    Do this after the carry: the market cap changes each month between filings.
    A month without a market cap gets NaN.
    """
    if rows.empty:
        return rows
    me = rows[["ticker", "ym"]].merge(
        market_caps[["ticker", "ym", "me"]], on=["ticker", "ym"], how="left"
    )["me"]
    for col in ["bm", "ep", "cfp", "sp"]:
        rows[col] = rows[col] / me
    return rows


# A quarterly filer publishes every three months, so a filing is the newest
# public figure for at most that long before the next one is due.
_FILING_CADENCE_MONTHS = 3


def _carry_between_filings(rows: pd.DataFrame) -> pd.DataFrame:
    """Repeat each filing over the months it stays the latest public figure.

    Each quarter is stamped to a single month (quarter-end + the reporting
    lag), so two months in every three carried no fundamentals at all. The
    backtest fills missing features with 0.0, which for a cross-sectionally
    standardized column reads as "exactly average" — so bm, ep, roe and the
    rest were fabricated for two months out of three rather than absent.

    A filing does not stop being the newest public information the month after
    it lands. Carry it until the next filing supersedes it, and no longer than
    ``_FILING_CADENCE_MONTHS`` so a company that stops filing stops reporting
    instead of holding stale figures forever.

    This uses no future data: month t repeats the last filing published at or
    before t.
    """
    if rows.empty:
        return rows

    def _month_no(ym: str) -> int:
        y, m = ym.split("-")
        return int(y) * 12 + int(m) - 1

    out = []
    for _, group in rows.groupby("ticker", sort=False):
        group = group.sort_values("ym")
        published = [_month_no(v) for v in group["ym"]]
        # Each filing runs until the next one, the last for a full cadence.
        expires = published[1:] + [published[-1] + _FILING_CADENCE_MONTHS]
        for (_, row), start, end in zip(group.iterrows(), published, expires):
            for n in range(min(end - start, _FILING_CADENCE_MONTHS)):
                carried = row.copy()
                carried["ym"] = f"{(start + n) // 12}-{(start + n) % 12 + 1:02d}"
                out.append(carried)

    return pd.DataFrame(out).reset_index(drop=True)


def _safe_get(data: dict, field: str, idx: int):
    arr = data.get(field)
    if arr is None or idx < 0 or idx >= len(arr):
        return None
    val = arr[idx]
    if isinstance(val, (int, float)) and np.isnan(val):
        return None
    return float(val)


def _safe_div(num, den):
    if num is None or den is None or den == 0:
        return np.nan
    return num / den


def _ttm(data: dict, field: str, idx: int):
    vals = []
    for j in range(max(0, idx - 3), idx + 1):
        v = _safe_get(data, field, j)
        if v is not None:
            vals.append(v)
    # A trailing twelve months needs all four quarters; one quarter alone is
    # not an annual figure.
    return sum(vals) if len(vals) == 4 else np.nan
