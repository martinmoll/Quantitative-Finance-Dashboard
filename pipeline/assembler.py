"""Assemble features into final panel dataset matching the 229-column schema."""

import logging
import pandas as pd
import numpy as np

from pipeline.config import (
    PARQUET_PATH, CSV_PATH, RAW_FEATURE_COLS, RED_FEATURES,
    TARGET_COLS, FACTOR_COLS, DATA_DIR, XS_FEATURE_COLS, dataset_paths,
    CACHE_DIR,
)

logger = logging.getLogger(__name__)


_PERMNO_REGISTRY = CACHE_DIR / "permno_registry.csv"
_PERMNO_START = 10_000


def _load_registry() -> dict[str, int]:
    if _PERMNO_REGISTRY.exists():
        reg = pd.read_csv(_PERMNO_REGISTRY)
        return dict(zip(reg["ticker"].astype(str), reg["permno"].astype(int)))
    return {}


def ticker_permno(ticker: str) -> int:
    """Stable, collision-free security id for a ticker.

    This was ``abs(hash(ticker)) % 100000``. Python randomizes string hashing
    per process, so every pipeline run minted new ids and the same stock ended
    up as several unrelated securities in the panel — 483 of 510 tickers had up
    to 4 permnos each, and 4 ids collided onto more than one ticker.

    That breaks everything keyed on permno: the forward-return backfill maps
    month t to month t+1 by permno, ``build_returns_history`` pivots on it (so a
    stock's history fragments and the covariance falls back to the identity),
    and turnover compares weights across months by it.

    Ids are assigned incrementally and persisted, so a ticker keeps its id for
    the life of the registry.
    """
    reg = _load_registry()
    if ticker in reg:
        return reg[ticker]
    new_id = max(reg.values(), default=_PERMNO_START) + 1
    reg[ticker] = new_id
    _PERMNO_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sorted(reg.items()), columns=["ticker", "permno"]).to_csv(
        _PERMNO_REGISTRY, index=False
    )
    return new_id


def assign_permnos(tickers) -> dict[str, int]:
    """Ids for many tickers, writing the registry once rather than per ticker."""
    reg = _load_registry()
    nxt = max(reg.values(), default=_PERMNO_START) + 1
    added = False
    for t in sorted(set(map(str, tickers))):
        if t not in reg:
            reg[t] = nxt
            nxt += 1
            added = True
    if added:
        _PERMNO_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(sorted(reg.items()), columns=["ticker", "permno"]).to_csv(
            _PERMNO_REGISTRY, index=False
        )
    return reg


def cross_sectional_standardize(
    df: pd.DataFrame, cols: list[str]
) -> pd.DataFrame:
    result = df.copy()
    for col in cols:
        if col not in result.columns:
            continue
        xs_col = f"{col}_xs"
        grouped = result.groupby("ym")[col]
        mean = grouped.transform("mean")
        std = grouped.transform("std")
        result[xs_col] = (result[col] - mean) / std.replace(0, np.nan)
    return result


def fill_red_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for col in RED_FEATURES:
        if col not in result.columns:
            result[col] = np.nan
    return result


def validate_schema(df: pd.DataFrame) -> list[str]:
    required = {"permno", "ym", "y_xs", "y_raw", "Mkt_RF", "rf_ff"}
    return sorted(required - set(df.columns))


def assemble_month(
    price_features: pd.DataFrame,
    fundamental_features: pd.DataFrame | None,
    peer_features: pd.DataFrame,
    macro_features: pd.DataFrame,
    factors: pd.DataFrame,
    ticker_to_permno: dict[str, int] | None = None,
) -> pd.DataFrame:
    merged = price_features.copy()

    if fundamental_features is not None and not fundamental_features.empty:
        fund_cols = [c for c in fundamental_features.columns
                     if c not in ["ticker", "ym"] and c not in merged.columns]
        if fund_cols:
            merged = merged.merge(
                fundamental_features[["ticker", "ym"] + fund_cols],
                on=["ticker", "ym"],
                how="left",
            )

    peer_cols = [c for c in peer_features.columns
                 if c not in ["ticker", "ym", "sector", "industry"]
                 and c not in merged.columns]
    if peer_cols and len(peer_features) == len(merged):
        for col in peer_cols:
            merged[col] = peer_features[col].values

    if "sector" in peer_features.columns and "sector" not in merged.columns:
        merged["sector"] = peer_features["sector"].values
    if "industry" in peer_features.columns and "industry" not in merged.columns:
        merged["industry"] = peer_features["industry"].values

    if not macro_features.empty and "ym" in macro_features.columns:
        macro_cols = [c for c in macro_features.columns if c != "ym" and c not in merged.columns]
        if macro_cols:
            merged = merged.merge(macro_features[["ym"] + macro_cols], on="ym", how="left")

    merged = fill_red_features(merged)

    if "ret_2_12" in merged.columns and "macro_unc_1m" in merged.columns:
        merged["mom_x_unc"] = merged["ret_2_12"] * merged["macro_unc_1m"]
    if "bm" in merged.columns and "fin_unc_1m" in merged.columns:
        merged["val_x_finunc"] = merged["bm"] * merged["fin_unc_1m"]
    if "beta" in merged.columns and "mkt_ret_dispersion" in merged.columns:
        merged["beta_x_disp"] = merged["beta"] * merged["mkt_ret_dispersion"]

    for col in RAW_FEATURE_COLS:
        if col not in merged.columns:
            merged[col] = np.nan

    merged = cross_sectional_standardize(merged, XS_FEATURE_COLS)

    for col in XS_FEATURE_COLS:
        xs_col = f"{col}_xs"
        if xs_col not in merged.columns:
            merged[xs_col] = np.nan

    if ticker_to_permno:
        merged["permno"] = merged["ticker"].map(ticker_to_permno)
    else:
        merged["permno"] = merged["ticker"].map(assign_permnos(merged["ticker"]))

    if not factors.empty:
        factor_monthly = factors.reset_index()
        if "ym" not in factor_monthly.columns and "date" in factor_monthly.columns:
            factor_monthly = factor_monthly.rename(columns={"date": "ym"})
        avail_factor_cols = [c for c in FACTOR_COLS if c in factor_monthly.columns]
        if avail_factor_cols:
            merged = merged.merge(
                factor_monthly[["ym"] + avail_factor_cols],
                on="ym", how="left",
            )

    for col in FACTOR_COLS:
        if col not in merged.columns:
            merged[col] = np.nan

    merged["y_raw"] = np.nan
    merged["y_xs"] = np.nan
    if "ret_1" in merged.columns and "rf_ff" in merged.columns:
        merged["ret_excess"] = merged["ret_1"] - merged["rf_ff"].fillna(0)
    else:
        merged["ret_excess"] = np.nan
    merged["ret_adj"] = merged["ret_excess"]

    # append_to_dataset sets the real value from the join months.
    merged["in_sp500"] = np.nan
    for col in ["exchcd", "siccd"]:
        if col not in merged.columns:
            merged[col] = 0

    return merged


def _sp500_flag(df: pd.DataFrame, join_months: dict[str, str] | None) -> pd.Series:
    """1.0 from the join month, 0.0 before it, NaN when the join month is unknown.

    The join month counts, because the pick is made at the end of the month.
    """
    joined = df["ticker"].map(join_months or {})
    return (df["ym"] >= joined.fillna("")).astype(float).where(joined.notna())


def append_to_dataset(
    new_data: pd.DataFrame,
    region: str = "US",
    join_months: dict[str, str] | None = None,
) -> pd.DataFrame:
    parquet_path, csv_path = dataset_paths(region)

    if parquet_path.exists():
        existing = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        existing = pd.read_csv(csv_path)
    else:
        existing = pd.DataFrame()

    if existing.empty:
        combined = new_data
    else:
        new_months = set(new_data["ym"].unique())
        existing = existing[~existing["ym"].isin(new_months)]
        combined = pd.concat([existing, new_data], ignore_index=True)

    combined = combined.drop_duplicates(subset=["ym", "permno"], keep="first")
    combined = combined.sort_values(["ym", "permno"]).reset_index(drop=True)

    # Set all months: the old months in the file can hold a wrong 1. A stored 0
    # is always from a join month, so keep it when the stock is no longer in the list.
    flag = _sp500_flag(combined, join_months)
    combined["in_sp500"] = flag.mask(flag.isna() & (combined["in_sp500"] == 0), 0.0)

    _backfill_forward_returns(combined)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(parquet_path, index=False)
    combined.to_csv(csv_path, index=False)

    return combined


def _backfill_forward_returns(df: pd.DataFrame):
    months = sorted(df["ym"].unique())
    for i in range(len(months) - 1):
        curr_ym = months[i]
        next_ym = months[i + 1]

        curr_mask = df["ym"] == curr_ym
        next_mask = df["ym"] == next_ym

        if df.loc[curr_mask, "y_raw"].isna().all():
            next_month = df.loc[next_mask, ["permno", "ret_1"]].drop_duplicates(subset="permno").set_index("permno")
            if "ret_1" in next_month.columns:
                curr_permnos = df.loc[curr_mask, "permno"]
                fwd_ret = curr_permnos.map(next_month["ret_1"])
                df.loc[curr_mask, "y_raw"] = fwd_ret.values

                valid = fwd_ret.dropna()
                if len(valid) > 1:
                    mean_ret = valid.mean()
                    std_ret = valid.std()
                    if std_ret > 0:
                        df.loc[curr_mask, "y_xs"] = (
                            (fwd_ret - mean_ret) / std_ret
                        ).values
