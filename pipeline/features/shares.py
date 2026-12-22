"""Put the public share counts on the same split basis as the Yahoo price."""

import numpy as np
import pandas as pd

# Yahoo can give a count on the wrong split basis near the split date. In the
# S&P 500 this starts up to about ten months before the split (BRO, FISV 2018).
_REPAIR_WINDOW_DAYS = 365
# A larger step from the previous count is a real change, not a wrong basis.
_REPAIR_MAX_STEP = 0.10


def shares_on_price_basis(
    counts: pd.Series | None, splits: pd.Series | None
) -> pd.Series:
    """Share counts by public date, on the split basis of today's price data.

    Yahoo divides old prices by all later splits. Thus each raw count is
    multiplied by the split ratios after its date. This uses later splits, but
    it is not look-ahead: price x shares stays the market cap of that date.

    Near a split, Yahoo can give a count on the wrong basis for some months, or
    a count that is multiplied two times. The repair multiplies or divides by
    the split ratio when that gives almost the previous count. A wrong first
    count has no previous count: it stays, and the repair can follow it.
    """
    counts = _by_day(counts)
    counts = counts[counts > 0]  # also drops NaN
    splits = _by_day(splits)

    values = []
    for date, count in counts.items():
        value = count * splits[splits.index > date].prod()
        if values:
            prev = values[-1]
            candidates = [
                value * ratio ** k
                for split_date, ratio in splits.items()
                if _is_real_split(ratio)
                and abs((split_date - date).days) <= _REPAIR_WINDOW_DAYS
                for k in (-2, -1, 1, 2)
            ]
            candidates = [c for c in candidates if abs(c / prev - 1) <= _REPAIR_MAX_STEP]
            value = min([value] + candidates, key=lambda c: abs(np.log(c / prev)))
        values.append(value)

    out = pd.Series(values, index=counts.index, dtype=float)
    return out[~out.index.duplicated(keep="last")]


def _by_day(series: pd.Series | None) -> pd.Series:
    """Sorted float series on tz-naive dates. The order in a date is kept."""
    if series is None or series.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    out = series.astype(float)
    out.index = out.index.tz_localize(None).normalize()
    return out.sort_index(kind="stable")


def _is_real_split(ratio: float) -> bool:
    """False for spin-offs, which Yahoo lists as splits with odd ratios."""
    size = max(ratio, 1 / ratio)
    whole = round(size)
    return (whole >= 2 and abs(size - whole) <= 0.01) or abs(size - 1.5) <= 0.01
