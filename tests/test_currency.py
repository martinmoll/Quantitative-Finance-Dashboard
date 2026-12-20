import numpy as np
import pandas as pd
from core.currency import to_nok_unhedged

# A strategy return under label m is earned over month m+1. USDNOK under
# label m is the move over month m. The conversion uses the month the
# return was earned, and keeps the formation-month label.


def test_compounds_return_with_fx_of_the_month_earned():
    rets = pd.Series({"2020-01": 0.10, "2020-02": -0.05})
    fx = pd.Series({"2020-02": 0.02, "2020-03": 0.03})

    nok = to_nok_unhedged(rets, fx)

    # (1+0.10)(1+0.02)-1 = 0.122 ; (1-0.05)(1+0.03)-1 = -0.0215
    np.testing.assert_allclose(nok["2020-01"], 0.122)
    np.testing.assert_allclose(nok["2020-02"], -0.0215)


def test_flat_book_has_no_fx_return_from_its_formation_month():
    """A 0% USD book formed in January earns February's USDNOK, not January's."""
    rets = pd.Series({"2020-01": 0.0})
    fx = pd.Series({"2020-01": 0.10, "2020-02": 0.0})

    nok = to_nok_unhedged(rets, fx)

    assert nok["2020-01"] == 0.0


def test_zero_fx_is_identity():
    rets = pd.Series({"2020-01": 0.10, "2020-02": -0.05})
    fx = pd.Series({"2020-02": 0.0, "2020-03": 0.0})

    nok = to_nok_unhedged(rets, fx)

    pd.testing.assert_series_equal(nok, rets)


def test_missing_fx_month_is_dropped():
    rets = pd.Series({"2020-01": 0.10, "2020-02": -0.05})
    fx = pd.Series({"2020-02": 0.02})  # no March observation

    nok = to_nok_unhedged(rets, fx)

    assert list(nok.index) == ["2020-01"]
