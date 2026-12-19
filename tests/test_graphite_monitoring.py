"""AppTest for the Monitoring page on the Graphite theme (ticket T10)."""

from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

PAGE = str(Path(__file__).parent.parent / "dashboard" / "views" / "6_Monitoring.py")
MONTHS = [f"{y}-{m:02d}" for y in range(2015, 2020) for m in range(1, 13)]
OOS = [m for m in MONTHS if m >= "2018-01"]
NAVY_HEX = ["#0B375D", "#4FC3E8", "#AFC6DD", "#7C97B4", "#1C6299", "#195379"]


def _state():
    rng = np.random.default_rng(0)
    permnos = list(range(1, 31))
    df = pd.DataFrame(
        [(p, m) for m in MONTHS for p in permnos], columns=["permno", "ym"]
    )
    df["f1"] = rng.normal(size=len(df))
    df["f2"] = rng.normal(size=len(df))
    predictions = {
        m: pd.DataFrame({"permno": permnos, "pred": rng.normal(size=30),
                         "y_raw": rng.normal(size=30)})
        for m in OOS
    }
    # IC near zero and a negative last month: two red alerts, so the
    # "What to do" button is drawn too.
    ic = pd.Series(0.0, index=OOS)
    ic.iloc[-1] = -0.05
    result = {
        "ic": ic,
        "turnover": pd.Series(0.05, index=OOS),
        "monthly_returns": pd.Series(0.01, index=OOS),
    }
    params = {"features": ["f1", "f2"], "oos_start": "2018-01", "retrain_freq": 12,
              "window_type": "expanding", "rolling_window": None}
    return df, result, predictions, params


def _page():
    df, result, predictions, params = _state()
    at = AppTest.from_file(PAGE, default_timeout=120)
    at.session_state["df"] = df
    at.session_state["backtest_result"] = result
    at.session_state["backtest_predictions"] = predictions
    at.session_state["backtest_params"] = params
    at.session_state["pinned_configs"] = [
        {"label": "Pin A", "result": result, "predictions": predictions, "params": params}
    ]
    return at.run()


def _output(at):
    html = " ".join(m.value for m in at.markdown)
    figs = " ".join(e.proto.spec for e in at.get("plotly_chart"))
    return html + figs


def test_page_runs_on_graphite_with_no_navy_and_no_sidebar():
    at = _page()

    assert not at.exception, at.exception
    assert any("background-color: #121417" in m.value for m in at.markdown)  # Graphite CSS is injected
    assert len(at.get("plotly_chart")) == 3
    out = _output(at).upper()
    for hex_ in NAVY_HEX:
        assert hex_ not in out, hex_
    assert len(at.sidebar.children) == 0
    # The frontend paints unset backgrounds with the navy config colours.
    for chart in at.get("plotly_chart"):
        assert chart.proto.theme == ""
        assert '"paper_bgcolor":"#1A1D22"' in chart.proto.spec


def test_view_config_selectbox_is_in_the_page_body():
    at = _page()

    box = at.main.selectbox[0]
    assert box.label == "View config"
    assert box.options == ["Current Run", "Pin A"]
    box.set_value("Pin A").run()
    assert not at.exception, at.exception
