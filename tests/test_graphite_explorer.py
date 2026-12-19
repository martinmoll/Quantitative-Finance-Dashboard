"""The Data Explorer page (page 1) draws in Graphite.

The page must run with no exception, show no navy colour in its HTML or in
its charts, and draw no widget in the sidebar.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

PAGE = str(Path(__file__).parent.parent / "dashboard" / "pages" / "1_Data_Explorer.py")
NAVY_HEX = ["#0B375D", "#4FC3E8", "#AFC6DD", "#7C97B4", "#1C6299", "#195379"]


def _panel():
    rng = np.random.default_rng(0)
    months = [f"2018-{m:02d}" for m in range(1, 13)]
    rows = []
    for ym in months:
        for permno in range(10001, 10031):
            rows.append({"ym": ym, "permno": permno, "y_xs": rng.normal()})
    df = pd.DataFrame(rows)
    for i in range(8):
        df[f"f{i}_xs"] = rng.normal(size=len(df))
    df.loc[df.index[::7], "f0_xs"] = np.nan  # so the missing-data chart draws
    return df


def _run(df):
    at = AppTest.from_file(PAGE, default_timeout=60)
    if df is not None:
        at.session_state["df"] = df
    return at.run()


def _output(at):
    html = " ".join(m.value for m in at.markdown)
    figs = " ".join(c.proto.spec for c in at.get("plotly_chart"))
    return (html + " " + figs).upper()


def test_page_runs_in_graphite_with_no_navy_and_no_sidebar():
    at = _run(_panel())

    assert not at.exception, at.exception
    assert any("background-color: #121417" in m.value for m in at.markdown)  # Graphite CSS is injected
    assert len(at.get("plotly_chart")) == 4
    out = _output(at)
    for hex_ in NAVY_HEX:
        assert hex_ not in out, hex_
    assert len(at.sidebar.children) == 0


def test_empty_state_runs_in_graphite():
    at = _run(None)

    assert not at.exception, at.exception
    assert any("background-color: #121417" in m.value for m in at.markdown)  # Graphite CSS is injected
    assert len(at.error) == 1
