"""AppTest for the Data Pipeline page in the Graphite theme (ticket T4)."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PAGE = str(Path(__file__).parent.parent / "dashboard" / "views" / "0_Data_Pipeline.py")
NAVY = ["#0B375D", "#4FC3E8", "#AFC6DD", "#7C97B4", "#1C6299", "#195379"]


def _panel():
    return pd.DataFrame({
        "permno": [1, 2, 1, 2],
        "ym": ["2020-01", "2020-01", "2020-02", "2020-02"],
    })


@pytest.mark.parametrize("df", [None, _panel()], ids=["no-data", "data"])
def test_page_runs_in_graphite(df):
    at = AppTest.from_file(PAGE, default_timeout=60)
    if df is not None:
        at.session_state["df"] = df
    at.run()

    assert not at.exception, at.exception
    assert any("background-color: #121417" in m.value for m in at.markdown)  # Graphite CSS is injected
    html = " ".join(m.value for m in at.markdown).upper()
    for hex_ in NAVY:
        assert hex_ not in html, hex_
    assert len(at.sidebar.children) == 0
    # Every control is still on the page.
    assert [s.label for s in at.selectbox] == ["Stock Universe", "History Window"]
    assert any(b.label == "Refresh Data" for b in at.button)
