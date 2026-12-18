"""The shared components follow the theme of the page that calls them.

A page sets the theme flag with its inject function. Under the navy flag the
components draw navy colours. Under the Graphite flag they draw Graphite
colours and no navy colour.
"""

import pytest
from streamlit.testing.v1 import AppTest

from components.theme import COLORS, GRAPHITE

NAVY_HEX = ["#0B375D", "#4FC3E8", "#AFC6DD", "#7C97B4", "#1C6299", "#F46A6A", "#34E0A1", "#F5B13D"]
NAVY_PRIMARY_RGB = "79,195,232"


def _script(inject):
    import pandas as pd
    import streamlit as st
    from components import charts, metrics, theme, workflow

    getattr(theme, inject)()

    idx = [f"2015-{m:02d}" for m in range(1, 13)]
    rets = pd.Series([0.01, -0.02] * 6, index=idx)
    st.session_state["figs"] = [
        charts.drawdown_chart({"Strategy": rets}).to_json(),
        charts.rolling_metric_chart(rets, window=4).to_json(),
    ]
    layout = theme.base_layout()
    st.session_state["layout"] = (layout["template"], layout["height"], layout["margin"]["t"])
    st.session_state["layout_override"] = theme.base_layout(height=250)["height"]

    metrics.metric_card("Sharpe", "1.20", chip="OK", delta="+0.1")
    for kind in ("success", "info", "warning", "error"):
        metrics.banner(kind, "Headline")
    workflow.render_empty_state("results")  # no backtest_result in session


def _run(inject):
    at = AppTest.from_function(_script, args=(inject,), default_timeout=30).run()
    assert not at.exception, at.exception
    # The first markdown is the injected theme CSS. The rest is component HTML.
    html = " ".join(m.value for m in at.markdown if "<style>" not in m.value)
    figs = " ".join(at.session_state["figs"])
    return at, html, figs


def test_navy_flag_draws_navy_colours():
    at, html, figs = _run("inject_theme")
    assert COLORS["text_secondary"] in html          # metric label, empty state
    assert COLORS["primary"] in html                  # metric card accent bar
    assert f"rgba({NAVY_PRIMARY_RGB},0.08)" in html   # info banner tint
    assert COLORS["negative"] in figs                 # drawdown line
    assert f"rgba({NAVY_PRIMARY_RGB},0.15)" in figs   # rolling band
    assert at.session_state["layout"] == ("alpha", 400, 40)
    assert at.session_state["layout_override"] == 250


def test_graphite_flag_draws_graphite_colours_only():
    at, html, figs = _run("inject_graphite_theme")
    assert GRAPHITE["text_secondary"] in html
    assert GRAPHITE["info"] in html
    assert GRAPHITE["panel"] in html                  # metric card background
    assert GRAPHITE["negative"] in figs
    out = (html + figs).upper()
    for navy in NAVY_HEX:
        assert navy.upper() not in out, navy
    assert NAVY_PRIMARY_RGB not in out
    assert at.session_state["layout"] == ("graphite", 300, 28)
    assert at.session_state["layout_override"] == 250


def test_ledger_flag_keeps_navy_components():
    at, html, figs = _run("inject_ledger_theme")
    assert COLORS["primary"] in html
    assert COLORS["negative"] in figs
    assert at.session_state["layout"] == ("alpha", 400, 40)


@pytest.mark.parametrize("key", list(COLORS))
def test_graphite_as_colors_has_every_navy_key(key):
    from components.theme import GRAPHITE_AS_COLORS
    assert GRAPHITE_AS_COLORS[key] in GRAPHITE.values()
