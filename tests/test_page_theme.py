"""The shared components draw Graphite colours and no navy colour.

They need no page setup and no theme flag in the session.
"""

import pytest
from streamlit.testing.v1 import AppTest

from components.theme import GRAPHITE

NAVY_HEX = ["#0B375D", "#4FC3E8", "#AFC6DD", "#7C97B4", "#1C6299", "#F46A6A", "#34E0A1", "#F5B13D"]
NAVY_PRIMARY_RGB = "79,195,232"


def _script():
    import pandas as pd
    import streamlit as st
    from components import charts, metrics, theme, workflow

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


def _run():
    at = AppTest.from_function(_script, default_timeout=30).run()
    assert not at.exception, at.exception
    html = " ".join(m.value for m in at.markdown)
    figs = " ".join(at.session_state["figs"])
    return at, html, figs


def test_components_draw_graphite_colours_only():
    at, html, figs = _run()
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


@pytest.mark.parametrize("key", [
    "canvas", "surface", "raised", "hairline", "grid", "zeroline", "text",
    "text_secondary", "text_muted", "primary", "positive", "negative", "warning",
])
def test_palette_maps_every_component_key_to_graphite(key):
    from components.theme import palette
    assert palette()[key] in GRAPHITE.values()


def _component_script():
    import pandas as pd
    import streamlit as st
    from components import charts, metrics, theme

    st.session_state["layout_full"] = theme.base_layout()
    corr = pd.DataFrame([[1.0, 0.5], [0.5, 1.0]], index=["a", "b"], columns=["a", "b"])
    st.session_state["heatmap"] = charts.correlation_heatmap(corr).to_plotly_json()["layout"]
    metrics.banner("info", "Sharpe **1.20**, rank **top**")
    metrics.metric_card("Sharpe", "1.20")


def _run_components():
    at = AppTest.from_function(_component_script, default_timeout=30).run()
    assert not at.exception, at.exception
    html = [m.value for m in at.markdown]
    return at, html


def test_base_layout_sets_backgrounds_and_font():
    # The Streamlit frontend fills unset backgrounds and font with the
    # config.toml colours, which win over the template. So they are explicit.
    at, _ = _run_components()
    layout = at.session_state["layout_full"]
    assert layout["paper_bgcolor"] == GRAPHITE["panel"]
    assert layout["plot_bgcolor"] == GRAPHITE["panel"]
    assert layout["font"] == dict(family="IBM Plex Mono, monospace", size=11, color=GRAPHITE["text_secondary"])


def test_banner_renders_markdown_bold_as_html():
    _, html = _run_components()
    banner = next(h for h in html if "Sharpe" in h and "rank" in h)
    assert "Sharpe <b>1.20</b>, rank <b>top</b>" in banner
    assert "**" not in banner


def test_correlation_heatmap_height_and_automargin():
    at, _ = _run_components()
    layout = at.session_state["heatmap"]
    assert layout["height"] == 450
    assert layout["xaxis"]["automargin"] is True
    assert layout["yaxis"]["automargin"] is True


def _card(html):
    return next(h for h in html if ">Sharpe</p>" in h)


def test_metric_card_is_compact():
    _, html = _run_components()
    card = _card(html)
    assert "border-radius:2px;" in card
    assert f"border:1px solid {GRAPHITE['line']};" in card
    assert "font-size:18px;" in card
    assert "min-height:64px;" in card


def _margin_script():
    import streamlit as st
    from components import theme

    st.session_state["t"] = {
        "plain": theme.base_layout()["margin"]["t"],
        "title": theme.base_layout(title="T")["margin"]["t"],
        "title_no_legend": theme.base_layout(title="T", showlegend=False)["margin"]["t"],
        "own_margin": theme.base_layout(title="T", margin=dict(t=20))["margin"]["t"],
    }


def test_title_and_legend_get_room():
    # The legend sits at y=1.02, in the top margin with the title. At t=28
    # they overlap, so a titled chart with a legend gets a taller top margin.
    at = AppTest.from_function(_margin_script).run()
    assert not at.exception, at.exception
    assert at.session_state["t"] == {"plain": 28, "title": 56, "title_no_legend": 28, "own_margin": 20}

