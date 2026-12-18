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


def _component_script(inject):
    import pandas as pd
    import streamlit as st
    from components import charts, metrics, theme

    getattr(theme, inject)()
    st.session_state["layout_full"] = theme.base_layout()
    corr = pd.DataFrame([[1.0, 0.5], [0.5, 1.0]], index=["a", "b"], columns=["a", "b"])
    st.session_state["heatmap"] = charts.correlation_heatmap(corr).to_plotly_json()["layout"]
    metrics.banner("info", "Sharpe **1.20**, rank **top**")
    metrics.metric_card("Sharpe", "1.20")


def _run_components(inject):
    at = AppTest.from_function(_component_script, args=(inject,), default_timeout=30).run()
    assert not at.exception, at.exception
    html = [m.value for m in at.markdown if "<style>" not in m.value]
    return at, html


def test_graphite_base_layout_sets_backgrounds_and_font():
    # The Streamlit frontend fills unset backgrounds and font with the navy
    # config.toml colours, which win over the template. So they are explicit.
    at, _ = _run_components("inject_graphite_theme")
    layout = at.session_state["layout_full"]
    assert layout["paper_bgcolor"] == GRAPHITE["panel"]
    assert layout["plot_bgcolor"] == GRAPHITE["panel"]
    assert layout["font"] == dict(family="IBM Plex Mono, monospace", size=11, color=GRAPHITE["text_secondary"])


def test_navy_base_layout_is_unchanged():
    at, _ = _run_components("inject_theme")
    assert set(at.session_state["layout_full"]) == {"template", "height", "margin"}


@pytest.mark.parametrize("inject", ["inject_theme", "inject_graphite_theme"])
def test_banner_renders_markdown_bold_as_html(inject):
    _, html = _run_components(inject)
    banner = next(h for h in html if "Sharpe" in h and "rank" in h)
    assert "Sharpe <b>1.20</b>, rank <b>top</b>" in banner
    assert "**" not in banner


def test_correlation_heatmap_height_and_automargin():
    at, _ = _run_components("inject_graphite_theme")
    layout = at.session_state["heatmap"]
    assert layout["height"] == 450
    assert layout["xaxis"]["automargin"] is True
    assert layout["yaxis"]["automargin"] is True
    at, _ = _run_components("inject_theme")
    layout = at.session_state["heatmap"]
    assert layout["height"] == 600
    assert "automargin" not in layout.get("xaxis", {})
    assert "automargin" not in layout.get("yaxis", {})


def _card(html):
    return next(h for h in html if ">Sharpe</p>" in h)


def test_graphite_metric_card_is_compact():
    _, html = _run_components("inject_graphite_theme")
    card = _card(html)
    assert "border-radius:2px;" in card
    assert f"border:1px solid {GRAPHITE['line']};" in card
    assert "font-size:18px;" in card
    assert "min-height:64px;" in card


def test_navy_metric_card_is_unchanged():
    _, html = _run_components("inject_theme")
    card = _card(html)
    assert "border-radius:10px;" in card
    assert "font-size:24px;" in card
    assert "min-height:90px;" in card


def _margin_script(inject):
    import streamlit as st
    from components import theme

    getattr(theme, inject)()
    st.session_state["t"] = {
        "plain": theme.base_layout()["margin"]["t"],
        "title": theme.base_layout(title="T")["margin"]["t"],
        "title_no_legend": theme.base_layout(title="T", showlegend=False)["margin"]["t"],
        "own_margin": theme.base_layout(title="T", margin=dict(t=20))["margin"]["t"],
    }


def test_graphite_title_and_legend_get_room():
    # The legend sits at y=1.02, in the top margin with the title. At t=28
    # they overlap, so a titled chart with a legend gets a taller top margin.
    at = AppTest.from_function(_margin_script, args=("inject_graphite_theme",)).run()
    assert not at.exception, at.exception
    assert at.session_state["t"] == {"plain": 28, "title": 56, "title_no_legend": 28, "own_margin": 20}


def test_navy_top_margin_is_unchanged():
    at = AppTest.from_function(_margin_script, args=("inject_theme",)).run()
    assert not at.exception, at.exception
    assert at.session_state["t"] == {"plain": 40, "title": 40, "title_no_legend": 40, "own_margin": 20}
