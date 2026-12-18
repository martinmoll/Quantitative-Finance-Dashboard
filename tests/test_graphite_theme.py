"""Tests for the Graphite design tokens, Plotly template and CSS injection."""

import re

import plotly.io as pio
import pytest

from components import theme
from components.theme import COLORS


def _luminance(hex_color):
    """Return the WCAG relative luminance of a #RRGGBB colour."""
    channels = []
    for i in (1, 3, 5):
        c = int(hex_color[i:i + 2], 16) / 255
        channels.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = channels
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(fg, bg):
    hi, lo = sorted((_luminance(fg), _luminance(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_graphite_template_registered_with_spec_values():
    g = theme.GRAPHITE
    layout = pio.templates["graphite"].layout
    assert layout.paper_bgcolor == g["panel"]
    assert layout.plot_bgcolor == g["panel"]
    assert "IBM Plex Mono" in layout.font.family
    assert layout.font.size == 11
    assert layout.font.color == g["text_secondary"]
    assert list(layout.colorway) == [
        g["info"], g["benchmark"], g["accent"], g["positive"], "#A78BFA", "#2DD4BF",
    ]
    for axis in (layout.xaxis, layout.yaxis):
        assert axis.gridcolor == g["grid"]
        assert axis.zerolinecolor == g["line"]
        assert axis.linecolor == g["line"]
    assert (layout.legend.orientation, layout.legend.y, layout.legend.x) == ("h", 1.02, 0)
    assert layout.hoverlabel.bgcolor == g["raised"]
    assert layout.hoverlabel.bordercolor == g["line"]
    assert "IBM Plex Mono" in layout.hoverlabel.font.family
    assert (layout.margin.t, layout.margin.b, layout.margin.l, layout.margin.r) == (28, 32, 48, 12)


@pytest.mark.parametrize("fg", [
    "text", "text_secondary", "text_muted", "accent", "info",
    "benchmark", "positive", "negative", "warning",
])
@pytest.mark.parametrize("bg", ["canvas", "panel", "raised"])
def test_text_colours_meet_wcag_aa(fg, bg):
    g = theme.GRAPHITE
    assert _contrast(g[fg], g[bg]) >= 4.5


def test_inject_graphite_theme_uses_only_graphite_colours(monkeypatch):
    written = []
    monkeypatch.setattr(theme.st, "markdown", lambda body, **kw: written.append((body, kw)))
    theme.inject_graphite_theme()
    assert all(kw.get("unsafe_allow_html") is True for _, kw in written)
    css = "".join(body for body, _ in written)
    allowed = {v.upper() for v in theme.GRAPHITE.values()}
    found = {h.upper() for h in re.findall(r"#[0-9A-Fa-f]{6}", css)}
    assert found, "CSS has no colours"
    assert found <= allowed
    # Only 6-digit hex is allowed, so a stray colour in another form also fails.
    assert not re.search(r"#[0-9A-Fa-f]{8}\b|#[0-9A-Fa-f]{3}\b|rgba?\(|hsla?\(", css)
    assert not re.search(r":\s*(white|black)\b", css)
    assert "st-key-gr-panel" in css


def test_primary_button_text_meets_wcag_aa():
    g = theme.GRAPHITE
    assert _contrast(g["canvas"], g["accent"]) >= 4.5


def test_alpha_template_unchanged():
    assert pio.templates["alpha"].layout.paper_bgcolor == COLORS["canvas"]
