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


def _graphite_css(monkeypatch):
    written = []
    monkeypatch.setattr(theme.st, "markdown", lambda body, **kw: written.append(body))
    theme.inject_graphite_theme()
    return "".join(written)


def _rule(css, selector):
    """Return the declarations of the rule whose selector list contains selector."""
    for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        if selector in sel:
            return body
    return None


def test_mono_class_wins_over_the_markdown_font_rule(monkeypatch):
    # The Sans rule is [stMain] [stMarkdownContainer] :is(p, ...): (0,2,1).
    # [stMain] [stMarkdownContainer] .mono is (0,3,0), so it wins.
    body = _rule(_graphite_css(monkeypatch), '[data-testid="stMain"] [data-testid="stMarkdownContainer"] .mono')
    assert body is not None and "IBM Plex Mono" in body


def test_markdown_has_no_negative_bottom_margin(monkeypatch):
    # Streamlit gives the container margin-bottom: -16px. With a 6px gap the
    # block then overlaps the next element. The rule selector is exact.
    css = _graphite_css(monkeypatch)
    assert re.search(r'\n\[data-testid="stMain"\] \[data-testid="stMarkdownContainer"\] \{ margin-bottom: 0; \}', css)


@pytest.mark.parametrize("tag, size", [("h2", "16px"), ("h3", "14px")])
def test_headings_are_compact(monkeypatch, tag, size):
    body = _rule(_graphite_css(monkeypatch), f'[data-testid="stHeading"] {tag}')
    assert body is not None
    assert f"font-size: {size}" in body and "font-weight: 600" in body


def test_multiselect_tags_use_raised_fill_and_text_colour(monkeypatch):
    g = theme.GRAPHITE
    css = _graphite_css(monkeypatch)
    fill = _rule(css, '[data-testid="stMain"] [data-baseweb="tag"]')
    assert g["raised"] in fill and g["line"] in fill
    text = _rule(css, '[data-testid="stMain"] [data-baseweb="tag"] *')
    assert g["text"] in text
    assert _contrast(g["text"], g["raised"]) >= 4.5


@pytest.mark.parametrize("kind, fill", [("primary", "accent"), ("secondary", "panel")])
def test_form_submit_buttons_are_styled_like_buttons(monkeypatch, kind, fill):
    body = _rule(_graphite_css(monkeypatch), f'[data-testid="stBaseButton-{kind}FormSubmit"]')
    assert body is not None and f'background: {theme.GRAPHITE[fill]}' in body


def test_main_area_buttons_have_2px_radius(monkeypatch):
    css = _graphite_css(monkeypatch)
    for kind in ("primary", "secondary", "primaryFormSubmit", "secondaryFormSubmit"):
        sels = [sel for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)
                if f'stBaseButton-{kind}"' in sel and "border-radius: 2px" in body]
        assert sels, kind
