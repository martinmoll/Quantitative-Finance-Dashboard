# dashboard/pages/9_Strategy_Rules.py
"""Page 9: Strategy Rules — every rule that shapes a backtest, behind a password."""

import hmac
import html
import re

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from components.strategy_rules_content import RULES, CHECKS, TRIED_AND_REMOVED
from components.theme import inject_graphite_theme, GRAPHITE as G

st.set_page_config(page_title="Strategy Rules", layout="wide")
inject_graphite_theme()
# The Graphite CSS styles stBaseButton-primary but not the form submit button.
# Give the Unlock button the same amber fill.
st.markdown(
    f'<style>[data-testid="stMain"] [data-testid="stBaseButton-primaryFormSubmit"] {{'
    f'background:{G["accent"]};border-color:{G["accent"]};color:{G["canvas"]};}}'
    f'[data-testid="stMain"] [data-testid="stBaseButton-primaryFormSubmit"] p {{color:inherit;}}</style>',
    unsafe_allow_html=True,
)

SECRET_KEY = "strategy_rules_password"
UNLOCKED = "strategy_rules_unlocked"

# The order the data passes through the rules.
STAGES = ["Universe", "Features", "Model", "Universe filters", "Selection", "Weights", "Cash gate", "Costs"]

st.markdown(
    f'<p class="mono" style="margin:0;font-size:12px;letter-spacing:.06em;text-transform:uppercase;'
    f'color:{G["text_secondary"]};"><span style="color:{G["accent"]};font-weight:600;">RULE</span> &middot; Reference</p>'
    f'<h1 style="margin:2px 0 8px;padding:0;font-size:20px;font-weight:600;'
    f'line-height:1.2;color:{G["text"]};">Strategy Rules</h1>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Password gate. Nothing below the gate renders until the session is unlocked.
# ---------------------------------------------------------------------------
if not st.session_state.get(UNLOCKED):
    try:
        expected = st.secrets.get(SECRET_KEY)
    except StreamlitSecretNotFoundError:
        # No secrets file at all. Streamlit raises on access in this case.
        expected = None
    if not expected:
        st.warning(
            f'This page is locked and has no password. Add `{SECRET_KEY} = "..."` '
            "to `.streamlit/secrets.toml`, then reload the page."
        )
        st.stop()

    with st.form("strategy_rules_gate"):
        entered = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Unlock", type="primary")
    if not submitted:
        st.stop()
    if not hmac.compare_digest(entered.encode("utf-8"), str(expected).encode("utf-8")):
        st.error("Wrong password.")
        st.stop()
    st.session_state[UNLOCKED] = True
    st.rerun()


# ---------------------------------------------------------------------------
# Graphite render helpers, local to this page as on page 4.
# ---------------------------------------------------------------------------
def _t(text):
    """Escape content for raw HTML. Raw HTML does not parse Markdown, so
    `code` spans become mono spans here."""
    return re.sub(r"`(.+?)`", r'<span class="mono">\1</span>', html.escape(text))


def _code_path(dotted):
    """core.portfolio._select -> dashboard/core/portfolio.py · _select"""
    module, _, func = dotted.rpartition(".")
    path = module.replace(".", "/") + ".py"
    if not path.startswith("pipeline/"):
        path = "dashboard/" + path
    return f"{path} &middot; {func}"


def _eyebrow(text):
    st.markdown(
        f'<p class="mono" style="margin:14px 0 6px;font-size:12px;letter-spacing:.06em;'
        f'text-transform:uppercase;color:{G["text_secondary"]};">{html.escape(text)}</p>',
        unsafe_allow_html=True,
    )


def _rows(pairs, label_width="140px"):
    """Label / value grid inside a card."""
    cells = "".join(
        f'<span style="font-size:12px;font-weight:500;letter-spacing:.04em;text-transform:uppercase;'
        f'color:{G["text_secondary"]};padding-top:2px;">{label}</span>'
        f'<span style="font-size:13px;line-height:1.5;color:{G["text"]};">{value}</span>'
        for label, value in pairs
    )
    return (f'<div style="display:grid;grid-template-columns:minmax(90px,{label_width}) 1fr;gap:6px 16px;'
            f'margin:8px 0 12px;">{cells}</div>')


def _card_title(title, sub=None):
    sub_html = (f'<p style="margin:4px 0 0;font-size:13px;line-height:1.5;color:{G["text"]};">{sub}</p>'
                if sub else "")
    return (f'<h3 style="margin:0;padding:0;font-size:14px;font-weight:600;color:{G["text"]};">'
            f'{html.escape(title)}</h3>{sub_html}')


def _flow():
    """Stage boxes in a row with arrows. The row wraps on narrow screens."""
    parts = []
    for i, stage in enumerate(STAGES):
        names = [r["title"] for r in RULES if r["stage"] == stage]
        body = "".join(f'<li style="margin:2px 0;">{html.escape(n)}</li>' for n in names) or \
            f'<li style="margin:2px 0;color:{G["text_secondary"]};">Today\'s index members (no rule)</li>'
        parts.append(
            f'<div style="flex:1 1 100px;background:{G["panel"]};border:1px solid {G["line"]};'
            f'border-top:2px solid {G["info"]};border-radius:2px;padding:8px 10px;">'
            f'<div class="mono" style="font-size:12px;letter-spacing:.06em;text-transform:uppercase;'
            f'color:{G["info"]};font-weight:500;">{i + 1}. {html.escape(stage)}</div>'
            f'<ul style="margin:6px 0 0;padding-left:16px;font-size:13px;line-height:1.4;color:{G["text"]};">'
            f'{body}</ul></div>'
        )
        if i < len(STAGES) - 1:
            parts.append(f'<div aria-hidden="true" style="align-self:center;font-size:18px;'
                         f'color:{G["text_secondary"]};">&rarr;</div>')
    st.markdown(
        f'<div role="list" aria-label="Backtest flow" style="display:flex;flex-wrap:wrap;gap:6px;'
        f'align-items:stretch;margin:8px 0 4px;">{"".join(parts)}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------
st.markdown(
    f'<p style="margin:6px 0 0;font-size:13px;line-height:1.5;color:{G["text_secondary"]};max-width:820px;">'
    "This page lists every rule that shapes a backtest, in the order the data passes through them. "
    "Each number names its source: the course dataset (assignment, includes 2008) or the live dataset.</p>",
    unsafe_allow_html=True,
)

_eyebrow("The flow")
_flow()

for stage in STAGES:
    rules = [r for r in RULES if r["stage"] == stage]
    if not rules:
        continue
    _eyebrow(f"{STAGES.index(stage) + 1}. {stage}")
    for i, r in enumerate(rules):
        with st.container(key=f"gr-panel-{stage.lower().replace(' ', '-')}-{i}"):
            st.markdown(
                _card_title(r["title"], _t(r["rule"]))
                + _rows([
                    ("Default", f'{_t(r["default"])}<br><span style="color:{G["text_secondary"]};">'
                                f'{_t(r["control"])}</span>'),
                    ("Why", _t(r["why"])),
                    ("Effect", _t(r["effect"])),
                    ("Limits", _t(r["limits"])),
                    ("Code", f'<span class="mono" style="font-size:13px;">{_code_path(r["code"])}</span>'),
                ]),
                unsafe_allow_html=True,
            )

st.subheader("How we judge a backtest")
with st.container(key="gr-panel-checks"):
    st.markdown(
        _rows([
            (html.escape(c["title"]),
             f'{_t(c["what"])}<br><span class="mono" style="font-size:13px;color:{G["text_secondary"]};">'
             f'{_code_path(c["code"])}</span>')
            for c in CHECKS
        ], label_width="220px"),
        unsafe_allow_html=True,
    )

st.subheader("Tried and removed")
tiles = "".join(
    f'<div style="background:{G["panel"]};border:1px solid {G["line"]};border-radius:2px;padding:10px 12px;">'
    + _card_title(t["title"])
    + _rows([("What", _t(t["what"])), ("Result", _t(t["result"])), ("Why dropped", _t(t["why_dropped"]))])
    + "</div>"
    for t in TRIED_AND_REMOVED
)
st.markdown(
    f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:6px;">{tiles}</div>',
    unsafe_allow_html=True,
)
