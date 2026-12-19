"""Graphite checks for the Strategy Rules page (Q8): it runs with no exception,
shows no navy or Ledger colour and draws no sidebar widget, locked and unlocked."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PAGE = str(Path(__file__).parent.parent / "dashboard" / "pages" / "9_Strategy_Rules.py")
SECRET_KEY = "strategy_rules_password"
OLD_HEX = ("#0B375D", "#4FC3E8", "#AFC6DD", "#7C97B4", "#1C6299", "#195379",  # navy
           "#F4F4F1", "#DEDFDB", "#5A606B", "#1F3FBF")                          # Ledger


def _locked():
    at = AppTest.from_file(PAGE, default_timeout=60)
    at.secrets[SECRET_KEY] = "test-only"
    return at.run()


def _unlocked():
    at = _locked()
    at.text_input[0].set_value("test-only").run()
    at.button[0].click().run()
    return at


@pytest.mark.parametrize("make", [_locked, _unlocked], ids=["locked", "unlocked"])
def test_page_is_graphite(make):
    at = make()

    assert not at.exception, at.exception
    assert any("background-color: #121417" in m.value for m in at.markdown)  # Graphite CSS is injected
    html = " ".join(m.value for m in at.markdown).upper()
    assert not [h for h in OLD_HEX if h in html]
    assert len(at.sidebar.children) == 0
