"""Behaviour tests for the password-locked Strategy Rules page."""

import importlib
from pathlib import Path

from streamlit.testing.v1 import AppTest

from components.strategy_rules_content import CHECKS, RULES, TRIED_AND_REMOVED

PAGE = str(Path(__file__).parent.parent / "dashboard" / "views" / "9_Strategy_Rules.py")
SECRET_KEY = "strategy_rules_password"
FIRST_RULE = RULES[0]["title"]


def _page_text(at):
    return " ".join(m.value for m in at.markdown)


def _page(secret=None):
    at = AppTest.from_file(PAGE, default_timeout=60)
    if secret is not None:
        at.secrets[SECRET_KEY] = secret
    return at.run()


def test_page_stays_locked_when_no_password_is_configured():
    """With no secret set, nobody can unlock the page, and it says how to set one."""
    at = _page()

    assert not at.exception, at.exception
    assert FIRST_RULE not in _page_text(at)
    assert any("secrets.toml" in m.value for m in [*at.markdown, *at.error, *at.warning, *at.info])


def test_wrong_password_keeps_the_page_locked():
    at = _page(secret="correct horse")
    at.text_input[0].set_value("wrong").run()
    at.button[0].click().run()

    assert not at.exception, at.exception
    assert FIRST_RULE not in _page_text(at)
    assert at.error


def test_correct_password_unlocks_the_page():
    at = _page(secret="correct horse")
    at.text_input[0].set_value("correct horse").run()
    at.button[0].click().run()

    assert not at.exception, at.exception
    assert FIRST_RULE in _page_text(at)


def test_every_code_reference_points_at_a_real_function():
    """Each card names the function that implements it. If a function is renamed
    or deleted, the card goes stale silently, so this test catches it."""
    for rule in [*RULES, *CHECKS]:
        module_name, _, attr = rule["code"].rpartition(".")
        module = importlib.import_module(module_name)
        assert hasattr(module, attr), f"{rule['title']}: {rule['code']} not found"


def test_every_rule_card_has_all_fields_filled():
    fields = ("title", "stage", "rule", "default", "why", "effect", "limits", "code")
    for rule in RULES:
        missing = [f for f in fields if not str(rule.get(f, "")).strip()]
        assert not missing, f"{rule.get('title')}: missing {missing}"
    assert TRIED_AND_REMOVED, "the Tried and removed section is empty"
