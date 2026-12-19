"""T13 cleanup: the old themes are gone and config.toml uses Graphite."""

import re
import tomllib
from pathlib import Path

import pytest

from components.theme import GRAPHITE

ROOT = Path(__file__).parent.parent
CONFIG = ROOT / ".streamlit" / "config.toml"

# Names of the removed navy, Ledger and alpha themes (spec section 8, item 6).
# "alpha" and "ledger" match only as quoted literals, so prose such as
# "Alpha Model Lab" is not a hit. \bSTYLE\b does not match _DELTA_STYLE.
OLD_NAMES = [
    r"\bCOLORS\b",
    r"\bLEDGER",
    r"\binject_theme\b",
    r"\binject_ledger_theme\b",
    r"""["']alpha["']""",
    r"""["']ledger["']""",
    r"\bSTYLE\b",
    r"_page_theme",
    r"\brender_workflow_status\b",
    r"Instrument[ +]Sans",
    r"DM Mono",
    r"DM\+Mono",
]


def test_config_theme_uses_graphite_tokens():
    theme = tomllib.loads(CONFIG.read_text())["theme"]
    assert theme["backgroundColor"] == GRAPHITE["canvas"]
    assert theme["secondaryBackgroundColor"] == GRAPHITE["panel"]
    assert theme["textColor"] == GRAPHITE["text"]
    assert theme["primaryColor"] == GRAPHITE["accent"]
    assert theme["base"] == "dark"


@pytest.mark.parametrize("pattern", OLD_NAMES)
def test_no_reference_to_old_themes(pattern):
    files = sorted((ROOT / "dashboard").rglob("*.py")) + [CONFIG]
    hits = [
        f"{path.relative_to(ROOT)}:{n}: {line.strip()}"
        for path in files
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if re.search(pattern, line)
    ]
    assert not hits, "\n".join(hits)
