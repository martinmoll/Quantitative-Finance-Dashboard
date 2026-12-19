"""AppTest for the Theory & Methods page in the Graphite theme (ticket T12)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

PAGE = str(Path(__file__).parent.parent / "dashboard" / "pages" / "8_Theory_Methods.py")
NAVY = ("#0B375D", "#4FC3E8", "#AFC6DD", "#7C97B4", "#1C6299", "#195379")


def _page():
    return AppTest.from_file(PAGE, default_timeout=60).run()


def test_page_runs_in_graphite_with_no_sidebar():
    at = _page()

    assert not at.exception, at.exception
    assert any("background-color: #121417" in m.value for m in at.markdown)  # Graphite CSS is injected
    assert len(at.sidebar) == 0
    html = " ".join(m.value for m in at.markdown).upper()
    for hex_ in NAVY:
        assert hex_ not in html, hex_


def test_contents_row_links_to_every_section():
    at = _page()

    anchors = [h.anchor for h in at.main.subheader]
    assert len(anchors) == 16
    html = " ".join(m.value for m in at.markdown)
    for key in anchors:
        assert f'href="#{key}"' in html, key
