"""The page files are in dashboard/views/, not dashboard/pages/.

A folder named pages/ next to app.py starts Streamlit in its old pages-folder
mode (docs/specs/graphite-ui.md, section 3, fact 3). The URL paths must not
change with the rename.
"""

import importlib
from pathlib import Path
from types import SimpleNamespace

import streamlit as st

# importlib: the name streamlit.navigation is the st.navigation function.
st_page = importlib.import_module("streamlit.navigation.page")

from components.shell import PAGES

DASH = Path(__file__).parent.parent / "dashboard"

OLD_URL_PATHS = {
    "HOME": "",
    "PIPE": "Data_Pipeline",
    "DATA": "Data_Explorer",
    "FACT": "Factor_Analysis",
    "LAB": "Alpha_Model_Lab",
    "BT": "Backtest_Results",
    "PORT": "Portfolio_Construction",
    "MON": "Monitoring",
    "VAR": "VaR_Tail_Risk",
    "THRY": "Theory_Methods",
    "RULE": "Strategy_Rules",
}


def test_no_pages_folder_and_every_page_file_exists():
    assert not (DASH / "pages").exists()
    for p in PAGES:
        assert (DASH / p["path"]).is_file(), p["path"]


def test_url_paths_did_not_change(monkeypatch):
    # st.Page resolves the file against the main script folder of the run.
    ctx = SimpleNamespace(pages_manager=SimpleNamespace(main_script_parent=DASH))
    monkeypatch.setattr(st_page, "get_script_run_ctx", lambda: ctx)
    # The same call as in app.py.
    got = {
        p["code"]: st.Page(p["path"], title=p["title"], default=(p["code"] == "HOME")).url_path
        for p in PAGES
    }
    assert got == OLD_URL_PATHS
