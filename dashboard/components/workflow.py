"""Workflow navigation components for the Alpha Strategy Dashboard."""

from __future__ import annotations
import streamlit as st
from typing import Optional
from components.theme import palette

STAGES = [
    {
        "key": "data",
        "label": "Data",
        "description": "Load market data",
        "page": "views/0_Data_Pipeline.py",
        "complete_check": lambda: st.session_state.get("df") is not None,
    },
    {
        "key": "explore",
        "label": "Explore",
        "description": "Explore data & factors",
        "page": "views/1_Data_Explorer.py",
        "complete_check": lambda: st.session_state.get("df") is not None,
    },
    {
        "key": "model",
        "label": "Build",
        "description": "Configure & run backtest",
        "page": "views/3_Alpha_Model_Lab.py",
        "complete_check": lambda: st.session_state.get("backtest_result") is not None,
    },
    {
        "key": "results",
        "label": "Results",
        "description": "Review backtest diagnostics",
        "page": "views/4_Backtest_Results.py",
        "complete_check": lambda: st.session_state.get("backtest_result") is not None,
    },
    {
        "key": "portfolio",
        "label": "Portfolio",
        "description": "Construction & risk analysis",
        "page": "views/5_Portfolio_Construction.py",
        "complete_check": lambda: (
            st.session_state.get("backtest_result") is not None
            and st.session_state.get("backtest_predictions") is not None
        ),
    },
    {
        "key": "monitor",
        "label": "Monitor",
        "description": "OOD detection & tail risk",
        "page": "views/6_Monitoring.py",
        "complete_check": lambda: st.session_state.get("backtest_result") is not None,
    },
]

_STAGE_INDEX = {s["key"]: i for i, s in enumerate(STAGES)}

_REQUIRED_KEYS: dict[str, list[str]] = {
    "data": [],
    "explore": ["df"],
    "model": ["df", "market_monthly"],
    "results": ["backtest_result"],
    "portfolio": ["backtest_result", "backtest_predictions"],
    "monitor": ["backtest_result"],
}


def render_next_steps(
    current_stage: str, custom_message: Optional[str] = None,
) -> None:
    """Render 'Next Steps' navigation at the bottom of a page."""
    idx = _STAGE_INDEX.get(current_stage)
    if idx is None or idx >= len(STAGES) - 1:
        return

    next_stage = STAGES[idx + 1]
    required = _REQUIRED_KEYS.get(next_stage["key"], [])
    is_ready = all(st.session_state.get(k) is not None for k in required)

    st.markdown("---")
    msg = custom_message or (
        f"Continue to **{next_stage['label']}**: {next_stage['description']}"
    )
    st.markdown(msg)

    if is_ready:
        if st.button(f"Go to {next_stage['label']}  →", type="primary"):
            st.switch_page(next_stage["page"])
    else:
        st.button(
            f"Go to {next_stage['label']}  →",
            disabled=True,
            help="Complete this step first",
        )


def _config_signature(params: dict) -> str:
    """Short hash of the full config, so runs differing only in model
    hyperparameters (or anything else) get a distinct label."""
    import hashlib
    import json
    payload = {k: v for k, v in params.items() if k != "features"}
    payload["features"] = sorted(params.get("features", []) or [])
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:4]


def config_label(params: dict) -> str:
    """Human-readable, unique-per-config label for a pinned run.

    The old label (model + method + K) collided whenever two runs differed only
    in retrain/window/tilts/model hyperparameters — and the label is used as a
    dict key for the config selector and the chart overlays, so collisions made
    all but one run disappear. This adds the result-affecting parameters plus a
    short signature of the full config so distinct runs get distinct labels.
    """
    window = params.get("window_type", "expanding")
    if window == "rolling":
        rw = params.get("rolling_window")
        win = f"roll{rw}" if rw else "roll"
    else:
        win = "exp"
    parts = [
        str(params.get("model_name", "?")),
        str(params.get("construction_method", "?")),
        f"K={params.get('K', '?')}",
        f"{win}/{params.get('retrain_freq', '?')}m",
    ]
    if params.get("strategy_type") == "long_short":
        parts.append("L/S")
    if params.get("vol_tilt"):
        parts.append(f"vt={params['vol_tilt']}")
    if params.get("regime_lookback") is not None:
        parts.append(f"rl={params['regime_lookback']}")
    if params.get("auto_tune"):
        parts.append("tuned")
    return " · ".join(parts) + f" · #{_config_signature(params)}"


def render_empty_state(current_stage: str) -> bool:
    """Render a rich empty state when required data is missing.

    Returns True if dependencies are missing (caller should ``st.stop()``).
    """
    C = palette()
    required = _REQUIRED_KEYS.get(current_stage, [])
    missing = [k for k in required if st.session_state.get(k) is None]
    if not missing:
        return False

    st.markdown(
        f'<div style="text-align:center;padding:60px 20px;">'
        f'<div style="font-size:48px;margin-bottom:16px;">&#128300;</div>'
        f'<h3 style="color:{C["text_secondary"]};">No Backtest Results Yet</h3>'
        f'<p style="color:{C["text_muted"]};max-width:500px;margin:0 auto 24px;'
        f"font-family:'IBM Plex Sans',sans-serif;\">"
        f"This page requires a completed backtest. Configure your model "
        f"and run a walk-forward backtest in the Alpha Model Lab.</p></div>",
        unsafe_allow_html=True,
    )

    st.markdown("**Required data:**")
    for key in required:
        present = st.session_state.get(key) is not None
        icon = ":white_check_mark:" if present else ":x:"
        status = "Available" if present else "Missing"
        st.markdown(f"- {icon} `{key}` — {status}")

    col1, col2, col3 = st.columns([2, 1, 2])
    with col2:
        if st.button("Go to Alpha Model Lab  →", type="primary"):
            st.switch_page("views/3_Alpha_Model_Lab.py")

    return True
