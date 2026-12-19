# dashboard/views/8_Theory_Methods.py
"""Page 8: Theory & Methods — standalone educational overview."""

import streamlit as st
from components.theory_content import THEORY_CONTENT
from components.theme import inject_graphite_theme, GRAPHITE

st.set_page_config(page_title="Theory & Methods", layout="wide")
inject_graphite_theme()

G = GRAPHITE
st.markdown(
    f'<div style="display:flex;align-items:baseline;gap:10px;margin:0 0 4px 0;">'
    f'<span class="mono" style="font-size:13px;font-weight:600;color:{G["accent"]};">THRY</span>'
    f'<span style="font-size:18px;font-weight:600;color:{G["text"]};">Theory & Methods</span></div>',
    unsafe_allow_html=True,
)

st.caption(
    "This page provides a comprehensive overview of the quantitative alpha pipeline, "
    "covering the theories, methodologies, and monitoring approaches used in this dashboard. "
    "Each section corresponds to concepts from the RMBI3110 course at HKUST."
)

sections = [
    ("The Alpha Pipeline", "alpha_pipeline"),
    ("Factor Investing Foundations", "factor_investing_foundations"),
    ("CAPM and Factor Models", "capm_and_factors"),
    ("VIF and Wald Tests", "vif_and_wald"),
    ("Walk-Forward Validation", "walk_forward"),
    ("Regularization: L1, L2, and Trees", "regularization"),
    ("Information Coefficient & Fundamental Law", "ic_and_fundamental_law"),
    ("Jensen's Alpha — Do You Have Skill?", "jensens_alpha"),
    ("Is It Really Alpha? Statistical Confidence", "alpha_significance"),
    ("Feature Importance", "feature_importance"),
    ("Portfolio Construction Methods", "portfolio_construction"),
    ("Turnover and Transaction Costs", "turnover_and_costs"),
    ("VaR, CVaR & Tail Risk", "var_and_tail_risk"),
    ("Distribution Shift & OOD Detection", "distribution_shift"),
    ("Alpha Decay and Retraining", "alpha_decay"),
    ("Glossary", "glossary"),
]

# --- Table of Contents: a row of anchor links at the top of the page ---
with st.container(key="gr-panel-contents"):
    links = " ".join(
        f'<a href="#{key}" style="color:{G["accent"]};text-decoration:none;margin-right:14px;'
        f'white-space:nowrap;">{title}</a>'
        for title, key in sections
    )
    st.markdown(
        f'<div style="font-size:12px;line-height:1.9;padding-bottom:6px;">'
        f'<span class="mono" style="color:{G["text_secondary"]};margin-right:14px;">CONTENTS</span>'
        f"{links}</div>",
        unsafe_allow_html=True,
    )

# --- Render all sections ---
for title, key in sections:
    st.subheader(title, anchor=key)
    content = THEORY_CONTENT.get(key)
    if content:
        st.markdown(content, unsafe_allow_html=False)
    st.markdown("---")
