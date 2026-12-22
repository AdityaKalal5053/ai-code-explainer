"""AI Code Explainer — Main Streamlit Entry Point."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.schemas import LANGUAGE_SUPPORT_MATRIX
from src.ui_helpers import (
    get_dl_engine,
    get_ml_engine,
    get_repository,
    inject_css,
    load_json_artifact,
    render_kpi_card,
    render_sidebar_status,
)

st.set_page_config(
    page_title="AI Code Explainer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()
settings = render_sidebar_status()
ml_engine = get_ml_engine()
dl_engine = get_dl_engine(settings.unixcoder_model, settings.hf_home, settings.enable_runtime_dl)
repo = get_repository(settings)
ml_metrics = load_json_artifact("ml_metrics.json")

st.markdown(
    """
    <div class="hero-box">
      <h1>AI Code Explainer</h1>
      <p>
        Multi-paradigm platform combining <b>Static AST Analysis</b>, trained <b>Scikit-learn ML models</b>,
        pretrained <b>UniXcoder-base-nine Deep Learning</b> embeddings, and optional <b>Google Gemini GenAI</b>
        to explain, debug, evaluate, compare, and learn programming code.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Live KPI row
lang_cv = (
    f"F1 {ml_metrics['language_classifier']['cv_comparison'][ml_metrics['language_classifier']['selected_model']]['cv_macro_f1_mean']:.3f}"
    if ml_metrics and "language_classifier" in ml_metrics
    else "Not trained"
)
qual_r2 = (
    f"R² {ml_metrics['quality_estimator']['holdout_r2']:.2f}"
    if ml_metrics and "quality_estimator" in ml_metrics
    else "Not trained"
)
saved_count = len(repo.list_analyses(limit=500))

lang_cv_sub = (
    "3×5-fold Group CV macro-F1"
    if ml_metrics and ml_metrics.get("language_classifier", {}).get("stage2b3b_track_b_summary")
    else "5-fold Group CV macro-F1"
)
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(render_kpi_card("ML Engine (sklearn)", lang_cv, lang_cv_sub), unsafe_allow_html=True)
with c2:
    st.markdown(render_kpi_card("Quality Estimator", qual_r2, "Rubric-trained regressor"), unsafe_allow_html=True)
with c3:
    dl_label, _, _ = dl_engine.get_status()
    dl_sub = (
        "UniXcoder-base-nine (CPU)"
        if dl_engine.is_runtime_available()
        else "Disabled in Cloud-Lite mode"
    )
    st.markdown(render_kpi_card("DL Transformer", dl_label, dl_sub), unsafe_allow_html=True)
with c4:
    st.markdown(render_kpi_card("Saved Analyses", str(saved_count), repo.backend_name), unsafe_allow_html=True)

st.markdown("### Navigate the Platform")
n1, n2, n3 = st.columns(3)
with n1:
    with st.container(border=True):
        st.markdown("#### 1. Analyze & Explain")
        st.write(
            "Paste or upload code to run ML language detection, Static/AST metrics, ML quality scoring, "
            "UniXcoder pattern matching, and optional Gemini explanations, bug audits, optimizations & PDF export."
        )
        st.page_link("pages/1_Analyze_Code.py", label="Open Analyzer →", use_container_width=True)

    with st.container(border=True):
        st.markdown("#### 4. Analysis History")
        st.write(
            "Search, filter by language or risk level, inspect saved reports, re-export PDFs/Markdown/JSON, "
            "or delete entries stored in Supabase PostgreSQL or the local SQLite fallback."
        )
        st.page_link("pages/4_History.py", label="Open History →", use_container_width=True)

with n2:
    with st.container(border=True):
        st.markdown("#### 2. Semantic Compare (DL)")
        st.write(
            "Compare two snippets side-by-side with `microsoft/unixcoder-base-nine` cosine similarity, "
            "shared zero-shot concepts, and unified diff—plus browse the curated reference pattern corpus."
        )
        st.page_link("pages/2_Semantic_Compare.py", label="Open Semantic Compare →", use_container_width=True)

    with st.container(border=True):
        st.markdown("#### 5. Analytics Dashboard")
        st.write(
            "Explore interactive Plotly visualizations of analyzed languages, quality distributions, "
            "complexity-vs-quality correlations, risk bands, and quiz score history."
        )
        st.page_link("pages/5_Analytics_Dashboard.py", label="Open Dashboard →", use_container_width=True)

with n3:
    with st.container(border=True):
        st.markdown("#### 3. AI Tools (Stretch)")
        st.write(
            "Convert code across languages, chat with a context-aware coding tutor, generate code from "
            "plain English, and take deterministically graded programming quizzes *(Gemini API required)*."
        )
        st.page_link("pages/3_AI_Tools.py", label="Open AI Tools →", use_container_width=True)

    with st.container(border=True):
        st.markdown("#### 6. Model Insights & Setup")
        st.write(
            "Inspect real cross-validation metrics, confusion matrix, feature importances, DL CPU benchmarks, "
            "the Language Support Matrix, and setup guides for Gemini & Supabase."
        )
        st.page_link("pages/6_Model_Insights.py", label="Open Model Insights →", use_container_width=True)

st.markdown("### Honest Multi-Paradigm Architecture")
a1, a2, a3, a4 = st.columns(4)
with a1:
    st.info("**Static / AST**\n\nPython `ast` + `radon` metrics, syntax & smell checks. Zero code execution.")
with a2:
    st.info("**Machine Learning**\n\nTrained `scikit-learn` TF-IDF language classifier & quality regressor.")
with a3:
    if dl_engine.is_runtime_available():
        st.info("**Deep Learning**\n\nPretrained `unixcoder-base-nine` 768-d embeddings running locally on CPU.")
    else:
        st.info(
            "**Deep Learning (Cloud-Lite)**\n\n"
            "Runtime `unixcoder-base-nine` is disabled here to stay within free-tier cloud limits. "
            "Pattern corpus browsing remains available; full CPU inference runs locally."
        )
with a4:
    status_note = "Active" if settings.gemini_configured else "Offline (key optional)"
    st.info(f"**Generative AI ({status_note})**\n\nGoogle `google-genai` structured JSON outputs with AST/DL cross-checks.")

with st.expander("View Language Support Matrix (10 Languages)", expanded=False):
    st.dataframe(pd.DataFrame(LANGUAGE_SUPPORT_MATRIX), use_container_width=True, hide_index=True)
    st.caption(
        "Local AST syntax checking and full Maintainability Index are strictly Python-only. "
        "Non-Python structural metrics use documented regex/brace heuristics."
    )
