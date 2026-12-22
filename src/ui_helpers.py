"""Shared Streamlit helpers: caching, sidebar configuration, status badges, and theme CSS."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from src.config import DATA_DIR, GEMINI_MODEL_OPTIONS, MODELS_DIR, AppSettings, get_settings
from src.dl_engine import DLEngine
from src.genai_engine import GenAIEngine
from src.ml_engine import MLEngine, MLEngineError
from src.repository import HistoryRepository, build_repository

CUSTOM_CSS = """
<style>
.block-container { padding-top: 1.4rem; padding-bottom: 2.2rem; max-width: 1280px; }
.hero-box {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 62%, #2563EB 100%);
    color: #FFFFFF;
    padding: 1.65rem 2rem;
    border-radius: 14px;
    margin-bottom: 1.25rem;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
}
.hero-box h1 { color: #FFFFFF !important; margin: 0 0 0.35rem 0; font-size: 2rem; font-weight: 700; }
.hero-box p { color: #E2E8F0; margin: 0; font-size: 1rem; line-height: 1.45; }
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    height: 100%;
}
.kpi-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: #64748B; font-weight: 600; }
.kpi-value { font-size: 1.32rem; font-weight: 700; color: #0F172A; margin-top: 0.15rem; white-space: nowrap; }
.kpi-sub { font-size: 0.8rem; color: #475569; margin-top: 0.15rem; }
.status-pill {
    display: inline-block;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-right: 0.35rem;
    margin-bottom: 0.3rem;
}
.pill-green { background: #DCFCE7; color: #166534; }
.pill-blue  { background: #DBEAFE; color: #1E40AF; }
.pill-amber { background: #FEF3C7; color: #92400E; }
.pill-gray  { background: #F1F5F9; color: #334155; }
.pill-red   { background: #FEE2E2; color: #991B1B; }
</style>
"""


def inject_css() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, subtitle: str = "") -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{subtitle}</div>'
        f"</div>"
    )


def get_active_settings() -> AppSettings:
    override_key = st.session_state.get("session_gemini_key", "")
    override_model = st.session_state.get("session_gemini_model", "")
    return get_settings(
        override_gemini_key=override_key or None,
        override_gemini_model=override_model or None,
    )


@st.cache_resource(show_spinner=False)
def get_ml_engine() -> MLEngine:
    engine = MLEngine(models_dir=MODELS_DIR)
    if engine.is_ready():
        try:
            engine.load()
        except MLEngineError as exc:
            engine.load_error = str(exc)  # type: ignore[attr-defined]
    return engine


@st.cache_resource(show_spinner=False)
def get_dl_engine(model_name: str, hf_home: str, enable_runtime_dl: bool = False) -> DLEngine:
    return DLEngine(
        model_name=model_name,
        models_dir=MODELS_DIR,
        data_dir=DATA_DIR,
        hf_home=hf_home,
        runtime_enabled=enable_runtime_dl,
    )


@st.cache_resource(show_spinner=False)
def _cached_repository(supabase_url: str, supabase_key: str, db_path_str: str, fallback: bool) -> HistoryRepository:
    settings = AppSettings(
        gemini_api_key="",
        gemini_model="",
        supabase_url=supabase_url,
        supabase_key=supabase_key,
        hf_home="",
        unixcoder_model="",
        enable_local_fallback=fallback,
        max_code_chars=20000,
        max_code_lines=600,
        local_db_path=Path(db_path_str),
        enable_runtime_dl=False,
    )
    return build_repository(settings)


def get_repository(settings: AppSettings) -> HistoryRepository:
    return _cached_repository(
        settings.supabase_url,
        settings.supabase_key,
        str(settings.local_db_path),
        settings.enable_local_fallback,
    )


def get_genai_engine(settings: AppSettings) -> GenAIEngine:
    return GenAIEngine(api_key=settings.gemini_api_key, model_name=settings.gemini_model)


@st.cache_data(show_spinner=False)
def load_sample_snippets() -> list[dict[str, Any]]:
    path = DATA_DIR / "sample_snippets.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_json_artifact(filename: str) -> dict[str, Any]:
    path = MODELS_DIR / filename
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def render_sidebar_status() -> AppSettings:
    """Render shared sidebar with real-time system status & optional session API key input."""
    with st.sidebar:
        st.markdown("### System Status")
        settings = get_active_settings()
        ml = get_ml_engine()
        repo = get_repository(settings)
        dl = get_dl_engine(settings.unixcoder_model, settings.hf_home, settings.enable_runtime_dl)

        ml_load_error = getattr(ml, "load_error", None)
        if ml_load_error:
            ml_pill = '<span class="status-pill pill-red">ML Load Error</span>'
        elif ml.is_ready():
            ml_pill = '<span class="status-pill pill-green">ML Ready</span>'
        else:
            ml_pill = '<span class="status-pill pill-red">ML Missing</span>'

        dl_label, dl_color, dl_detail = dl.get_status()
        dl_pill = f'<span class="status-pill pill-{dl_color}">{dl_label}</span>'
        gen_pill = '<span class="status-pill pill-green">Gemini Active</span>' if settings.gemini_configured else '<span class="status-pill pill-amber">Gemini Offline</span>'
        db_pill = f'<span class="status-pill pill-blue">{repo.backend_name}</span>' if repo.is_cloud else f'<span class="status-pill pill-gray">{repo.backend_name}</span>'

        st.markdown(f"{ml_pill}{dl_pill}{gen_pill}<br>{db_pill}", unsafe_allow_html=True)
        if ml_load_error:
            st.caption(ml_load_error)
        if not dl.is_runtime_available():
            st.caption(dl_detail)
        if not repo.is_cloud:
            st.caption(repo.status_detail)

        st.divider()
        with st.expander("Gemini API Key (Optional Session Override)", expanded=False):
            st.caption(
                "Enter a Google AI Studio key for this session only (never saved to disk or DB). "
                "Leave blank to stay in Offline Mode."
            )
            key_val = st.text_input(
                "GEMINI_API_KEY",
                type="password",
                value=st.session_state.get("session_gemini_key", ""),
                placeholder="AIza...",
                key="sidebar_gemini_input",
            )
            st.session_state["session_gemini_key"] = key_val.strip()

            current_model = st.session_state.get("session_gemini_model") or settings.gemini_model
            options = list(GEMINI_MODEL_OPTIONS)
            if current_model not in options:
                options.insert(0, current_model)
            model_choice = st.selectbox(
                "Gemini Model",
                options=options,
                index=options.index(current_model),
                key="sidebar_gemini_model",
            )
            st.session_state["session_gemini_model"] = model_choice

        settings = get_active_settings()
        return settings


def render_gemini_missing_banner(feature_name: str = "Generative AI features") -> None:
    """Honest, actionable banner shown whenever Gemini API key is not configured."""
    st.info(
        f"**{feature_name} require a Gemini API key (currently in Offline Mode).**\n\n"
        "No placeholder or fake AI output is generated. Static AST, ML Language Detection, "
        "ML Quality Scoring, SQLite History, Dashboard, and PDF Export work right now "
        "(optional UniXcoder Deep Learning runs locally via `requirements-dl.txt` and is disabled "
        "in Cloud-Lite mode).\n\n"
        "**To enable Gemini later:**\n"
        "1. Create a free-tier key at Google AI Studio (`aistudio.google.com`).\n"
        "2. Add `GEMINI_API_KEY=your_key` to `.env` (or paste it in the sidebar *Session Override* box).\n"
        "3. Full instructions: see `docs/SETUP_GEMINI_SUPABASE.md` or the **Model Insights & Setup** page."
    )
