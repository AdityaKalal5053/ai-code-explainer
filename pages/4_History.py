"""Page 4: Analysis History Explorer (Supabase PostgreSQL / SQLite Fallback)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import SUPPORTED_LANGUAGES
from src.report_generator import export_json, export_markdown, export_pdf
from src.schemas import AnalysisResult
from src.ui_helpers import get_repository, inject_css, render_sidebar_status

st.set_page_config(page_title="History | AI Code Explainer", page_icon="🗂️", layout="wide")
inject_css()
settings = render_sidebar_status()
repo = get_repository(settings)

st.title("Analysis History")
st.caption(f"Active storage backend: **{repo.backend_name}** — {repo.status_detail}")

f1, f2, f3 = st.columns([2, 1, 1])
with f1:
    search = st.text_input("Search title or source code", placeholder="e.g., binary_search, SQL, debounce")
with f2:
    lang_f = st.selectbox("Language", ["All"] + list(SUPPORTED_LANGUAGES))
with f3:
    risk_f = st.selectbox("Risk Level", ["All", "Low", "Moderate", "High"])

rows = repo.list_analyses(language=lang_f, risk_level=risk_f, search_query=search, limit=200)

if not rows:
    st.info("No saved analyses match your filters yet. Run an analysis on the **Analyze Code** page to populate history.")
else:
    summary_df = pd.DataFrame(
        [
            {
                "ID": r["id"][:8],
                "Title": r["title"],
                "Language": r["detected_language"],
                "Quality": r["quality_score"],
                "Risk": r["risk_level"],
                "Mode": r["learning_mode"],
                "Engines": ", ".join(r["engines_run"]),
                "Created": str(r["created_at"])[:19].replace("T", " "),
            }
            for r in rows
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.divider()
    label_map = {f"{r['title']} ({str(r['created_at'])[:10]} · {r['id'][:8]})": r for r in rows}
    chosen_label = st.selectbox("Inspect or export a saved analysis", list(label_map.keys()))
    selected = label_map[chosen_label]

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        st.markdown(f"#### {selected['title']}")
        st.write(
            f"**Language:** `{selected['detected_language']}` · "
            f"**Quality:** `{selected['quality_score']}` · "
            f"**Risk:** `{selected['risk_level']}` · "
            f"**Mode:** `{selected['learning_mode']}`"
        )
    with c2:
        if st.button("Open in Analyzer", use_container_width=True):
            st.session_state["analyzer_code"] = selected["source_code"]
            st.switch_page("pages/1_Analyze_Code.py")
    with c3:
        if st.button("Delete Entry", type="secondary", use_container_width=True):
            if repo.delete_analysis(selected["id"]):
                st.success("Deleted entry.")
                st.rerun()

    st.code(
        selected["source_code"],
        language=str(selected["detected_language"]).lower().replace("html/css", "html").replace("c++", "cpp"),
    )

    # Reconstruct AnalysisResult for real re-export
    try:
        ml_det = selected.get("ml_details") or {}
        lp_data = ml_det.get("language_prediction") or None
        engines = selected.get("engines_run") or []
        saved_conf = selected.get("language_confidence")
        saved_method = lp_data.get("resolution_method") if isinstance(lp_data, dict) else None
        saved_note = lp_data.get("resolution_note", "") if isinstance(lp_data, dict) else ""
        if saved_conf is None:
            if saved_method == "manual" or "ml_language" in engines:
                resolved_method = "manual"
            elif saved_method == "fallback" or "ml_language" not in engines:
                resolved_method = "fallback"
            else:
                resolved_method = "manual"
        elif saved_method in {"ml", "deterministic_refinement", "uncertain", "manual", "fallback"}:
            resolved_method = saved_method
        else:
            resolved_method = "ml"

        rebuilt = AnalysisResult(
            id=selected["id"],
            title=selected["title"],
            code_hash=selected["code_hash"],
            source_code=selected["source_code"],
            detected_language=selected["detected_language"],
            language_confidence=saved_conf,
            language_resolution_method=resolved_method,
            language_resolution_note=saved_note,
            quality_score=selected.get("quality_score"),
            risk_level=selected.get("risk_level"),
            learning_mode=selected.get("learning_mode", "beginner"),
            static_metrics=selected["static_metrics"],
            language_prediction=lp_data,
            quality_prediction=ml_det.get("quality_prediction"),
            dl_insights=selected["dl_insights"] if selected.get("dl_insights") else None,
            genai_output=selected.get("genai_output"),
            genai_model=selected.get("genai_model"),
            engines_run=engines,
            is_truncated_for_dl=bool(selected.get("is_truncated_for_dl", False)),
        )
        e1, e2, e3 = st.columns(3)
        slug = rebuilt.code_hash[:8]
        with e1:
            st.download_button(
                "Re-export PDF",
                data=export_pdf(rebuilt),
                file_name=f"code_report_{slug}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        with e2:
            st.download_button(
                "Re-export Markdown",
                data=export_markdown(rebuilt),
                file_name=f"code_report_{slug}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with e3:
            st.download_button(
                "Re-export JSON",
                data=export_json(rebuilt),
                file_name=f"code_report_{slug}.json",
                mime="application/json",
                use_container_width=True,
            )
    except Exception as exc:
        st.warning(f"Could not reconstruct report export for this record: {exc}")
