"""Page 1: Core Code Analyzer — Static AST + ML + DL + Optional Gemini + Export."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import SUPPORTED_LANGUAGES
from src.orchestrator import AnalysisOrchestrator
from src.report_generator import export_json, export_markdown, export_pdf
from src.schemas import AnalysisResult, LearningMode
from src.ui_helpers import (
    get_dl_engine,
    get_genai_engine,
    get_ml_engine,
    get_repository,
    inject_css,
    load_sample_snippets,
    render_gemini_missing_banner,
    render_kpi_card,
    render_sidebar_status,
)
from src.validators import decode_uploaded_file, validate_code_input

st.set_page_config(page_title="Analyze Code | AI Code Explainer", page_icon="🔍", layout="wide")
inject_css()
settings = render_sidebar_status()

st.title("Analyze & Explain Code")
st.caption(
    "Runs genuine **ML** language detection, **Static/AST** metrics, **ML** quality estimation, "
    "**DL** UniXcoder semantic matching, and optional **Gemini GenAI** analysis."
)

# Pre-load code from History / AI Tools handoff or sample dropdown
samples = load_sample_snippets()
sample_map = {s["title"]: s["code"] for s in samples}

if "analyzer_code" not in st.session_state:
    st.session_state["analyzer_code"] = samples[0]["code"] if samples else ""

col_left, col_right = st.columns([2, 1])
with col_left:
    selected_sample = st.selectbox(
        "Load built-in demo snippet (optional)",
        options=["-- Keep current code --"] + list(sample_map.keys()),
        index=0,
    )
    if selected_sample != "-- Keep current code --":
        if st.session_state.get("last_loaded_sample") != selected_sample:
            st.session_state["analyzer_code"] = sample_map[selected_sample]
            st.session_state["last_loaded_sample"] = selected_sample
with col_right:
    uploaded = st.file_uploader(
        "Or upload a source file",
        type=["py", "js", "ts", "java", "cpp", "cc", "h", "c", "go", "rs", "sql", "html", "css", "txt"],
    )
    if uploaded is not None:
        raw_text, decode_err = decode_uploaded_file(uploaded.getvalue(), uploaded.name)
        if decode_err:
            st.error(decode_err)
        elif st.session_state.get("last_uploaded_name") != uploaded.name:
            st.session_state["analyzer_code"] = raw_text
            st.session_state["last_uploaded_name"] = uploaded.name
            st.success(f"Loaded `{uploaded.name}`")

code_input = st.text_area(
    "Source Code",
    key="analyzer_code",
    height=260,
    placeholder="Paste your Python, JavaScript, Java, C++, Go, Rust, SQL, or HTML/CSS code here...",
)

c_opt1, c_opt2, c_opt3, c_opt4 = st.columns([1.4, 1.2, 1, 1])
with c_opt1:
    title_input = st.text_input("Title (optional)", placeholder="Auto-generated from first line")
with c_opt2:
    lang_override = st.selectbox(
        "Language",
        options=["Auto-detect (ML)"] + list(SUPPORTED_LANGUAGES),
        index=0,
    )
with c_opt3:
    learning_mode: LearningMode = st.selectbox(
        "Learning Mode",
        options=["beginner", "developer"],
        format_func=lambda m: "Beginner-Friendly" if m == "beginner" else "Developer",
    )
dl_status_engine = get_dl_engine(
    settings.unixcoder_model, settings.hf_home, settings.enable_runtime_dl
)
dl_runtime_ok = dl_status_engine.is_runtime_available()
dl_ready = dl_runtime_ok and dl_status_engine.is_index_ready()

with c_opt4:
    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
    run_dl = st.checkbox(
        "Run DL (UniXcoder)",
        value=dl_ready,
        disabled=not dl_ready,
        help=(
            "Pretrained CPU embeddings (~0.5–1.5s warm)."
            if dl_ready
            else dl_status_engine.get_status()[2]
        ),
    )
    run_genai = st.checkbox(
        "Run GenAI (Gemini)",
        value=settings.gemini_configured,
        disabled=not settings.gemini_configured,
        help="Requires GEMINI_API_KEY in .env or sidebar.",
    )

if not dl_runtime_ok:
    st.caption(
        "Cloud-Lite mode: **UniXcoder runtime DL** is disabled in this environment "
        "(Static AST, ML Language Detection, ML Quality Scoring, History, Dashboard & PDF Export "
        "remain active). Install `requirements-dl.txt` locally for full DL embeddings."
    )
if not settings.gemini_configured:
    dl_offline_note = (
        ", along with local **UniXcoder DL**."
        if dl_runtime_ok
        else " (optional **UniXcoder DL** is local-only and disabled in Cloud-Lite mode)."
    )
    st.caption(
        "Gemini API key not configured — **Offline Mode** is active. Static AST, ML, History, "
        f"Dashboard & PDF Export run completely offline{dl_offline_note}"
    )

analyze_clicked = st.button("Run Analysis", type="primary", use_container_width=True)

if analyze_clicked:
    validation = validate_code_input(
        code_input, max_chars=settings.max_code_chars, max_lines=settings.max_code_lines
    )
    if not validation.valid:
        for err in validation.errors:
            st.error(err)
    else:
        for warn in validation.warnings:
            st.warning(warn)

        ml_engine = get_ml_engine()
        effective_run_dl = bool(run_dl and dl_ready)
        dl_engine = dl_status_engine if effective_run_dl else None
        genai_engine = get_genai_engine(settings) if run_genai else None
        orchestrator = AnalysisOrchestrator(
            ml_engine=ml_engine,
            dl_engine=dl_engine,
            genai_engine=genai_engine,
        )

        with st.spinner("Running selected analysis engines (first DL run may download/load UniXcoder)..."):
            result = orchestrator.run(
                code=validation.cleaned_code,
                language_override=lang_override,
                learning_mode=learning_mode,
                title=title_input or None,
                run_dl=effective_run_dl,
                run_genai=run_genai,
            )

        repo = get_repository(settings)
        try:
            saved_id = repo.save_analysis(result)
            result.id = saved_id
            st.session_state["last_analysis_result"] = result
            st.session_state["active_code_for_tools"] = result.source_code
            st.session_state["active_lang_for_tools"] = result.detected_language
            st.success(f"Analysis complete & saved to **{repo.backend_name}** (`{saved_id[:8]}`).")
        except Exception as exc:
            st.session_state["last_analysis_result"] = result
            st.warning(f"Analysis complete, but failed to save to history: {exc}")

result: AnalysisResult | None = st.session_state.get("last_analysis_result")

if result is not None:
    st.divider()
    st.subheader(f"Results — {result.title}")

    for w in result.warnings:
        st.warning(w)

    # Top KPI row
    res_method = getattr(result, "language_resolution_method", "ml")
    if result.language_confidence is None:
        lang_sub = "Manual" if res_method == "manual" else "Fallback"
    elif res_method == "deterministic_refinement":
        lang_sub = f"AST refined · ML: {result.language_confidence:.1%}"
    elif res_method == "uncertain":
        lang_sub = f"Uncertain · ML: {result.language_confidence:.1%}"
    else:
        lang_sub = f"ML: {result.language_confidence:.1%}"
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(render_kpi_card("Language", result.detected_language, lang_sub), unsafe_allow_html=True)
    with k2:
        st.markdown(render_kpi_card("Quality Score", f"{result.quality_score:.1f} / 100", f"{result.risk_level} Risk"), unsafe_allow_html=True)
    with k3:
        st.markdown(render_kpi_card("Cyclomatic CC", str(result.static_metrics.cyclomatic_complexity), f"Nesting: {result.static_metrics.max_nesting_depth}"), unsafe_allow_html=True)
    with k4:
        st.markdown(render_kpi_card("SLOC / Comments", str(result.static_metrics.sloc), f"{result.static_metrics.comment_ratio:.0%} comments"), unsafe_allow_html=True)
    with k5:
        syn_label = (
            "Valid"
            if result.static_metrics.syntax_valid is True
            else "Invalid"
            if result.static_metrics.syntax_valid is False
            else "N/A"
        )
        st.markdown(render_kpi_card("Local Syntax", syn_label, result.static_metrics.analysis_depth), unsafe_allow_html=True)

    # Export row
    st.markdown("#### Export Report")
    e1, e2, e3 = st.columns(3)
    safe_slug = result.code_hash[:8]
    with e1:
        st.download_button(
            "Download PDF Report",
            data=export_pdf(result),
            file_name=f"code_report_{safe_slug}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with e2:
        st.download_button(
            "Download Markdown (.md)",
            data=export_markdown(result),
            file_name=f"code_report_{safe_slug}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with e3:
        st.download_button(
            "Download JSON (.json)",
            data=export_json(result),
            file_name=f"code_report_{safe_slug}.json",
            mime="application/json",
            use_container_width=True,
        )

    tabs = st.tabs([
        "Static & ML",
        "DL Semantic (UniXcoder)",
        "Explain (GenAI)",
        "Bugs (GenAI)",
        "Optimize (GenAI)",
        "Complexity (GenAI)",
        "Docs (GenAI)",
    ])

    # Tab 0: Static & ML
    with tabs[0]:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("##### Language Detection Probabilities (ML)")
            if result.language_prediction:
                lp = result.language_prediction
                prob_df = pd.DataFrame(lp.top_predictions, columns=["Language", "Probability"])
                fig = px.bar(
                    prob_df,
                    x="Probability",
                    y="Language",
                    orientation="h",
                    range_x=[0, 1],
                    color="Probability",
                    color_continuous_scale="Blues",
                    text_auto=".1%",
                )
                fig.update_layout(height=240, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
                st.plotly_chart(fig, use_container_width=True)
                margin_text = f" · Margin: `{lp.confidence_margin:.1%}`" if lp.confidence_margin is not None else ""
                st.caption(
                    f"Model: `{lp.model_name}` · ML top-1: `{lp.predicted_language}` "
                    f"(`{lp.confidence:.1%}`){margin_text} · Resolved: `{result.detected_language}` "
                    f"(`{res_method}`) · Inference: `{lp.latency_ms} ms`"
                )
                if res_method == "deterministic_refinement" and result.language_resolution_note:
                    st.info(result.language_resolution_note)
                elif res_method == "uncertain" and result.language_resolution_note:
                    st.warning(result.language_resolution_note)
                elif res_method == "manual" and result.language_resolution_note:
                    st.caption(result.language_resolution_note)
            else:
                st.info("ML language classifier was not run.")

            st.markdown("##### Quality Score Methodology & Top Factors")
            if result.quality_prediction:
                qp = result.quality_prediction
                st.write(
                    f"**ML Predicted:** `{qp.score:.1f}` &nbsp;|&nbsp; "
                    f"**Rubric Baseline:** `{qp.rubric_baseline_score:.1f}` &nbsp;|&nbsp; "
                    f"**Model:** `{qp.model_name}` ({qp.latency_ms} ms)"
                )
                st.dataframe(pd.DataFrame(qp.top_factors), use_container_width=True, hide_index=True)
                st.caption(qp.methodology_note)

        with col_b:
            sm = result.static_metrics
            st.markdown("##### Objective Structural Metrics")
            metrics_df = pd.DataFrame(
                [
                    ("Lines of Code (LOC)", sm.loc),
                    ("Source Lines (SLOC)", sm.sloc),
                    ("Blank / Comment Lines", f"{sm.blank_lines} / {sm.comment_lines}"),
                    ("Comment Ratio", f"{sm.comment_ratio:.1%}"),
                    ("Functions / Classes / Imports", f"{sm.function_count} / {sm.class_count} / {sm.import_count}"),
                    ("Loops / Recursion Hint", f"{sm.loop_count} / {sm.has_recursion_hint}"),
                    ("Max Nesting Depth", sm.max_nesting_depth),
                    ("Cyclomatic Complexity", sm.cyclomatic_complexity),
                    ("Maintainability Index (radon)", sm.maintainability_index if sm.maintainability_index is not None else "N/A (Python only)"),
                    ("Halstead Volume (radon)", sm.halstead_volume if sm.halstead_volume is not None else "N/A (Python only)"),
                    ("Avg / Max Line Length", f"{sm.avg_line_length} / {sm.max_line_length}"),
                    ("Duplicate Line Ratio", f"{sm.duplicate_line_ratio:.1%}"),
                    ("Unique Token Ratio", f"{sm.unique_token_ratio:.1%}"),
                ],
                columns=["Metric", "Value"],
            )
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
            for note in sm.notes:
                st.caption(note)

        st.markdown("##### Deterministic Static Issues")
        if result.static_metrics.issues:
            for issue in result.static_metrics.issues:
                ln = f"Line {issue.line_number}" if issue.line_number else "General"
                st.warning(f"**[{issue.severity}] `{issue.rule_id}` ({ln}):** {issue.message}\n\n*Suggestion:* {issue.suggestion}")
        else:
            st.success("No deterministic static issues flagged by local checks.")

    # Tab 1: DL Insights
    with tabs[1]:
        if result.dl_insights is None:
            if not dl_runtime_ok:
                st.info(
                    "**UniXcoder semantic analysis is unavailable in Cloud-Lite mode.**\n\n"
                    f"{dl_status_engine.runtime_unavailable_reason()}\n\n"
                    "You can still browse the curated reference pattern corpus on the "
                    "**Semantic Compare** page without PyTorch or transformers."
                )
            elif not dl_status_engine.is_index_ready():
                st.info(
                    "Deep Learning pattern index is not built yet. "
                    "Run `python scripts/build_pattern_index.py` locally to enable UniXcoder matching."
                )
            else:
                st.info("Deep Learning analysis was skipped for this run. Enable **Run DL (UniXcoder)** above and re-run.")
        else:
            dl = result.dl_insights
            if not dl.is_native_language:
                st.warning(dl.language_coverage_note)
            else:
                st.success(dl.language_coverage_note)

            if dl.is_truncated:
                st.warning(f"Input had **{dl.token_count}** tokens (UniXcoder max: 512). Tail tokens were truncated.")

            st.caption(f"Model: `{dl.model_name}` · Embedding dim: `{dl.embedding_dim}` · Tokens: `{dl.token_count}` · Latency: `{dl.latency_ms} ms`")

            d1, d2 = st.columns([1.25, 1])
            with d1:
                st.markdown("##### Nearest Code Patterns & Anti-Patterns")
                match_df = pd.DataFrame([m.model_dump() for m in dl.top_matches])
                fig_dl = px.bar(
                    match_df,
                    x="similarity",
                    y="name",
                    color="kind",
                    orientation="h",
                    range_x=[0, 1],
                    color_discrete_map={
                        "anti_pattern": "#DC2626",
                        "algorithm": "#2563EB",
                        "data_structure": "#7C3AED",
                        "pattern": "#059669",
                    },
                    text_auto=".3f",
                )
                fig_dl.update_layout(
                    height=320,
                    margin=dict(l=10, r=10, t=35, b=10),
                    yaxis=dict(autorange="reversed"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                )
                st.plotly_chart(fig_dl, use_container_width=True)

                for m in dl.top_matches:
                    badge = "⚠️ Anti-Pattern" if m.kind == "anti_pattern" else f"📌 {m.kind.replace('_', ' ').title()}"
                    with st.expander(f"{badge} — {m.name} ({m.language}) · Cosine Similarity {m.similarity:.3f}"):
                        st.write(m.description)
                        st.info(f"**Advice:** {m.advice}")

            with d2:
                st.markdown("##### Zero-Shot Concept Tags (NL ↔ PL)")
                if dl.concept_tags:
                    c_df = pd.DataFrame([c.model_dump() for c in dl.concept_tags])
                    fig_c = px.bar(
                        c_df,
                        x="score",
                        y="concept",
                        orientation="h",
                        color="score",
                        color_continuous_scale="Teal",
                        text_auto=".3f",
                    )
                    fig_c.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
                    st.plotly_chart(fig_c, use_container_width=True)
                    st.caption("Computed via UniXcoder cross-modal cosine similarity against curated concept descriptions.")

    # GenAI helper
    ga = result.genai_output

    # Tab 2: Explain
    with tabs[2]:
        if ga and ga.explanation:
            ex = ga.explanation
            st.markdown(f"**Summary ({ga.learning_mode.title()} Mode · `{ga.model_name}`)**")
            st.write(ex.summary)
            if ex.mental_model:
                st.info(f"**Mental Model:** {ex.mental_model}")
            st.markdown("##### Line-by-Line Explanation")
            for item in ex.line_by_line:
                with st.expander(f"Lines {item.line_range}" + (f" — {item.concept}" if item.concept else "")):
                    st.code(item.code_snippet, language=result.detected_language.lower().replace("html/css", "html"))
                    st.write(item.explanation)
            if ex.key_takeaways:
                st.markdown("##### Key Takeaways")
                for tk in ex.key_takeaways:
                    st.markdown(f"- {tk}")
            if ex.glossary:
                st.markdown("##### Beginner Glossary")
                st.dataframe(pd.DataFrame([g.model_dump() for g in ex.glossary]), use_container_width=True, hide_index=True)
        else:
            render_gemini_missing_banner("Code explanations & line-by-line walkthroughs")

    # Tab 3: Bugs
    with tabs[3]:
        if ga and ga.bugs:
            st.write(f"**Overall Status:** {ga.bugs.overall_status}")
            if ga.bug_fix_verification:
                v = ga.bug_fix_verification
                st.info(f"**Local Cross-Verification:** {v.note}")
            for b in ga.bugs.issues:
                st.warning(f"**[{b.severity}] {b.issue_type}** (Line {b.line_number})\n\n{b.explanation}\n\n*Fix:* {b.fix_hint}")
            if ga.bugs.patched_code.strip():
                st.markdown("##### Suggested Patched Code")
                st.code(ga.bugs.patched_code, language=result.detected_language.lower().replace("html/css", "html"))
            if ga.bugs.confidence_notes:
                st.caption(ga.bugs.confidence_notes)
        else:
            render_gemini_missing_banner("AI bug detection & patch suggestions")

    # Tab 4: Optimize
    with tabs[4]:
        if ga and ga.optimization:
            st.write(ga.optimization.summary)
            if ga.optimization_verification:
                v = ga.optimization_verification
                st.info(f"**Local Cross-Verification:** {v.note}")
            for s in ga.optimization.suggestions:
                with st.expander(f"[{s.impact} Impact] {s.title}"):
                    st.write(s.rationale)
                    if s.before_snippet or s.after_snippet:
                        bcol, acol = st.columns(2)
                        with bcol:
                            st.caption("Before")
                            st.code(s.before_snippet)
                        with acol:
                            st.caption("After")
                            st.code(s.after_snippet)
            if ga.optimization.optimized_code.strip():
                st.markdown("##### Optimized Code")
                st.code(ga.optimization.optimized_code, language=result.detected_language.lower().replace("html/css", "html"))
        else:
            render_gemini_missing_banner("Optimization & refactoring suggestions")

    # Tab 5: Complexity
    with tabs[5]:
        if ga and ga.complexity:
            cx = ga.complexity
            cc1, cc2 = st.columns(2)
            with cc1:
                st.metric("Time Complexity", cx.time_complexity)
                st.write(cx.time_reasoning)
            with cc2:
                st.metric("Space Complexity", cx.space_complexity)
                st.write(cx.space_reasoning)
            if cx.bottleneck:
                st.warning(f"**Primary Bottleneck:** {cx.bottleneck}")
            if cx.scalability_note:
                st.caption(cx.scalability_note)
        else:
            sm = result.static_metrics
            st.markdown("##### Offline Structural Complexity Indicators")
            st.write(
                f"- **Loops detected:** `{sm.loop_count}`  \n"
                f"- **Max nesting depth:** `{sm.max_nesting_depth}`  \n"
                f"- **Recursion hint (Python AST):** `{sm.has_recursion_hint}`"
            )
            render_gemini_missing_banner("Full Big-O Time & Space complexity reasoning")

    # Tab 6: Docs
    with tabs[6]:
        if ga and ga.documentation:
            doc = ga.documentation
            st.markdown("##### Executive Summary")
            st.write(doc.executive_summary)
            if doc.parameters_or_inputs:
                st.markdown("##### Parameters / Inputs")
                for p in doc.parameters_or_inputs:
                    st.markdown(f"- {p}")
            if doc.returns_or_outputs:
                st.markdown(f"**Returns / Outputs:** {doc.returns_or_outputs}")
            if doc.documented_code:
                st.markdown("##### Documented Code")
                st.code(doc.documented_code, language=result.detected_language.lower().replace("html/css", "html"))
            if doc.usage_example:
                st.markdown("##### Usage Example")
                st.code(doc.usage_example, language=result.detected_language.lower().replace("html/css", "html"))
        else:
            render_gemini_missing_banner("Summarization & docstring generation")

    # Optional feedback widget linked to saved analysis
    if result.id:
        st.divider()
        f1, f2, f3 = st.columns([2.2, 0.8, 0.8])
        with f1:
            fb_note = st.text_input("Optional feedback note on this analysis", key="fb_note")
        with f2:
            if st.button("Helpful 👍", use_container_width=True):
                get_repository(settings).save_feedback(result.id, 1, fb_note)
                st.toast("Thanks! Positive feedback saved.")
        with f3:
            if st.button("Needs Work 👎", use_container_width=True):
                get_repository(settings).save_feedback(result.id, -1, fb_note)
                st.toast("Feedback saved for evaluation tracking.")
