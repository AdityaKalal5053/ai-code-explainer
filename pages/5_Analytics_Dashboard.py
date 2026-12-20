"""Page 5: Interactive Analytics Dashboard (Plotly charts from real stored history & quiz data)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui_helpers import get_repository, inject_css, render_kpi_card, render_sidebar_status

st.set_page_config(page_title="Analytics Dashboard | AI Code Explainer", page_icon="📊", layout="wide")
inject_css()
settings = render_sidebar_status()
repo = get_repository(settings)

st.title("Analytics Dashboard")
st.caption(f"Live analytics computed from **{repo.backend_name}** records — zero synthetic demo charts.")

analyses = repo.list_analyses(limit=500)
quizzes = repo.list_quiz_attempts(limit=200)
comparisons = repo.list_comparisons(limit=200)

if not analyses:
    st.info(
        "No analyses have been recorded yet. Run a few snippets on **Analyze Code** to populate "
        "your interactive Plotly dashboard."
    )
else:
    flat_rows = []
    for r in analyses:
        sm = r.get("static_metrics") or {}
        flat_rows.append(
            {
                "id": r["id"],
                "title": r["title"],
                "language": r["detected_language"],
                "quality_score": float(r["quality_score"]) if r.get("quality_score") is not None else None,
                "risk_level": r.get("risk_level") or "Unknown",
                "learning_mode": r.get("learning_mode") or "beginner",
                "sloc": float(sm.get("sloc", 0)),
                "cyclomatic_complexity": float(sm.get("cyclomatic_complexity", 1)),
                "nesting": float(sm.get("max_nesting_depth", 0)),
                "smells": int(sm.get("smell_count", 0)),
                "created_at": pd.to_datetime(r["created_at"], errors="coerce", utc=True),
            }
        )
    df = pd.DataFrame(flat_rows)

    avg_q = df["quality_score"].mean()
    avg_cc = df["cyclomatic_complexity"].mean()
    low_risk_pct = (df["risk_level"] == "Low").mean() * 100.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(render_kpi_card("Total Analyses", str(len(df)), f"{df['language'].nunique()} languages"), unsafe_allow_html=True)
    with k2:
        st.markdown(render_kpi_card("Avg Quality Score", f"{avg_q:.1f} / 100", f"{low_risk_pct:.0f}% Low Risk"), unsafe_allow_html=True)
    with k3:
        st.markdown(render_kpi_card("Avg Complexity (CC)", f"{avg_cc:.2f}", f"Total smells: {df['smells'].sum()}"), unsafe_allow_html=True)
    with k4:
        st.markdown(render_kpi_card("DL Comparisons", str(len(comparisons)), f"Quizzes taken: {len(quizzes)}"), unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        lang_counts = df["language"].value_counts().reset_index()
        lang_counts.columns = ["Language", "Count"]
        fig_lang = px.bar(
            lang_counts,
            x="Language",
            y="Count",
            color="Count",
            color_continuous_scale="Blues",
            title="Analyses by Programming Language",
            text_auto=True,
        )
        fig_lang.update_layout(height=320, coloraxis_showscale=False)
        st.plotly_chart(fig_lang, use_container_width=True)

    with c2:
        risk_counts = df["risk_level"].value_counts().reset_index()
        risk_counts.columns = ["Risk Level", "Count"]
        fig_risk = px.pie(
            risk_counts,
            names="Risk Level",
            values="Count",
            hole=0.48,
            title="Code Quality Risk Distribution",
            color="Risk Level",
            color_discrete_map={"Low": "#16A34A", "Moderate": "#D97706", "High": "#DC2626", "Unknown": "#94A3B8"},
        )
        fig_risk.update_layout(height=320)
        st.plotly_chart(fig_risk, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig_scatter = px.scatter(
            df,
            x="cyclomatic_complexity",
            y="quality_score",
            size="sloc",
            color="language",
            hover_name="title",
            title="Cyclomatic Complexity vs. Quality Score",
            labels={"cyclomatic_complexity": "Cyclomatic Complexity", "quality_score": "Quality Score (0-100)"},
        )
        fig_scatter.update_layout(height=340)
        st.plotly_chart(fig_scatter, use_container_width=True)

    with c4:
        trend_df = df.dropna(subset=["created_at"]).sort_values("created_at")
        fig_trend = px.line(
            trend_df,
            x="created_at",
            y="quality_score",
            markers=True,
            hover_name="title",
            title="Quality Score Over Time",
            labels={"created_at": "Timestamp (UTC)", "quality_score": "Quality Score"},
        )
        fig_trend.update_yaxes(range=[0, 105])
        fig_trend.update_layout(height=340)
        st.plotly_chart(fig_trend, use_container_width=True)

if quizzes:
    st.divider()
    st.markdown("### Interactive Quiz Performance")
    qdf = pd.DataFrame(quizzes)
    qdf["accuracy_pct"] = (qdf["score"] / qdf["total_questions"]) * 100.0
    fig_q = px.bar(
        qdf,
        x="title",
        y="accuracy_pct",
        color="difficulty",
        range_y=[0, 105],
        title="Quiz Accuracy by Attempt (%)",
        text_auto=".0f",
    )
    fig_q.update_layout(height=280)
    st.plotly_chart(fig_q, use_container_width=True)
