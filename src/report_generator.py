"""Export analysis results as Markdown, JSON, and polished ReportLab PDF reports.

Uses pure-Python `reportlab` + `matplotlib` PNG charts (no GTK/Cairo/Chromium required on Windows).
"""

from __future__ import annotations

import io
import json
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.schemas import AnalysisResult


def _xml_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def export_json(result: AnalysisResult) -> bytes:
    """Serialize the complete `AnalysisResult` to formatted UTF-8 JSON bytes."""
    payload = result.model_dump(mode="json")
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def _format_language_summary(result: AnalysisResult) -> tuple[str, str, str]:
    """Return ``(method_label, pdf_conf_cell, resolution_note)`` honestly for exports."""
    method = getattr(result, "language_resolution_method", "ml")
    note = getattr(result, "language_resolution_note", "") or ""
    lp = result.language_prediction

    if method == "manual":
        return "Manual Selection", "Manual", note or f"Manually selected ({result.detected_language})."
    if method == "fallback":
        return (
            "Fallback (ML unavailable)",
            "Fallback",
            note or "ML language classifier unavailable; defaulted static analyzer to Python.",
        )
    if method == "deterministic_refinement":
        if lp is not None:
            conf_cell = f"Refined\n(ML: {lp.confidence:.1%})"
            ml_detail = f"ML: {lp.predicted_language} {lp.confidence:.1%} → AST refined"
        elif result.language_confidence is not None:
            conf_cell = f"Refined\n(ML: {result.language_confidence:.1%})"
            ml_detail = f"ML: {result.language_confidence:.1%} → AST refined"
        else:
            conf_cell = "Refined"
            ml_detail = "Deterministic AST refinement"
        return f"Deterministic Refinement ({ml_detail})", conf_cell, note
    if method == "uncertain":
        if lp is not None:
            conf_cell = f"Uncertain\n({lp.confidence:.1%})"
            ml_detail = f"ML: {lp.predicted_language} {lp.confidence:.1%}"
        elif result.language_confidence is not None:
            conf_cell = f"Uncertain\n({result.language_confidence:.1%})"
            ml_detail = f"ML: {result.language_confidence:.1%}"
        else:
            conf_cell = "Uncertain"
            ml_detail = "Low confidence"
        return f"Uncertain ML ({ml_detail})", conf_cell, note

    # Standard ML prediction
    if result.language_confidence is not None:
        return (
            f"ML Classifier ({result.language_confidence:.1%} confidence)",
            f"{result.language_confidence:.1%} (ML)",
            note,
        )
    return "ML Classifier (confidence unavailable)", "N/A", note


def export_markdown(result: AnalysisResult) -> bytes:
    """Render a clean, GitHub-friendly Markdown report."""
    method_label, _, res_note = _format_language_summary(result)
    lines: list[str] = [
        f"# AI Code Explainer Report — {result.title}",
        "",
        f"- **Resolved Language:** {result.detected_language}",
        f"- **Language Detection Method:** {method_label}",
        *( [f"- **Language Resolution Note:** {res_note}"] if res_note else [] ),
        f"- **Quality Score:** {result.quality_score:.1f} / 100 ({result.risk_level} Risk)" if result.quality_score is not None else "- **Quality Score:** N/A",
        f"- **Learning Mode:** {result.learning_mode.title()}",
        f"- **Engines Run:** {', '.join(result.engines_run) or 'None'}",
        f"- **Analysis Depth:** `{result.static_metrics.analysis_depth}`",
        f"- **Timestamp (UTC):** {result.created_at.isoformat()}",
        "",
        "## Source Code",
        "```" + result.detected_language.lower().replace("html/css", "html").replace("c++", "cpp"),
        result.source_code,
        "```",
        "",
        "## Static / AST Metrics",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| LOC / SLOC | {result.static_metrics.loc} / {result.static_metrics.sloc} |",
        f"| Comment Ratio | {result.static_metrics.comment_ratio:.1%} |",
        f"| Cyclomatic Complexity | {result.static_metrics.cyclomatic_complexity} |",
        f"| Max Nesting Depth | {result.static_metrics.max_nesting_depth} |",
        f"| Functions / Classes | {result.static_metrics.function_count} / {result.static_metrics.class_count} |",
        f"| Loops / Recursion Hint | {result.static_metrics.loop_count} / {result.static_metrics.has_recursion_hint} |",
        f"| Maintainability Index | {result.static_metrics.maintainability_index if result.static_metrics.maintainability_index is not None else 'N/A (Python only)'} |",
        f"| Syntax Valid (Local AST) | {result.static_metrics.syntax_valid if result.static_metrics.syntax_valid is not None else 'Not checked locally'} |",
        "",
    ]

    if result.static_metrics.issues:
        lines.append("### Static Issues & Warnings")
        for issue in result.static_metrics.issues:
            ln = f"Line {issue.line_number}" if issue.line_number else "General"
            lines.append(f"- **[{issue.severity}] {issue.rule_id}** ({ln}): {issue.message} — *{issue.suggestion}*")
        lines.append("")

    if result.dl_insights:
        lines.extend([
            "## Deep Learning Insights (UniXcoder-base-nine)",
            f"- **Model:** `{result.dl_insights.model_name}` ({result.dl_insights.embedding_dim}-d embeddings)",
            f"- **Coverage:** {result.dl_insights.language_coverage_note}",
            f"- **Tokens:** {result.dl_insights.token_count} (Truncated: {result.dl_insights.is_truncated})",
            "",
        ])
        if result.dl_insights.concept_tags:
            tags = ", ".join(f"`{t.concept}` ({t.score:.2f})" for t in result.dl_insights.concept_tags)
            lines.extend([f"**Zero-shot concepts:** {tags}", ""])
        if result.dl_insights.top_matches:
            lines.append("### Nearest Code Patterns & Anti-Patterns")
            for m in result.dl_insights.top_matches:
                lines.append(f"- **{m.name}** (`{m.kind}`, {m.language}) — similarity **{m.similarity:.3f}**: {m.advice}")
            lines.append("")

    if result.genai_output:
        ga = result.genai_output
        lines.extend([f"## Generative AI Analysis (`{ga.model_name}`)", ""])
        if ga.explanation:
            lines.extend(["### Explanation Summary", ga.explanation.summary, ""])
            if ga.explanation.line_by_line:
                lines.append("#### Line-by-Line Walkthrough")
                for item in ga.explanation.line_by_line:
                    lines.append(f"- **Lines {item.line_range}:** {item.explanation}")
                lines.append("")
        if ga.bugs:
            lines.extend(["### Bug Audit", ga.bugs.overall_status, ""])
            for b in ga.bugs.issues:
                lines.append(f"- **[{b.severity}] {b.issue_type}** (Line {b.line_number}): {b.explanation} *Fix:* {b.fix_hint}")
            lines.append("")
        if ga.complexity:
            lines.extend([
                "### Time & Space Complexity",
                f"- **Time:** `{ga.complexity.time_complexity}` — {ga.complexity.time_reasoning}",
                f"- **Space:** `{ga.complexity.space_complexity}` — {ga.complexity.space_reasoning}",
                "",
            ])
        if ga.optimization:
            lines.extend(["### Optimization Suggestions", ga.optimization.summary, ""])
            for s in ga.optimization.suggestions:
                lines.append(f"- **[{s.impact}] {s.title}:** {s.rationale}")
            lines.append("")
        if ga.documentation:
            lines.extend(["### Documentation Summary", ga.documentation.executive_summary, ""])
    else:
        lines.extend([
            "## Generative AI Analysis",
            "_Not run (Offline Mode or GEMINI_API_KEY not configured)._",
            "",
        ])

    if result.warnings:
        lines.extend(["## Notes & Warnings"] + [f"- {w}" for w in result.warnings] + [""])

    return "\n".join(lines).encode("utf-8")


def _make_summary_chart_png(result: AnalysisResult) -> io.BytesIO:
    """Create a crisp 2-panel Matplotlib summary chart for PDF embedding."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.55), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    # Left panel: Quality Score gauge bar + language confidence
    ax0 = axes[0]
    labels = ["Quality Score"]
    values = [result.quality_score or 0.0]
    bar_colors = ["#16A34A" if (result.quality_score or 0) >= 75 else "#D97706" if (result.quality_score or 0) >= 50 else "#DC2626"]
    if result.language_confidence is not None:
        labels.append("Lang Confidence")
        values.append(result.language_confidence * 100.0)
        bar_colors.append("#2563EB")
    y_pos = list(range(len(labels)))
    ax0.barh(y_pos, values, color=bar_colors, height=0.52)
    ax0.set_xlim(0, 108)
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(labels, fontsize=8.5, color="#0F172A")
    ax0.invert_yaxis()
    ax0.set_title("ML Scores (%)", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax0.grid(axis="x", linestyle="--", alpha=0.35)
    ax0.spines[["top", "right"]].set_visible(False)
    for idx, val in enumerate(values):
        ax0.text(min(val + 2, 92), idx, f"{val:.1f}", va="center", fontsize=8, color="#0F172A", fontweight="bold")

    # Right panel: Top DL similarity matches or static structure counts
    ax1 = axes[1]
    if result.dl_insights and result.dl_insights.top_matches:
        top = result.dl_insights.top_matches[:4]
        p_labels = [m.name[:18] + (".." if len(m.name) > 18 else "") for m in top]
        p_vals = [max(0.0, m.similarity) for m in top]
        p_colors = ["#DC2626" if m.kind == "anti_pattern" else "#0284C7" for m in top]
        ax1.barh(range(len(p_labels)), p_vals, color=p_colors, height=0.55)
        ax1.set_xlim(0, 1.08)
        ax1.set_yticks(range(len(p_labels)))
        ax1.set_yticklabels(p_labels, fontsize=7.5, color="#0F172A")
        ax1.invert_yaxis()
        ax1.set_title("Top DL Matches (Cosine)", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax1.grid(axis="x", linestyle="--", alpha=0.35)
        ax1.spines[["top", "right"]].set_visible(False)
        for idx, val in enumerate(p_vals):
            ax1.text(min(val + 0.02, 0.90), idx, f"{val:.2f}", va="center", fontsize=7.5, color="#0F172A")
    else:
        sm = result.static_metrics
        s_labels = ["SLOC", "Functions", "Loops", "Nesting", "Smells"]
        s_vals = [sm.sloc, sm.function_count, sm.loop_count, sm.max_nesting_depth, sm.smell_count]
        ax1.bar(s_labels, s_vals, color="#2563EB", width=0.55)
        ax1.set_title("Static Code Structure", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax1.tick_params(axis="x", labelsize=7.5)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.spines[["top", "right"]].set_visible(False)

    plt.tight_layout(pad=1.1)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def export_pdf(result: AnalysisResult) -> bytes:
    """Build a polished multi-section PDF report using pure-Python ReportLab."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title=f"AI Code Explainer — {result.title}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle", parent=styles["Heading1"], fontSize=17, textColor=colors.HexColor("#0F172A"), spaceAfter=4
    )
    sub_style = ParagraphStyle(
        "DocSub", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#475569"), spaceAfter=10
    )
    h2_style = ParagraphStyle(
        "H2", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#1D4ED8"), spaceBefore=10, spaceAfter=5
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=9.2, leading=13, textColor=colors.HexColor("#1E293B")
    )
    code_style = ParagraphStyle(
        "CodeBlock",
        parent=styles["Code"],
        fontName="Courier",
        fontSize=7.4,
        leading=9.5,
        backColor=colors.HexColor("#F1F5F9"),
        borderColor=colors.HexColor("#CBD5E1"),
        borderWidth=0.5,
        borderPadding=6,
        textColor=colors.HexColor("#0F172A"),
    )

    story: list[Any] = []
    story.append(Paragraph("AI Code Explainer — Analysis Report", title_style))
    story.append(
        Paragraph(
            f"<b>{_xml_escape(result.title)}</b> &nbsp;|&nbsp; "
            f"Generated {result.created_at.strftime('%Y-%m-%d %H:%M UTC')} &nbsp;|&nbsp; "
            f"Mode: {result.learning_mode.title()}",
            sub_style,
        )
    )

    # KPI summary table
    method_label, conf_str, res_note = _format_language_summary(result)
    q_str = f"{result.quality_score:.1f} / 100" if result.quality_score is not None else "N/A"
    kpi_data = [
        ["Resolved Language", "Detection / Conf", "Quality Score", "Risk Level", "Static Depth"],
        [
            result.detected_language,
            conf_str,
            q_str,
            result.risk_level or "N/A",
            result.static_metrics.analysis_depth,
        ],
    ]
    kpi_table = Table(kpi_data, colWidths=[3.5 * cm, 3.2 * cm, 3.0 * cm, 2.8 * cm, 3.3 * cm])
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#EFF6FF")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(kpi_table)
    story.append(Spacer(1, 5))
    note_text = f"<b>Language Resolution ({_xml_escape(method_label)}):</b> " + (
        _xml_escape(res_note) if res_note else _xml_escape(result.detected_language)
    )
    story.append(Paragraph(note_text, body_style))
    story.append(Spacer(1, 6))

    # Visual chart
    chart_buf = _make_summary_chart_png(result)
    story.append(Image(chart_buf, width=17.4 * cm, height=6.1 * cm))
    story.append(Spacer(1, 6))

    # Static Metrics
    sm = result.static_metrics
    story.append(Paragraph("1. Static & Structural Metrics", h2_style))
    m_rows = [
        ["Metric", "Value", "Metric", "Value"],
        ["LOC / SLOC", f"{sm.loc} / {sm.sloc}", "Cyclomatic Complexity", str(sm.cyclomatic_complexity)],
        ["Comment Ratio", f"{sm.comment_ratio:.1%}", "Max Nesting Depth", str(sm.max_nesting_depth)],
        ["Functions / Classes", f"{sm.function_count} / {sm.class_count}", "Loops / Recursion", f"{sm.loop_count} / {sm.has_recursion_hint}"],
        [
            "Maintainability Index",
            str(sm.maintainability_index) if sm.maintainability_index is not None else "N/A",
            "Local Syntax Check",
            str(sm.syntax_valid) if sm.syntax_valid is not None else "Python only",
        ],
    ]
    m_table = Table(m_rows, colWidths=[4.2 * cm, 3.7 * cm, 4.4 * cm, 3.5 * cm])
    m_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(m_table)

    if sm.issues:
        story.append(Spacer(1, 5))
        for issue in sm.issues[:8]:
            ln = f"Line {issue.line_number}" if issue.line_number else "General"
            story.append(
                Paragraph(
                    f"&bull; <b>[{_xml_escape(issue.severity)}] {_xml_escape(issue.rule_id)}</b> ({ln}): "
                    f"{_xml_escape(issue.message)}",
                    body_style,
                )
            )

    # DL Insights
    if result.dl_insights:
        dl = result.dl_insights
        story.append(Paragraph("2. Deep Learning Insights (UniXcoder-base-nine)", h2_style))
        story.append(
            Paragraph(
                f"Model: <b>{_xml_escape(dl.model_name)}</b> ({dl.embedding_dim}-d) &nbsp;|&nbsp; "
                f"Tokens: {dl.token_count} (Truncated: {dl.is_truncated})<br/>"
                f"<i>{_xml_escape(dl.language_coverage_note)}</i>",
                body_style,
            )
        )
        if dl.concept_tags:
            tags = ", ".join(f"{t.concept} ({t.score:.2f})" for t in dl.concept_tags)
            story.append(Paragraph(f"<b>Detected Concepts:</b> {_xml_escape(tags)}", body_style))
        if dl.top_matches:
            story.append(Spacer(1, 4))
            p_rows = [["Pattern / Anti-Pattern", "Kind", "Lang", "Cosine Sim"]]
            for m in dl.top_matches[:5]:
                p_rows.append([m.name, m.kind, m.language, f"{m.similarity:.3f}"])
            pt = Table(p_rows, colWidths=[7.5 * cm, 3.0 * cm, 2.5 * cm, 2.8 * cm])
            pt.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0284C7")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                    ]
                )
            )
            story.append(pt)

    # GenAI section
    story.append(Paragraph("3. Generative AI Analysis (Gemini)", h2_style))
    if result.genai_output:
        ga = result.genai_output
        if ga.explanation:
            story.append(Paragraph(f"<b>Summary:</b> {_xml_escape(ga.explanation.summary)}", body_style))
            story.append(Spacer(1, 3))
            for item in ga.explanation.line_by_line[:12]:
                story.append(
                    Paragraph(
                        f"&bull; <b>Lines {_xml_escape(item.line_range)}:</b> {_xml_escape(item.explanation)}",
                        body_style,
                    )
                )
        if ga.bugs and ga.bugs.issues:
            story.append(Spacer(1, 4))
            story.append(Paragraph("<b>Bug Findings:</b>", body_style))
            for b in ga.bugs.issues[:8]:
                story.append(
                    Paragraph(
                        f"&bull; [{_xml_escape(b.severity)}] {_xml_escape(b.issue_type)} "
                        f"(Line {_xml_escape(b.line_number)}): {_xml_escape(b.explanation)}",
                        body_style,
                    )
                )
        if ga.complexity:
            story.append(Spacer(1, 4))
            story.append(
                Paragraph(
                    f"<b>Time Complexity:</b> {_xml_escape(ga.complexity.time_complexity)} — "
                    f"{_xml_escape(ga.complexity.time_reasoning)}<br/>"
                    f"<b>Space Complexity:</b> {_xml_escape(ga.complexity.space_complexity)} — "
                    f"{_xml_escape(ga.complexity.space_reasoning)}",
                    body_style,
                )
            )
    else:
        story.append(
            Paragraph(
                "Generative AI analysis was not executed (Offline Mode or GEMINI_API_KEY not configured). "
                "Static, ML, and DL results above are genuinely computed locally.",
                body_style,
            )
        )

    # Source Code preview (capped safely to keep PDF clean)
    story.append(Paragraph("4. Submitted Source Code", h2_style))
    snippet_lines = result.source_code.splitlines()[:90]
    display_code = "\n".join(snippet_lines)
    if len(result.source_code.splitlines()) > 90:
        display_code += "\n... (truncated in PDF preview; full code included in JSON/Markdown exports)"
    story.append(Preformatted(display_code, code_style))

    # Footer / Disclaimer
    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "<i>Disclaimer: Quality scores reflect an ML model trained on a documented static-quality rubric. "
            "DL similarity uses pretrained microsoft/unixcoder-base-nine embeddings. GenAI outputs (when run) "
            "should be independently reviewed before production use.</i>",
            ParagraphStyle("Foot", parent=styles["Normal"], fontSize=7.4, textColor=colors.HexColor("#64748B")),
        )
    )

    doc.build(story)
    buf.seek(0)
    return buf.getvalue()
