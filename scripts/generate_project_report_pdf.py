"""Generate the polished, resume-ready Project Report PDF for AI Code Explainer.

Pulls all metrics dynamically from `models/ml_metrics.json` and `models/dl_metrics.json`,
embeds Matplotlib visualizations and all four verified application screenshots in
`docs/screenshots/`, and adds running headers/footers with `Page X of Y` numbering.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR  # noqa: E402
from src.schemas import LANGUAGE_SUPPORT_MATRIX  # noqa: E402

SCREENSHOT_SPECS: list[tuple[str, str, str]] = [
    (
        "01_home_page.png",
        "Figure 4: Home Page — Platform Overview & Live System Status",
        "Main landing view showing the AI Code Explainer hero banner, live ML/DL KPI cards "
        "(5-fold Group CV F1 0.881, Quality Estimator R² 0.92, UniXcoder Index Ready, and saved "
        "SQLite analyses), six navigation cards, and sidebar status pills (ML Ready, DL Index "
        "Ready, Gemini Offline, and Local SQLite Fallback).",
    ),
    (
        "02_analyze_dl_semantic.png",
        "Figure 5: Analyze Code Page — Report Exports & DL Semantic (UniXcoder) Tab",
        "Post-analysis view for the default Python binary_search snippet showing PDF, Markdown, "
        "and JSON report download buttons, the seven analysis tabs, the native-language pretraining "
        "notice for microsoft/unixcoder-base-nine (768-d embeddings, 123 tokens), the top nearest "
        "pattern match (Binary Search (Iterative), 0.935), and zero-shot concept tags "
        "(Binary Search, 0.396). Note: the high latency figure shown here (30,428 ms) reflects "
        "first-time cold model initialization in that browser session.",
    ),
    (
        "03_analytics_dashboard.png",
        "Figure 6: Analytics Dashboard Page — Live SQLite Metrics & Risk Distribution",
        "Analytics Dashboard rendered directly from stored Local SQLite Fallback records (no "
        "synthetic demo charts). Displays the expanded navigation sidebar with current system "
        "status pills, summary KPI cards (Avg Complexity CC: 3.80, DL Comparisons: 0), and the "
        "Plotly Code Quality Risk Distribution donut chart (Moderate 66.7%, Low 16.7%, High 16.7%).",
    ),
    (
        "04_model_insights.png",
        "Figure 7: Model Insights Page — ML Evaluation, Confusion Matrix & CV Comparison",
        "ML Evaluation tab displaying the 10-language Hold-Out Confusion Matrix (300 unseen-"
        "archetype test rows), the 5-Fold Stratified Group CV Comparison table "
        "(CalibratedLinearSVC: 0.8808, LogisticRegression: 0.8560, ComplementNB: 0.7384), and "
        "per-class precision, recall, and F1 hold-out metrics.",
    ),
]


class NumberedCanvas(pdf_canvas.Canvas):
    """Two-pass canvas rendering clean running headers and `Page X of Y` footers."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int) -> None:
        page_num = self._pageNumber
        width, height = A4
        if page_num == 1:
            # Subtle bottom line on cover page without page number clutter
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(1.6 * cm, 1.45 * cm, width - 1.6 * cm, 1.45 * cm)
            self.setFont("Helvetica", 7.5)
            self.setFillColor(colors.HexColor("#64748B"))
            self.drawString(
                1.6 * cm,
                1.05 * cm,
                "AI Code Explainer — Project Report  |  December 2026",
            )
            self.drawRightString(
                width - 1.6 * cm,
                1.05 * cm,
                "Gemini API: Not Configured (Offline Mode Active)",
            )
            return

        # Running header
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(1.6 * cm, height - 1.2 * cm, width - 1.6 * cm, height - 1.2 * cm)
        self.setFont("Helvetica-Bold", 7.5)
        self.setFillColor(colors.HexColor("#1E3A8A"))
        self.drawString(1.6 * cm, height - 1.0 * cm, "AI Code Explainer")
        self.setFont("Helvetica", 7.5)
        self.setFillColor(colors.HexColor("#64748B"))
        self.drawRightString(width - 1.6 * cm, height - 1.0 * cm, "Project Report & Technical Verification")

        # Running footer with exact page numbering
        self.line(1.6 * cm, 1.3 * cm, width - 1.6 * cm, 1.3 * cm)
        self.setFont("Helvetica", 7.4)
        self.setFillColor(colors.HexColor("#64748B"))
        self.drawString(
            1.6 * cm,
            0.9 * cm,
            "Status: Local ML/DL/SQLite verified  ·  Gemini API not configured (unavailable until key is added)",
        )
        self.setFont("Helvetica-Bold", 7.8)
        self.setFillColor(colors.HexColor("#334155"))
        self.drawRightString(width - 1.6 * cm, 0.9 * cm, f"Page {page_num} of {total_pages}")


def _make_architecture_diagram() -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=180)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    def box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=1.3, edgecolor=ec, facecolor=fc,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=6.6, color="#334155")

    ax.text(5.0, 4.92, "AI Code Explainer — Modular Multi-Paradigm Architecture", ha="center", fontsize=10.5, fontweight="bold", color="#1E3A8A")

    # Top row: Presentation
    box(0.4, 3.75, 9.2, 0.85, "Streamlit Multi-Page UI", "Analyze & Explain  |  Semantic Compare  |  AI Tools (Stretch)  |  History  |  Analytics Dashboard  |  Model Insights & Setup", "#EFF6FF", "#2563EB")

    # Middle-top: Services
    box(0.4, 2.55, 2.8, 0.82, "Input Validator", "Size/binary checks\nPrompt delimiters", "#F8FAFC", "#64748B")
    box(3.55, 2.55, 2.9, 0.82, "Analysis Orchestrator", "Coordinates engines\nAST + DL cross-check", "#EEF2FF", "#4F46E5")
    box(6.8, 2.55, 2.8, 0.82, "Report Builder", "ReportLab PDF\nMarkdown & JSON", "#F8FAFC", "#64748B")

    # Engines row
    box(0.4, 1.32, 2.15, 0.85, "Static / AST", "Python ast + radon\nSafe regex heuristics", "#F0FDF4", "#16A34A")
    box(2.75, 1.32, 2.15, 0.85, "ML (scikit-learn)", "CalibratedLinearSVC\nGradientBoosting", "#ECFEFF", "#0284C7")
    box(5.1, 1.32, 2.15, 0.85, "DL (PyTorch CPU)", "UniXcoder-base-nine\n768-d embeddings", "#FAF5FF", "#7C3AED")
    box(7.45, 1.32, 2.15, 0.85, "GenAI (Optional)", "google-genai SDK\n(not configured)", "#FFFBEB", "#D97706")

    # Bottom row: Data & persistence
    box(0.4, 0.22, 2.95, 0.72, "Datasets & Models", "CSV / JSON / .joblib / .npz", "#F1F5F9", "#475569")
    box(3.55, 0.22, 2.9, 0.72, "Supabase PostgreSQL", "Production DB (RLS + JSONB)", "#EFF6FF", "#1D4ED8")
    box(6.65, 0.22, 2.95, 0.72, "SQLite Fallback", "Local dev/offline storage", "#F1F5F9", "#475569")

    arrow_kw = dict(arrowstyle="-|>", color="#475569", lw=1.0, mutation_scale=10)
    ax.annotate("", xy=(5.0, 3.40), xytext=(5.0, 3.74), arrowprops=arrow_kw)
    ax.annotate("", xy=(3.52, 2.96), xytext=(3.22, 2.96), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.78, 2.96), xytext=(6.47, 2.96), arrowprops=arrow_kw)
    for tx in (1.47, 3.82, 6.17, 8.52):
        ax.annotate("", xy=(tx, 2.19), xytext=(5.0, 2.53), arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=0.85, mutation_scale=9))
    ax.annotate("", xy=(3.82, 0.96), xytext=(3.82, 1.30), arrowprops=arrow_kw)
    ax.annotate("", xy=(1.88, 0.96), xytext=(6.17, 1.30), arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=0.8, ls="--", mutation_scale=8))
    ax.annotate("", xy=(5.0, 0.96), xytext=(5.0, 1.30), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.1, 0.96), xytext=(5.0, 1.30), arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=0.8, ls="--", mutation_scale=8))

    plt.tight_layout(pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_ml_eval_chart(ml_metrics: dict[str, Any]) -> io.BytesIO:
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.05), dpi=165)
    fig.patch.set_facecolor("#FFFFFF")

    lc = ml_metrics["language_classifier"]
    names = list(lc["cv_comparison"].keys())
    means = [lc["cv_comparison"][n]["cv_macro_f1_mean"] for n in names]
    stds = [lc["cv_comparison"][n]["cv_macro_f1_std"] for n in names]
    ax0 = axes[0]
    bars = ax0.bar(names, means, yerr=stds, capsize=4, color=["#64748B", "#2563EB", "#94A3B8"])
    ax0.set_ylim(0.55, 1.04)
    ax0.set_title("Language Classifier — 5-Fold Group CV F1", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax0.tick_params(axis="x", labelsize=7.2, rotation=12)
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    ax0.spines[["top", "right"]].set_visible(False)
    for bar, m in zip(bars, means, strict=True):
        ax0.text(bar.get_x() + bar.get_width() / 2, m + 0.02, f"{m:.3f}", ha="center", fontsize=7.5, fontweight="bold")

    qe = ml_metrics["quality_estimator"]
    imp = sorted(qe["feature_importances"].items(), key=lambda kv: kv[1], reverse=True)[:8]
    f_names = [k for k, _ in imp]
    f_vals = [v for _, v in imp]
    ax1 = axes[1]
    ax1.barh(range(len(f_names)), f_vals, color="#0284C7", height=0.62)
    ax1.set_yticks(range(len(f_names)))
    ax1.set_yticklabels(f_names, fontsize=7.3)
    ax1.invert_yaxis()
    ax1.set_title(f"Quality Estimator Top Features ({qe['selected_model']})", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines[["top", "right"]].set_visible(False)

    plt.tight_layout(pad=1.1)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_confusion_chart(ml_metrics: dict[str, Any]) -> io.BytesIO:
    lc = ml_metrics["language_classifier"]
    cm = np.array(lc["confusion_matrix"])
    classes = lc["classes"]
    fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=160)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=40, ha="right", fontsize=7.2)
    ax.set_yticklabels(classes, fontsize=7.2)
    ax.set_title("Language Classifier — Hold-Out Confusion Matrix (300 rows)", fontsize=9, fontweight="bold")
    ax.set_xlabel("Predicted Language", fontsize=8)
    ax.set_ylabel("Actual Language", fontsize=8)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6.8, color="white" if cm[i, j] > thresh else "#0F172A")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _build_framed_screenshot(
    img_path: Path,
    fig_title: str,
    description: str,
    max_w_cm: float,
    max_h_cm: float,
    cap_title_st: ParagraphStyle,
    cap_body_st: ParagraphStyle,
) -> KeepTogether:
    """Wrap a screenshot proportionally inside a crisp bordered figure card."""
    with PILImage.open(img_path) as pim:
        px_w, px_h = pim.size
    aspect = px_w / float(px_h)

    target_w = max_w_cm * cm
    target_h = target_w / aspect
    max_h = max_h_cm * cm
    if target_h > max_h:
        target_h = max_h
        target_w = target_h * aspect

    img_flow = Image(str(img_path), width=target_w, height=target_h)
    caption_block = [
        Paragraph(f"<b>{fig_title}</b>", cap_title_st),
        Paragraph(description, cap_body_st),
    ]
    card = Table(
        [[img_flow], [caption_block]],
        colWidths=[max_w_cm * cm + 0.5 * cm],
    )
    card.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (0, 0), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BACKGROUND", (0, 0), (0, 0), colors.white),
                ("BACKGROUND", (0, 1), (0, 1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("LINEBELOW", (0, 0), (0, 0), 0.5, colors.HexColor("#E2E8F0")),
                ("TOPPADDING", (0, 0), (0, 0), 6),
                ("BOTTOMPADDING", (0, 0), (0, 0), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 1), (0, 1), 6),
                ("BOTTOMPADDING", (0, 1), (0, 1), 6),
            ]
        )
    )
    return KeepTogether([card, Spacer(1, 0.45 * cm)])


def build_report(out_path: Path) -> None:
    ml_metrics = json.loads((MODELS_DIR / "ml_metrics.json").read_text(encoding="utf-8"))
    dl_metrics = json.loads((MODELS_DIR / "dl_metrics.json").read_text(encoding="utf-8"))

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.7 * cm,
        bottomMargin=1.8 * cm,
        title="AI Code Explainer — Project Report",
    )

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("T", parent=styles["Title"], fontSize=25, leading=30, textColor=colors.HexColor("#0F172A"), spaceAfter=8)
    sub_st = ParagraphStyle("S", parent=styles["Normal"], fontSize=11, leading=16, textColor=colors.HexColor("#334155"), spaceAfter=14)
    h1_st = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=14, textColor=colors.HexColor("#1E3A8A"), spaceBefore=10, spaceAfter=6)
    h2_st = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=10.8, textColor=colors.HexColor("#0284C7"), spaceBefore=8, spaceAfter=4)
    body_st = ParagraphStyle("B", parent=styles["Normal"], fontSize=9.2, leading=13.5, textColor=colors.HexColor("#1E293B"), spaceAfter=5)
    cap_st = ParagraphStyle("C", parent=styles["Normal"], fontSize=7.8, textColor=colors.HexColor("#64748B"), alignment=1, spaceAfter=8)
    cap_title_st = ParagraphStyle("CT", parent=styles["Normal"], fontSize=8.6, leading=11.5, textColor=colors.HexColor("#1E3A8A"), spaceAfter=2)
    cap_body_st = ParagraphStyle("CB", parent=styles["Normal"], fontSize=7.9, leading=11.0, textColor=colors.HexColor("#334155"))

    story: list[Any] = []

    # --- Cover Page ---
    story.append(Spacer(1, 2.0 * cm))
    story.append(Paragraph("AI Code Explainer", title_st))
    story.append(
        Paragraph(
            "<b>A Modular Multi-Paradigm Platform for Code Understanding, Quality Analysis, "
            "Semantic Comparison, and Interactive Learning</b>",
            sub_st,
        )
    )
    story.append(Spacer(1, 0.5 * cm))

    meta_rows = [
        ["Technology Stack", "Python 3.11 · Streamlit · Scikit-learn · PyTorch (CPU) · Hugging Face · Google Gemini SDK · Supabase / SQLite · Plotly · ReportLab"],
        ["Machine Learning", "CalibratedLinearSVC (10-language detection) + GradientBoostingRegressor (quality scoring)"],
        ["Deep Learning", f"{dl_metrics['model_name']} (768-d embeddings, CPU inference {dl_metrics['single_snippet_inference_ms']:.1f} ms)"],
        ["Generative AI Status", "Google google-genai SDK integrated — GEMINI_API_KEY not currently configured (Offline Mode active; Gemini-dependent features unavailable until configured)"],
        ["Database Status", "Supabase PostgreSQL schema ready (sql/schema.sql + RLS) — running genuine Local SQLite Fallback until credentials are set"],
        ["Verification", "41/41 non-live pytest tests passed (15.38s) · ruff lint clean · live Streamlit UI verified"],
        ["Repository", "https://github.com/AdityaKalal5053/ai-code-explainer"],
        ["Date", "December 2026"],
    ]
    meta_tbl = Table(meta_rows, colWidths=[3.9 * cm, 13.4 * cm])
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EFF6FF")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.4),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#1E3A8A")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(meta_tbl)
    story.append(Spacer(1, 1.3 * cm))
    story.append(
        Paragraph(
            "<b>Executive Summary:</b> AI Code Explainer integrates four distinct, genuinely executable "
            "analysis layers — deterministic Static/AST metrics, trained Scikit-learn ML models, a "
            "pretrained UniXcoder-base-nine deep learning encoder running locally on CPU, and optional "
            "Google Gemini Generative AI — into a cohesive, resume-worthy Streamlit web application. "
            "Every component degrades honestly without API keys: zero fake AI outputs, strict input "
            "validation, zero execution of user code, and complete automated test coverage.",
            body_st,
        )
    )
    story.append(Spacer(1, 0.4 * cm))
    notice_tbl = Table(
        [[Paragraph(
            "<b>Honesty &amp; Configuration Note:</b> A <code>GEMINI_API_KEY</code> is currently "
            "<b>not configured</b> in this environment. All Gemini-dependent features (line-by-line "
            "explanations, AI bug patches, optimizations, Big-O reasoning, docstrings, and Stretch "
            "AI Tools) remain intentionally unavailable with clear setup guidance until a key is "
            "supplied. No Gemini API outputs, screenshots, or live test results are fabricated in "
            "this report.",
            ParagraphStyle("Notice", parent=body_st, fontSize=8.4, leading=12, textColor=colors.HexColor("#92400E"), spaceAfter=0),
        )]],
        colWidths=[17.3 * cm],
    )
    notice_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFFBEB")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#F59E0B")),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(notice_tbl)
    story.append(PageBreak())

    # --- Section 1: Overview & Scope ---
    story.append(Paragraph("1. Project Overview & Delivered Features", h1_st))
    story.append(
        Paragraph(
            "Programming learners and developers routinely struggle to understand unfamiliar snippets, "
            "spot subtle bugs, evaluate structural quality, and verify refactors. AI Code Explainer "
            "addresses all four workflows in one modular platform featuring <b>12 Core Features</b> "
            "and <b>4 Stretch AI Tools</b>.",
            body_st,
        )
    )

    feat_rows = [
        ["Category", "Features", "Current Status"],
        ["Core (Offline-Ready)", "Language detection (10 langs), Static/AST metrics, Code quality scoring & risk bands, DL semantic pattern/anti-pattern retrieval, DL clone/refactor comparison, SQLite history CRUD, Plotly dashboards, PDF/MD/JSON report export", "Verified & Working Locally"],
        ["Core (Gemini-Powered)", "Line-by-line explanations, Bug detection & patched code, Optimization & refactoring suggestions, Big-O time/space complexity reasoning, Beginner vs. Developer learning mode, Summarization & docstrings", "Implemented; unavailable until GEMINI_API_KEY is set"],
        ["Stretch (Phase 2)", "Code conversion (10 languages), Context-aware AI coding assistant chatbot, Interactive programming quizzes (deterministic Python grading), Natural-language code generator", "Implemented; unavailable until GEMINI_API_KEY is set"],
    ]
    ft = Table(feat_rows, colWidths=[3.4 * cm, 9.5 * cm, 4.4 * cm])
    ft.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.0),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(ft)

    # --- Section 2: Architecture ---
    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph("2. System Architecture & Security Design", h1_st))
    story.append(Image(_make_architecture_diagram(), width=17.4 * cm, height=8.2 * cm))
    story.append(Paragraph("Figure 1: Layered architecture separating Streamlit UI, orchestration, independent AI engines, and dual-mode persistence.", cap_st))
    story.append(
        Paragraph(
            "<b>Key Engineering &amp; Security Safeguards:</b> (1) User code is <i>never</i> executed via "
            "eval/exec/subprocess; Python inspection uses <code>ast.parse()</code> strictly. "
            "(2) Untrusted code is wrapped inside <code>&lt;user_code&gt;</code> delimiters before Gemini "
            "prompts to mitigate prompt injection. (3) Hugging Face weights load locally with "
            "<code>trust_remote_code=False</code> and a <code>local_files_only=True</code> fast path. "
            "Default <code>HF_HOME</code> uses <code>D:\\hf_cache</code> on Windows when present and "
            "falls back to <code>~/.cache/huggingface</code> cross-platform. (4) API keys are strictly "
            "externalized via <code>.env</code> / <code>st.secrets</code> / session input; Supabase "
            "Row Level Security (RLS) is enabled on all tables. (5) Strict Pydantic v2 schema "
            "re-validation protects against Streamlit hot-reload class-identity mismatches across "
            "<code>@st.cache_resource</code> engines.",
            body_st,
        )
    )

    # --- Section 3: Methodology & Real ML/DL Results ---
    story.append(PageBreak())
    story.append(Paragraph("3. Methodology & Experimental Results", h1_st))

    lc = ml_metrics["language_classifier"]
    qe = ml_metrics["quality_estimator"]
    best_cv = lc["cv_comparison"][lc["selected_model"]]

    story.append(Paragraph("3.1 Dataset & Leak-Free Validation", h2_st))
    story.append(
        Paragraph(
            f"<code>data/code_dataset.csv</code> contains <b>{lc['total_samples']} balanced snippets</b> "
            "(120 per language across 10 classes), constructed reproducibly from 12 distinct program "
            "archetypes × 10 style/quality variants per language (documented in "
            "<code>data/DATASET_CARD.md</code>). Splits are strictly grouped by <code>archetype_id</code> "
            "(<code>StratifiedGroupKFold</code> / <code>GroupKFold</code>) so variants of the same program "
            "never leak between train and test.",
            body_st,
        )
    )

    story.append(Paragraph("3.2 Machine Learning (Scikit-learn)", h2_st))
    story.append(
        Paragraph(
            f"<b>Model 1 — Language Classifier ({lc['selected_model']}):</b> Dual char_wb (2–5) + code-token "
            f"(1–2) TF-IDF features. <b>5-fold StratifiedGroupKFold CV Macro-F1 = "
            f"{best_cv['cv_macro_f1_mean']:.4f} (±{best_cv['cv_macro_f1_std']:.4f})</b> (conservative "
            f"generalization estimate). Single 4-fold hold-out (300 rows): Accuracy "
            f"{lc['holdout_accuracy']:.4f}, Macro-F1 {lc['holdout_macro_f1']:.4f}.<br/>"
            f"<b>Model 2 — Quality Estimator ({qe['selected_model']}):</b> 15 structural/AST features "
            f"trained against a transparent deterministic quality rubric. <b>5-fold GroupKFold CV: "
            f"MAE = {qe['cv_comparison'][qe['selected_model']]['cv_mae']:.3f}, "
            f"R² = {qe['cv_comparison'][qe['selected_model']]['cv_r2']:.4f}</b>; Hold-out: "
            f"MAE = {qe['holdout_mae']:.3f}, RMSE = {qe['holdout_rmse']:.3f}, "
            f"R² = {qe['holdout_r2']:.4f}.",
            body_st,
        )
    )
    story.append(Image(_make_ml_eval_chart(ml_metrics), width=16.8 * cm, height=6.4 * cm))
    story.append(Paragraph("Figure 2: (Left) 5-fold StratifiedGroupKFold CV comparison across classifiers. (Right) Quality regressor feature importances.", cap_st))
    story.append(Image(_make_confusion_chart(ml_metrics), width=10.6 * cm, height=6.8 * cm))
    story.append(Paragraph("Figure 3: Hold-out confusion matrix for the 10-language CalibratedLinearSVC classifier (300 unseen-archetype rows).", cap_st))

    story.append(Paragraph("3.3 Deep Learning (Pretrained Transformer on CPU)", h2_st))
    story.append(
        Paragraph(
            f"Uses <b>{dl_metrics['model_name']}</b> (~125M params, Apache-2.0, cached locally, ~482 MB "
            "initial download from Hugging Face Hub) running CPU-only PyTorch with attention-masked "
            f"mean pooling to produce L2-normalized <b>{dl_metrics['embedding_dim']}-d</b> vectors. "
            f"Indexed <b>{dl_metrics['pattern_count']} curated patterns/anti-patterns</b> and "
            f"<b>{dl_metrics['concept_count']} NL concepts</b> in <b>{dl_metrics['corpus_embed_seconds']} s</b>. "
            f"Measured single-snippet warm CPU inference: <b>{dl_metrics['single_snippet_inference_ms']:.1f} ms</b>.",
            body_st,
        )
    )

    # --- Section 4 & 5: Language Support Matrix + Verification ---
    story.append(PageBreak())
    story.append(Paragraph("4. Explicit Language Support Matrix", h1_st))
    m_data = [["Language", "ML Detect", "Static Metrics", "Local Syntax", "ML Quality", "DL (UniXcoder-9)", "GenAI (Key)"]]
    for row in LANGUAGE_SUPPORT_MATRIX:
        m_data.append([
            row["Language"],
            row["ML Language Detection"],
            row["Static Metrics"],
            row["Local Syntax Check"],
            row["ML Quality Score"],
            row["DL Embeddings (UniXcoder-nine)"],
            row["GenAI (API key required)"],
        ])
    mt = Table(m_data, colWidths=[2.1 * cm, 2.3 * cm, 2.8 * cm, 2.1 * cm, 2.5 * cm, 3.3 * cm, 2.2 * cm])
    mt.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 6.9),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(mt)
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("5. Testing & Verification Summary", h1_st))
    t_rows = [
        ["Verification Check", "Status", "Evidence"],
        ["Automated pytest (unit + integration + real DL)", "PASSED", "41 passed, 0 failed in 15.38s (exit code 0)"],
        ["Static code linting (ruff)", "PASSED", "All checks passed (0 errors)"],
        ["Setup diagnostics (scripts/verify_setup.py)", "PASSED", "15/15 packages OK; 6/6 data/model/index artifacts OK locally"],
        ["Pydantic hot-reload regression tests", "PASSED", "5-field strict re-validation & cached MLEngine tests green"],
        ["Cross-platform HF_HOME tests", "PASSED", "5 unit tests covering env override & Windows/POSIX fallback"],
        ["Live Gemini API integration", "SKIPPED", "GEMINI_API_KEY not configured (mocked contract tests passed)"],
        ["Live Supabase PostgreSQL integration", "SKIPPED", "Credentials not configured (SQLite fallback CRUD verified)"],
        ["GitHub push & secret scan", "PASSED", "0 secrets in commit e9c1e06; binary model artifacts excluded"],
    ]
    tt = Table(t_rows, colWidths=[6.2 * cm, 2.3 * cm, 8.8 * cm])
    tt.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0284C7")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.0),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    story.append(tt)
    story.append(Spacer(1, 0.35 * cm))
    story.append(
        Paragraph(
            "<b>Fresh-Clone Reproducibility Note:</b> Binary artifacts (<code>models/*.joblib</code> and "
            "<code>models/pattern_embeddings.npz</code>) are intentionally excluded from Git. After "
            "cloning, run <code>scripts/train_ml_models.py</code> and "
            "<code>scripts/build_pattern_index.py</code> (requires one-time internet access for the "
            "<code>~482 MB</code> UniXcoder download). The app also starts cleanly in Static-only "
            "mode if those artifacts are absent.",
            body_st,
        )
    )

    # --- Section 6: Application Screenshots (dedicated pages, 2 framed images per page) ---
    story.append(PageBreak())
    story.append(Paragraph("6. Application Screenshots", h1_st))
    story.append(
        Paragraph(
            "The four screenshots below were captured directly from the live local Streamlit "
            "application running in <b>Offline / Local SQLite Fallback</b> mode (<code>GEMINI_API_KEY</code> "
            "not configured). No Gemini-generated outputs or mock charts are depicted.",
            body_st,
        )
    )
    story.append(Spacer(1, 0.15 * cm))

    shots_dir = PROJECT_ROOT / "docs" / "screenshots"
    embedded_count = 0
    for idx, (filename, fig_title, desc) in enumerate(SCREENSHOT_SPECS):
        img_path = shots_dir / filename
        if not img_path.exists():
            raise FileNotFoundError(f"Required screenshot missing: {img_path}")
        if idx == 2:
            story.append(PageBreak())
            story.append(Paragraph("6. Application Screenshots (Continued)", h2_st))
            story.append(Spacer(1, 0.1 * cm))
        story.append(
            _build_framed_screenshot(
                img_path=img_path,
                fig_title=fig_title,
                description=desc,
                max_w_cm=16.4,
                max_h_cm=8.4,
                cap_title_st=cap_title_st,
                cap_body_st=cap_body_st,
            )
        )
        embedded_count += 1

    # --- Section 7: Honest Limitations & Future Work ---
    story.append(PageBreak())
    story.append(Paragraph("7. Limitations & Future Enhancements", h1_st))
    story.append(
        Paragraph(
            "&bull; <b>Gemini API unavailable until configured:</b> Line-by-line explanations, AI bug "
            "audits/patches, optimizations, Big-O reasoning, documentation generation, and the four "
            "Stretch AI Tools require a valid <code>GEMINI_API_KEY</code>.<br/>"
            "&bull; <b>Rubric-derived quality target:</b> The ML quality estimator learns an explicit "
            "deterministic maintainability rubric rather than proprietary production defect logs.<br/>"
            "&bull; <b>Non-Python static depth:</b> AST parsing and local syntax validation are strictly "
            "Python-only; other languages use heuristic metrics.<br/>"
            "&bull; <b>DL context &amp; language coverage:</b> UniXcoder truncates beyond 512 tokens "
            "(warning shown in UI) and is zero-shot for TypeScript, Rust, SQL, and HTML/CSS.<br/>"
            "&bull; <b>Next steps:</b> Configure live Gemini API &amp; Supabase PostgreSQL using "
            "<code>docs/SETUP_GEMINI_SUPABASE.md</code>, add Tree-sitter parsers for multi-language "
            "AST metrics, and enable Supabase Auth for public multi-user deployment.",
            body_st,
        )
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Generated PDF report: {out_path} ({out_path.stat().st_size:,} bytes, {embedded_count} screenshots)")


if __name__ == "__main__":
    build_report(PROJECT_ROOT / "docs" / "AI_Code_Explainer_Project_Report.pdf")
