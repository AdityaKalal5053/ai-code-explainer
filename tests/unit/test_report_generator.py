"""Unit tests for PDF, Markdown, and JSON report generation."""

import json

from src.report_generator import export_json, export_markdown, export_pdf
from src.schemas import AnalysisResult
from src.static_analysis import analyze_static
from src.utils import hash_code


def _build_sample() -> AnalysisResult:
    code = "def greet(name: str) -> str:\n    \"\"\"Return greeting.\"\"\"\n    return f'Hello, {name}'\n"
    return AnalysisResult(
        title="Python: greet",
        code_hash=hash_code(code),
        source_code=code,
        detected_language="Python",
        language_confidence=0.98,
        quality_score=87.4,
        risk_level="Low",
        learning_mode="beginner",
        static_metrics=analyze_static(code, "Python"),
        engines_run=["ml_language", "static_analysis", "ml_quality"],
    )


def test_export_json_roundtrip():
    raw = export_json(_build_sample())
    parsed = json.loads(raw.decode("utf-8"))
    assert parsed["detected_language"] == "Python"
    assert parsed["quality_score"] == 87.4


def test_export_markdown_contains_sections():
    md = export_markdown(_build_sample()).decode("utf-8")
    assert "# AI Code Explainer Report" in md
    assert "## Static / AST Metrics" in md
    assert "Offline Mode" in md


def test_export_pdf_produces_valid_pdf_bytes():
    pdf_bytes = export_pdf(_build_sample())
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000
