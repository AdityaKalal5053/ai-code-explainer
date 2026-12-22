"""Regression tests for Phase 1 deterministic language safeguard and uncertainty handling."""

from __future__ import annotations

import base64
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from src.config import SUPPORTED_LANGUAGES
from src.dl_engine import DLEngine
from src.language_detection import detect_strong_python_syntax, resolve_language_prediction
from src.ml_engine import MLEngine
from src.orchestrator import AnalysisOrchestrator
from src.report_generator import _format_language_summary, export_markdown, export_pdf
from src.repository import SQLiteRepository
from src.schemas import AnalysisResult, LanguagePrediction, StaticMetrics
from src.utils import hash_code


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Decompress ReportLab content streams (ASCII85 + FlateDecode) for test assertions."""
    chunks: list[str] = []
    for match in re.finditer(rb"stream[\r\n]+(.*?)endstream", pdf_bytes, re.DOTALL):
        raw = match.group(1).strip()
        decoded = raw
        if decoded.endswith(b"~>"):
            try:
                decoded = base64.a85decode(decoded, adobe=True)
            except Exception:
                pass
        try:
            chunks.append(zlib.decompress(decoded).decode("latin-1", errors="ignore"))
        except zlib.error:
            chunks.append(decoded.decode("latin-1", errors="ignore"))
    return "\n".join(chunks)


@pytest.fixture(scope="module")
def orchestrator() -> AnalysisOrchestrator:
    ml = MLEngine()
    ml.load()
    # Cloud-Lite configuration: no DL runtime required
    dl = DLEngine(runtime_enabled=False)
    return AnalysisOrchestrator(ml_engine=ml, dl_engine=dl, genai_engine=None)


def test_exact_reported_python_add_numbers_resolves_to_python(orchestrator: AnalysisOrchestrator):
    code = (
        "def add_numbers(a, b):\n"
        "    result = a + b\n"
        "    return result\n\n"
        "print(add_numbers(10, 20))\n"
    )
    result = orchestrator.run(code, language_override="Auto-detect (ML)", run_dl=False)

    assert result.detected_language == "Python"
    assert result.static_metrics.analysis_depth == "full_ast"
    assert result.static_metrics.syntax_valid is True
    assert result.language_resolution_method == "ml"
    assert "Python" in result.language_resolution_note

    # Original ML prediction and confidence must remain transparently preserved
    assert result.language_prediction is not None
    assert result.language_prediction.predicted_language == "Python"
    assert result.language_prediction.low_confidence is False
    assert result.language_prediction.resolved_language == "Python"
    assert result.language_prediction.resolution_method == "ml"
    assert result.language_confidence == result.language_prediction.confidence


@pytest.mark.parametrize(
    "snippet",
    [
        "def add_numbers(a, b):\n    result = a + b\n    return result\n",
        "def get_string(text):\n    value = text.strip()\n    return value\n",
        "def select_items(items):\n    return [item for item in items if item]\n",
        "def handle_class(obj):\n    return obj\n",
    ],
)
def test_python_identifier_collisions_resolve_to_python(
    orchestrator: AnalysisOrchestrator,
    snippet: str,
):
    result = orchestrator.run(snippet, language_override="Auto-detect (ML)", run_dl=False)
    assert result.detected_language == "Python"
    assert result.static_metrics.analysis_depth == "full_ast"
    assert result.static_metrics.syntax_valid is True


@pytest.mark.parametrize(
    "snippet",
    [
        "def add(a, b): return a + b",
        "for i in range(10): print(i)",
        'print("Hello, world!")',
    ],
)
def test_short_python_snippets_resolve_to_python(
    orchestrator: AnalysisOrchestrator,
    snippet: str,
):
    result = orchestrator.run(snippet, language_override="Auto-detect (ML)", run_dl=False)
    assert result.detected_language == "Python"
    assert result.static_metrics.analysis_depth == "full_ast"
    assert result.static_metrics.syntax_valid is True


@pytest.mark.parametrize(
    ("expected_lang", "snippet"),
    [
        ("JavaScript", "function greet(name) {\n  return `Hello, ${name}`;\n}\n"),
        ("TypeScript", "function add(a: number, b: number): number {\n  return a + b;\n}\n"),
        ("SQL", "SELECT * FROM users;"),
    ],
)
def test_other_languages_are_not_overridden_to_python(
    orchestrator: AnalysisOrchestrator,
    expected_lang: str,
    snippet: str,
):
    assert detect_strong_python_syntax(snippet) == ()
    result = orchestrator.run(snippet, language_override="Auto-detect (ML)", run_dl=False)
    assert result.detected_language == expected_lang
    assert result.language_resolution_method == "ml"


@pytest.mark.parametrize("snippet", ["x = 1", "result = a + b"])
def test_ambiguous_snippets_remain_uncertain(
    orchestrator: AnalysisOrchestrator,
    snippet: str,
):
    # Bare ast.parse() success must never count as Python-specific syntax evidence
    assert detect_strong_python_syntax(snippet) == ()

    result = orchestrator.run(snippet, language_override="Auto-detect (ML)", run_dl=False)
    assert result.language_prediction is not None
    assert result.language_prediction.low_confidence is True
    assert result.language_resolution_method == "uncertain"
    assert any("uncertain" in w.lower() for w in result.warnings)


def test_python_specific_syntax_cues_and_negative_guards():
    assert "from ... import statement" in detect_strong_python_syntax("from pathlib import Path\n")
    assert "elif branch" in detect_strong_python_syntax("if x > 0:\n    y = 1\nelif x < 0:\n    y = -1\n")
    assert "except exception handler" in detect_strong_python_syntax("try:\n    f()\nexcept ValueError:\n    pass\n")

    # Identifiers alone or semicolon-terminated print must NOT trigger Python refinement
    assert detect_strong_python_syntax("number = string") == ()
    assert detect_strong_python_syntax("select = result") == ()
    assert detect_strong_python_syntax('print("Hello, world!");') == ()
    assert detect_strong_python_syntax("function foo() { return 1; }") == ()


def test_narrow_margin_marks_prediction_uncertain():
    pred = LanguagePrediction(
        predicted_language="C",
        confidence=0.62,
        confidence_margin=0.05,
        top_predictions=[("C", 0.62), ("Python", 0.57)],
        low_confidence=False,
        model_name="test",
    )
    resolution = resolve_language_prediction("result = a + b", pred)
    assert resolution.method == "uncertain"
    assert resolution.is_uncertain is True


def test_manual_selection_preserved_and_never_overridden(orchestrator: AnalysisOrchestrator):
    py_code = "def add(a, b):\n    return a + b\n"
    res_py = orchestrator.run(py_code, language_override="Python", run_dl=False)
    assert res_py.detected_language == "Python"
    assert res_py.language_confidence is None
    assert res_py.language_resolution_method == "manual"
    assert res_py.static_metrics.analysis_depth == "full_ast"
    assert res_py.static_metrics.syntax_valid is True

    # Manual non-Python selection must NOT be overridden even on valid Python code
    res_js = orchestrator.run(py_code, language_override="JavaScript", run_dl=False)
    assert res_js.detected_language == "JavaScript"
    assert res_js.language_confidence is None
    assert res_js.language_resolution_method == "manual"
    assert res_js.static_metrics.analysis_depth == "heuristic"
    # Manual metadata must match cleanly on lang_pred while preserving raw ML prediction/probs
    assert res_js.language_prediction is not None
    assert res_js.language_prediction.predicted_language == "Python"
    assert res_js.language_prediction.confidence > 0.0
    assert len(res_js.language_prediction.top_predictions) >= 1
    assert res_js.language_prediction.resolved_language == "JavaScript"
    assert res_js.language_prediction.resolution_method == "manual"
    assert "original ML prediction preserved" in res_js.language_resolution_note


@pytest.mark.parametrize(
    ("mock_ml_lang", "snippet"),
    [
        ("JavaScript", 'def show():\n    return """\nfunction foo() {}\n"""\n'),
        ("SQL", 'def query():\n    sql = """\nSELECT * FROM users\n"""\n    return sql\n'),
        ("HTML/CSS", 'def render_html():\n    return """\n<div class="card">Hi</div>\n"""\n'),
    ],
)
def test_python_triple_quoted_embedded_languages_not_rejected(
    orchestrator: AnalysisOrchestrator,
    mock_ml_lang: str,
    snippet: str,
):
    cues = detect_strong_python_syntax(snippet)
    assert "def function definition" in cues
    assert "indented Python block" in cues

    # When ML is uncertain, the safeguard MUST refine all 3 embedded-string cases to Python
    uncertain_pred = LanguagePrediction(
        predicted_language=mock_ml_lang,
        confidence=0.45,
        confidence_margin=0.10,
        top_predictions=[(mock_ml_lang, 0.45), ("Python", 0.35)],
        low_confidence=True,
        model_name="test-mock",
    )
    resolution = resolve_language_prediction(snippet, uncertain_pred)
    assert resolution.resolved_language == "Python"
    assert resolution.method == "deterministic_refinement"

    # End-to-end check on the embedded JS case (where current ML model is uncertain at ~44%)
    if mock_ml_lang == "JavaScript":
        result = orchestrator.run(snippet, language_override="Auto-detect (ML)", run_dl=False)
        assert result.detected_language == "Python"
        assert result.static_metrics.analysis_depth == "full_ast"
        assert result.static_metrics.syntax_valid is True


@pytest.mark.parametrize(
    ("expected_lang", "snippet"),
    [
        ("C", "#include <stdio.h>\nint main() {\n    printf(\"hi\");\n    return 0;\n}\n"),
        ("C++", "#include <iostream>\nint main() {\n    std::cout << \"hi\";\n    return 0;\n}\n"),
        (
            "Java",
            "public class Main {\n    public static void main(String[] args) {\n"
            "        System.out.println(\"Hi\");\n    }\n}\n",
        ),
        ("Go", "package main\nfunc add(a int, b int) int {\n    return a + b\n}\n"),
        ("Rust", "pub fn double(x: i32) -> Option<i32> {\n    Some(x * 2)\n}\n"),
        ("HTML/CSS", "<div class='card'><h2>Title</h2><p>Hello world</p></div>"),
    ],
)
def test_additional_languages_not_refined_to_python(
    orchestrator: AnalysisOrchestrator,
    expected_lang: str,
    snippet: str,
):
    assert detect_strong_python_syntax(snippet) == ()
    result = orchestrator.run(snippet, language_override="Auto-detect (ML)", run_dl=False)
    assert result.detected_language == expected_lang
    assert result.language_resolution_method != "deterministic_refinement"


def test_print_semicolon_and_inline_comment_handling():
    assert detect_strong_python_syntax('print("hi");') == ()
    assert detect_strong_python_syntax('print("hi"); # inline comment') == ()
    assert detect_strong_python_syntax('print("hi") ;  # spaced semicolon + comment') == ()
    assert detect_strong_python_syntax('#include <stdio.h>\nprint("hi")') == ()

    # Valid Python print with inline comment or semicolon INSIDE string stays detected
    assert "print() call" in detect_strong_python_syntax('print("hi")  # output')
    assert "print() call" in detect_strong_python_syntax('print("hi; ok")')


def test_unrounded_threshold_and_margin_comparisons(monkeypatch):
    engine = MLEngine()
    classes = ["Python", "TypeScript", "C"]

    class _BoundaryPipeline:
        def predict_proba(self, texts):
            # 0.59996 rounds to 0.6000, but MUST still be flagged low_confidence!
            return np.array([[0.59996, 0.25004, 0.15]])

    engine._lang_bundle = {
        "pipeline": _BoundaryPipeline(),
        "classes": classes,
        "model_name": "boundary-mock",
    }
    engine._qual_bundle = {"model": None}

    pred = engine.predict_language("def f(): pass", top_k=1)
    assert pred.confidence == 0.6  # rounded for display/storage
    assert pred.low_confidence is True  # unrounded 0.59996 < 0.60

    class _NarrowMarginPipeline:
        def predict_proba(self, texts):
            # raw margin = 0.14996 (rounds to 0.1500), MUST still be flagged low_confidence!
            return np.array([[0.57498, 0.42502, 0.0]])

    engine._lang_bundle["pipeline"] = _NarrowMarginPipeline()
    pred2 = engine.predict_language("def f(): pass", top_k=1)
    assert pred2.confidence_margin == 0.15
    assert pred2.low_confidence is True


def test_old_schema_dicts_without_new_fields_load_cleanly():
    old_lp = {
        "predicted_language": "Python",
        "confidence": 0.9,
        "top_predictions": [["Python", 0.9]],
        "low_confidence": False,
        "model_name": "legacy-model",
        "latency_ms": 1.2,
    }
    lp_obj = LanguagePrediction.model_validate(old_lp)
    assert lp_obj.resolution_method == "ml"
    assert lp_obj.resolved_language is None
    assert lp_obj.confidence_margin is None
    assert lp_obj.resolution_note == ""

    old_ar = {
        "title": "Legacy analysis",
        "code_hash": hash_code("x = 1"),
        "source_code": "x = 1",
        "detected_language": "Python",
        "language_confidence": 0.9,
        "static_metrics": StaticMetrics(language_used="Python").model_dump(),
        "language_prediction": old_lp,
    }
    ar_obj = AnalysisResult.model_validate(old_ar)
    assert ar_obj.language_resolution_method == "ml"
    assert ar_obj.language_resolution_note == ""


def test_exports_distinguish_all_resolution_modes(orchestrator: AnalysisOrchestrator):
    sample_py = (
        "def add_numbers(a, b):\n    result = a + b\n    return result\n\nprint(add_numbers(10, 20))\n"
    )

    # 0. Direct ML prediction (promoted E3 model predicts Python directly)
    ml_direct = orchestrator.run(sample_py, language_override="Auto-detect (ML)", run_dl=False)
    md_ml = export_markdown(ml_direct).decode("utf-8")
    pdf_ml_txt = _extract_pdf_text(export_pdf(ml_direct))
    assert ml_direct.language_resolution_method == "ml"
    assert "ML Classifier" in md_ml
    assert "Deterministic Refinement" not in md_ml
    assert r"\(ML\)" in pdf_ml_txt

    # 1. Deterministic refinement (controlled low-confidence stub exercising real orchestrator/Phase 1)
    class _LowConfStubMLEngine:
        def __init__(self, real_ml: MLEngine | None) -> None:
            self._real_ml = real_ml

        def is_ready(self) -> bool:
            return True

        def predict_language(self, code: str, top_k: int = 3) -> LanguagePrediction:
            return LanguagePrediction(
                predicted_language="TypeScript",
                confidence=0.49,
                confidence_margin=0.05,
                top_predictions=[("TypeScript", 0.49), ("Python", 0.44)],
                low_confidence=True,
                model_name="stub-low-conf",
            )

        def predict_quality(self, metrics: StaticMetrics):
            assert self._real_ml is not None
            return self._real_ml.predict_quality(metrics)

    stub_orch = AnalysisOrchestrator(
        ml_engine=_LowConfStubMLEngine(orchestrator.ml_engine),  # type: ignore[arg-type]
        dl_engine=None,
        genai_engine=None,
    )
    refined = stub_orch.run(sample_py, language_override="Auto-detect (ML)", run_dl=False)
    md_ref = export_markdown(refined).decode("utf-8")
    pdf_ref_txt = _extract_pdf_text(export_pdf(refined))
    assert refined.detected_language == "Python"
    assert refined.language_resolution_method == "deterministic_refinement"
    assert "Deterministic Refinement" in md_ref
    assert "TypeScript" in md_ref
    assert "AST refined" in md_ref
    assert "Deterministic Refinement" in pdf_ref_txt
    assert "Refined" in pdf_ref_txt

    # 2. Uncertain
    uncertain = orchestrator.run("result = a + b", language_override="Auto-detect (ML)", run_dl=False)
    md_unc = export_markdown(uncertain).decode("utf-8")
    pdf_unc_txt = _extract_pdf_text(export_pdf(uncertain))
    assert "Uncertain ML" in md_unc
    assert "Uncertain" in pdf_unc_txt

    # 3. Manual (must NEVER claim ML prediction as the selection method)
    manual = orchestrator.run(
        "def add(a, b):\n    return a + b\n",
        language_override="JavaScript",
        run_dl=False,
    )
    md_man = export_markdown(manual).decode("utf-8")
    pdf_man_txt = _extract_pdf_text(export_pdf(manual))
    assert "Manual Selection" in md_man
    assert "ML Classifier" not in md_man
    assert "Manual" in pdf_man_txt

    # 4. Fallback (must NEVER display Manual Selection)
    fallback_orch = AnalysisOrchestrator(ml_engine=None, dl_engine=None, genai_engine=None)
    fallback = fallback_orch.run("def add(a, b):\n    return a + b\n", run_dl=False)
    method_label, pdf_conf_cell, _ = _format_language_summary(fallback)
    assert method_label == "Fallback (ML unavailable)"
    assert pdf_conf_cell == "Fallback"
    md_fb = export_markdown(fallback).decode("utf-8")
    pdf_fb_txt = _extract_pdf_text(export_pdf(fallback))
    assert "Fallback" in md_fb
    assert "Manual" not in md_fb
    assert "Fallback" in pdf_fb_txt
    assert "Manual" not in pdf_fb_txt


def test_all_ten_supported_languages_and_history_roundtrip(
    orchestrator: AnalysisOrchestrator,
    tmp_path: Path,
):
    assert set(SUPPORTED_LANGUAGES) == {
        "Python",
        "JavaScript",
        "TypeScript",
        "Java",
        "C++",
        "C",
        "Go",
        "Rust",
        "SQL",
        "HTML/CSS",
    }

    code = (
        "def add_numbers(a, b):\n"
        "    result = a + b\n"
        "    return result\n\n"
        "print(add_numbers(10, 20))\n"
    )
    result = orchestrator.run(code, language_override="Auto-detect (ML)", run_dl=False)
    repo = SQLiteRepository(tmp_path / "phase1.db")
    saved_id = repo.save_analysis(result)
    loaded = repo.get_analysis(saved_id)
    assert loaded is not None
    assert loaded["detected_language"] == "Python"
    lp = loaded["ml_details"]["language_prediction"]
    assert lp["predicted_language"] == "Python"
    assert lp["resolved_language"] == "Python"
    assert lp["resolution_method"] == "ml"
