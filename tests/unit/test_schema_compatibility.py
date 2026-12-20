"""Regression tests for Pydantic schema identity mismatch after Streamlit hot-reloads."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import src.schemas as schemas_mod
from src.ml_engine import MLEngine
from src.report_generator import export_json, export_markdown, export_pdf
from src.repository import SQLiteRepository
from src.static_analysis import analyze_static
from src.utils import hash_code


def test_reloaded_schema_models_revalidate_cleanly(tmp_path: Path):
    """Reproduces the exact 3-field AnalysisResult ValidationError from Streamlit reloads."""
    # Capture pre-reload schema instances (simulating @st.cache_resource engines)
    old_lang_pred = schemas_mod.LanguagePrediction(
        predicted_language="Python",
        confidence=0.935,
        top_predictions=[("Python", 0.935), ("Go", 0.04), ("JavaScript", 0.025)],
        low_confidence=False,
        model_name="TF-IDF + CalibratedLinearSVC",
        latency_ms=9.41,
    )
    old_qual_pred = schemas_mod.QualityPrediction(
        score=82.5,
        risk_level="Low",
        rubric_baseline_score=84.0,
        model_name="GradientBoostingRegressor",
        top_factors=[{"feature": "cyclomatic_complexity", "value": 2.0, "importance": 0.42}],
        latency_ms=0.76,
    )
    old_dl_insights = schemas_mod.DLInsights(
        model_name="microsoft/unixcoder-base-nine",
        embedding_dim=768,
        is_native_language=True,
        language_coverage_note="Python is natively covered.",
        token_count=42,
        is_truncated=False,
        top_matches=[
            schemas_mod.PatternMatch(
                pattern_id="ALG01",
                name="Binary Search (Iterative)",
                category="Searching",
                kind="algorithm",
                language="Python",
                similarity=0.935,
                description="O(log n) search",
                advice="Ensure input is sorted.",
            )
        ],
        concept_tags=[
            schemas_mod.ConceptTag(concept="Binary Search", score=0.45, description="sorted search")
        ],
        latency_ms=79.91,
    )

    # Simulate Streamlit hot-reloading src.schemas
    new_schemas = importlib.reload(schemas_mod)
    assert not isinstance(old_lang_pred, new_schemas.LanguagePrediction)
    assert not isinstance(old_qual_pred, new_schemas.QualityPrediction)
    assert not isinstance(old_dl_insights, new_schemas.DLInsights)

    code = "def add(a: int, b: int) -> int:\n    \"\"\"Sum.\"\"\"\n    return a + b\n"
    static_metrics = analyze_static(code, "Python")

    # Must validate and coerce strictly into the NEW schema class identities
    result = new_schemas.AnalysisResult(
        title="Python: add",
        code_hash=hash_code(code),
        source_code=code,
        detected_language="Python",
        language_confidence=old_lang_pred.confidence,
        quality_score=old_qual_pred.score,
        risk_level=old_qual_pred.risk_level,
        learning_mode="beginner",
        static_metrics=static_metrics,
        language_prediction=old_lang_pred,
        quality_prediction=old_qual_pred,
        dl_insights=old_dl_insights,
        engines_run=["ml_language", "static_analysis", "ml_quality", "dl_unixcoder"],
    )

    assert isinstance(result.language_prediction, new_schemas.LanguagePrediction)
    assert isinstance(result.quality_prediction, new_schemas.QualityPrediction)
    assert isinstance(result.dl_insights, new_schemas.DLInsights)
    assert result.language_prediction.confidence == 0.935
    assert result.quality_prediction.score == 82.5
    assert result.dl_insights.top_matches[0].name == "Binary Search (Iterative)"

    # Verify full downstream compatibility with SQLite repository & report exporters
    repo = SQLiteRepository(tmp_path / "compat.db")
    saved_id = repo.save_analysis(result)
    loaded = repo.get_analysis(saved_id)
    assert loaded is not None
    assert loaded["ml_details"]["language_prediction"]["predicted_language"] == "Python"
    assert loaded["dl_insights"]["top_matches"][0]["pattern_id"] == "ALG01"

    parsed_json = json.loads(export_json(result).decode("utf-8"))
    assert parsed_json["quality_prediction"]["score"] == 82.5
    assert "Binary Search (Iterative)" in export_markdown(result).decode("utf-8")
    assert export_pdf(result).startswith(b"%PDF")


def test_cached_ml_engine_returns_live_schema_classes_after_reload():
    """A cached MLEngine surviving a schemas reload must return live schema instances."""
    engine = MLEngine()
    engine.load()

    new_schemas = importlib.reload(schemas_mod)
    code = "def square(x: int) -> int:\n    return x * x\n"
    lang_pred = engine.predict_language(code)
    qual_pred = engine.predict_quality(analyze_static(code, "Python"))

    assert isinstance(lang_pred, new_schemas.LanguagePrediction)
    assert isinstance(qual_pred, new_schemas.QualityPrediction)


def test_invalid_nested_types_still_fail_validation():
    """Validation must NOT be suppressed for genuinely wrong types or bad models."""
    code = "def f(): return 1\n"
    static_metrics = analyze_static(code, "Python")

    with pytest.raises(ValidationError):
        schemas_mod.AnalysisResult(
            title="Bad lang pred",
            code_hash=hash_code(code),
            source_code=code,
            detected_language="Python",
            static_metrics=static_metrics,
            language_prediction=static_metrics,  # wrong model class
        )

    with pytest.raises(ValidationError):
        schemas_mod.AnalysisResult(
            title="Bad types",
            code_hash=hash_code(code),
            source_code=code,
            detected_language="Python",
            static_metrics=static_metrics,
            quality_prediction="not-a-model",
            dl_insights=12345,
        )
