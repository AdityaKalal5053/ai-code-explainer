"""Unit tests for trained scikit-learn ML models."""

import math
from pathlib import Path

import pytest

from src.ml_engine import MLEngine, MLEngineError
from src.static_analysis import analyze_static


@pytest.fixture(scope="module")
def ml_engine() -> MLEngine:
    engine = MLEngine()
    engine.load()
    return engine


@pytest.mark.parametrize(
    ("expected_lang", "snippet"),
    [
        ("Python", "def square(nums):\n    return [x * x for x in nums if x > 0]\n"),
        ("JavaScript", "async function load(url) {\n  const r = await fetch(url);\n  return r.json();\n}\n"),
        ("Java", "public class Main {\n    public static void main(String[] args) {\n        System.out.println(\"Hi\");\n    }\n}\n"),
        ("SQL", "SELECT customer_id, SUM(amount) FROM orders WHERE status = 'paid' GROUP BY customer_id;"),
        ("Go", "package main\nfunc add(a int, b int) int {\n    return a + b\n}\n"),
        ("Rust", "pub fn double(x: i32) -> Option<i32> {\n    Some(x * 2)\n}\n"),
        ("HTML/CSS", "<div class='card'><h2>Title</h2><p>Hello world</p></div>"),
    ],
)
def test_language_prediction_accuracy(ml_engine: MLEngine, expected_lang: str, snippet: str):
    pred = ml_engine.predict_language(snippet, top_k=3)
    assert pred.predicted_language == expected_lang
    assert 0.0 <= pred.confidence <= 1.0
    total_prob = sum(p for _, p in pred.top_predictions)
    assert total_prob <= 1.001
    assert math.isfinite(pred.latency_ms)


def test_quality_prediction_bounds_and_ordering(ml_engine: MLEngine):
    clean = 'def add(a: int, b: int) -> int:\n    """Return sum."""\n    return a + b\n'
    broken = "def bad(x)\n    return x\n"
    q_clean = ml_engine.predict_quality(analyze_static(clean, "Python"))
    q_broken = ml_engine.predict_quality(analyze_static(broken, "Python"))
    assert 0.0 <= q_clean.score <= 100.0
    assert 0.0 <= q_broken.score <= 100.0
    assert q_clean.score > q_broken.score
    assert q_clean.risk_level in {"Low", "Moderate", "High"}
    assert len(q_clean.top_factors) > 0


def test_ml_engine_missing_artifacts_handled_cleanly(tmp_path: Path):
    engine = MLEngine(models_dir=tmp_path)
    assert engine.is_ready() is False
    with pytest.raises(MLEngineError, match="Language classifier not found"):
        engine.load()


def test_ml_engine_corrupt_artifact_raises_ml_engine_error(tmp_path: Path):
    (tmp_path / "language_classifier.joblib").write_bytes(b"not a valid joblib pickle")
    (tmp_path / "quality_estimator.joblib").write_bytes(b"not a valid joblib pickle")
    engine = MLEngine(models_dir=tmp_path)
    assert engine.is_ready() is True
    with pytest.raises(MLEngineError, match="Failed to load ML artifacts"):
        engine.load()


def test_language_prediction_contract_is_artifact_agnostic(ml_engine: MLEngine):
    """Contract regression checks valid for both 303f997 and future E3 artifacts."""
    from src.config import SUPPORTED_LANGUAGES
    from src.language_detection import LOW_CONFIDENCE_THRESHOLD, LOW_MARGIN_THRESHOLD

    canonical = set(SUPPORTED_LANGUAGES)
    for snippet in (
        "def add(a, b):\n    return a + b\n",
        "SELECT id FROM users WHERE active = 1;",
        "x = 1",
    ):
        pred = ml_engine.predict_language(snippet, top_k=3)
        assert pred.predicted_language in canonical
        assert 0.0 <= pred.confidence <= 1.0
        assert pred.confidence_margin is not None
        assert 0.0 <= pred.confidence_margin <= 1.0
        assert pred.model_name.strip() != ""
        assert math.isfinite(pred.latency_ms)
        # Tolerance accounts for 4-decimal rounding of display fields vs. unrounded check
        if pred.confidence < LOW_CONFIDENCE_THRESHOLD - 1e-3 or (
            pred.confidence_margin < LOW_MARGIN_THRESHOLD - 1e-3
        ):
            assert pred.low_confidence is True

