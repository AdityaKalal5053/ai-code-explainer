"""Machine Learning engine wrapping trained scikit-learn pipelines."""

from __future__ import annotations

import importlib
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np

from src.config import MODELS_DIR
from src.language_detection import LOW_CONFIDENCE_THRESHOLD, LOW_MARGIN_THRESHOLD
from src.static_analysis import compute_rubric_quality_score, static_metrics_to_ml_features
from src.utils import score_to_risk

if TYPE_CHECKING:
    from src.schemas import LanguagePrediction, QualityPrediction, StaticMetrics


class MLEngineError(RuntimeError):
    """Raised when serialized ML artifacts are missing or unreadable."""


class MLEngine:
    """Loads serialized scikit-learn language classifier and quality regressor."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self._lang_bundle: dict[str, Any] | None = None
        self._qual_bundle: dict[str, Any] | None = None
        self._metrics: dict[str, Any] | None = None

    @property
    def language_model_path(self) -> Path:
        return self.models_dir / "language_classifier.joblib"

    @property
    def quality_model_path(self) -> Path:
        return self.models_dir / "quality_estimator.joblib"

    @property
    def metrics_path(self) -> Path:
        return self.models_dir / "ml_metrics.json"

    def is_ready(self) -> bool:
        return self.language_model_path.exists() and self.quality_model_path.exists()

    def load(self) -> None:
        if not self.language_model_path.exists():
            raise MLEngineError(
                f"Language classifier not found at {self.language_model_path}. "
                "Run: python scripts/train_language_classifier_e3.py --backup-dir <new_external_backup_dir>"
            )
        if not self.quality_model_path.exists():
            raise MLEngineError(
                f"Quality estimator not found at {self.quality_model_path}. "
                "Legacy trainer scripts/train_ml_models.py builds the quality estimator and legacy baseline "
                "language classifier (WARNING: running it can overwrite the promoted E3 language_classifier.joblib "
                "and ml_metrics.json)."
            )
        try:
            self._lang_bundle = joblib.load(self.language_model_path)
            self._qual_bundle = joblib.load(self.quality_model_path)
        except Exception as exc:
            self._lang_bundle = None
            self._qual_bundle = None
            raise MLEngineError(
                f"Failed to load ML artifacts from {self.models_dir}: {exc}. "
                "Verify scikit-learn compatibility. To retrain the promoted E3 language classifier run: "
                "python scripts/train_language_classifier_e3.py --backup-dir <new_external_backup_dir> "
                "(scripts/train_ml_models.py is legacy/quality-estimator only and can overwrite E3 artifacts)."
            ) from exc
        if self.metrics_path.exists():
            self._metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))

    def _ensure_loaded(self) -> None:
        if self._lang_bundle is None or self._qual_bundle is None:
            self.load()

    def get_metrics(self) -> dict[str, Any]:
        if self._metrics is None and self.metrics_path.exists():
            self._metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        return self._metrics or {}

    def predict_language(self, code: str, top_k: int = 3) -> LanguagePrediction:
        self._ensure_loaded()
        assert self._lang_bundle is not None

        start = time.perf_counter()
        pipeline = self._lang_bundle["pipeline"]
        classes = list(self._lang_bundle["classes"])
        model_name = str(self._lang_bundle.get("model_name", "sklearn-classifier"))

        probs = pipeline.predict_proba([code])[0]
        order = np.argsort(probs)[::-1]
        top_preds = [(str(classes[idx]), round(float(probs[idx]), 4)) for idx in order[:top_k]]
        raw_best = float(probs[order[0]])
        raw_second = float(probs[order[1]]) if len(order) > 1 else 0.0
        raw_margin = max(0.0, raw_best - raw_second)
        is_low_conf = (raw_best < LOW_CONFIDENCE_THRESHOLD) or (raw_margin < LOW_MARGIN_THRESHOLD)

        best_lang = top_preds[0][0]
        best_conf = round(raw_best, 4)
        margin = round(raw_margin, 4)

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        schemas = importlib.import_module("src.schemas")
        return schemas.LanguagePrediction(
            predicted_language=best_lang,
            confidence=best_conf,
            confidence_margin=margin,
            top_predictions=top_preds,
            low_confidence=is_low_conf,
            resolved_language=best_lang,
            resolution_method="uncertain" if is_low_conf else "ml",
            model_name=model_name,
            latency_ms=latency_ms,
        )

    def predict_quality(self, metrics: StaticMetrics) -> QualityPrediction:
        self._ensure_loaded()
        assert self._qual_bundle is not None

        start = time.perf_counter()
        model = self._qual_bundle["model"]
        feature_order: list[str] = list(self._qual_bundle["feature_names"])
        model_name = str(self._qual_bundle.get("model_name", "sklearn-regressor"))
        importances: dict[str, float] = self._qual_bundle.get("feature_importances", {})

        feat_map = static_metrics_to_ml_features(metrics)
        vec = np.array([[feat_map.get(col, 0.0) for col in feature_order]], dtype=float)

        raw_pred = float(model.predict(vec)[0])
        # Deterministic safeguard for syntax errors on Python AST
        rubric_score = compute_rubric_quality_score(metrics)
        clamped = round(max(0.0, min(100.0, raw_pred)), 2)

        top_factors = [
            {
                "feature": fname,
                "value": round(feat_map.get(fname, 0.0), 4),
                "importance": round(float(imp), 4),
            }
            for fname, imp in sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:6]
        ]

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        schemas = importlib.import_module("src.schemas")
        return schemas.QualityPrediction(
            score=clamped,
            risk_level=score_to_risk(clamped),
            rubric_baseline_score=rubric_score,
            model_name=model_name,
            top_factors=top_factors,
            latency_ms=latency_ms,
        )
