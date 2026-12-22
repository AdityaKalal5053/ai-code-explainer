"""LEGACY / QUALITY-ESTIMATOR TRAINER — train, benchmark, and serialize baseline scikit-learn models.

WARNING: DO NOT run this script to retrain the promoted production language classifier.
Running this script directly can overwrite ``models/language_classifier.joblib`` (replacing
the promoted E3 classifier) and ``models/ml_metrics.json`` with legacy baseline outputs
(0.8808 CV macro-F1 on 1,200 rows with 157 exact duplicate code strings).

Use instead:
  - Promoted E3 language classifier:
      ``python scripts/train_language_classifier_e3.py --backup-dir <new_external_backup_dir>``
  - This script (legacy reference / quality estimator only):
      1. Legacy baseline Language Classifier (10 languages) — dual char_wb + word TF-IDF.
      2. Code Quality Estimator (0-100 score) — numeric static/AST features against
         the documented engineering rubric target.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, MODELS_DIR  # noqa: E402

FEATURE_COLUMNS = [
    "sloc",
    "comment_ratio",
    "cyclomatic_complexity",
    "max_nesting_depth",
    "avg_line_length",
    "max_line_length",
    "long_line_ratio",
    "duplicate_line_ratio",
    "unique_token_ratio",
    "function_count",
    "loop_count",
    "smell_count",
    "bare_except_count",
    "mutable_default_count",
    "has_syntax_error",
]


def _build_tfidf() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "char_ngrams",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=2,
                    max_features=12000,
                    sublinear_tf=True,
                ),
            ),
            (
                "token_ngrams",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=r"[A-Za-z_][A-Za-z0-9_]*|==|!=|<=|>=|=>|->|::|:=|//|#include|</[A-Za-z]+|<[A-Za-z]+|@keyframes|@media|--[a-z-]+|\bstd::|\bprintf\b|\bmalloc\b|\bexport\b|\binterface\b|\breadonly\b",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=10000,
                    lowercase=False,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def train_language_classifier(df: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Training Model 1: Programming Language Classifier ===")
    X = df["code"].astype(str).values
    y = df["language"].astype(str).values
    groups = df["archetype_id"].astype(str).values
    classes = sorted(df["language"].unique().tolist())

    holdout_splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    train_idx, test_idx = next(holdout_splitter.split(X, y, groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    g_train = groups[train_idx]

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=2500, C=8.0, random_state=42),
        "CalibratedLinearSVC": CalibratedClassifierCV(
            LinearSVC(C=2.0, random_state=42), cv=3, method="sigmoid"
        ),
        "ComplementNB": ComplementNB(alpha=0.25),
    }

    sgkf = StratifiedGroupKFold(n_splits=5)
    cv_results: dict[str, dict[str, float]] = {}
    best_name = ""
    best_cv = -1.0

    for name, clf in candidates.items():
        pipe = Pipeline([("tfidf", _build_tfidf()), ("clf", clf)])
        scores = cross_val_score(
            pipe, X_train, y_train, groups=g_train, cv=sgkf, scoring="f1_macro", n_jobs=1
        )
        mean_f1 = float(np.mean(scores))
        std_f1 = float(np.std(scores))
        cv_results[name] = {"cv_macro_f1_mean": round(mean_f1, 4), "cv_macro_f1_std": round(std_f1, 4)}
        print(f"  {name:<22} 5-fold Group CV macro-F1 = {mean_f1:.4f} (+/- {std_f1:.4f})")
        if mean_f1 > best_cv:
            best_cv = mean_f1
            best_name = name

    best_pipeline = Pipeline([("tfidf", _build_tfidf()), ("clf", candidates[best_name])])
    best_pipeline.fit(X_train, y_train)
    y_pred = best_pipeline.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    report = classification_report(y_test, y_pred, labels=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()

    print(f"  Selected: {best_name}")
    print(f"  Hold-out Accuracy : {acc:.4f}  |  Macro-F1 : {macro_f1:.4f}")
    print(f"  Train rows: {len(train_idx)} | Test rows: {len(test_idx)} (archetype-grouped)")

    # Refit final artifact on full dataset for deployment inference
    final_pipeline = Pipeline([("tfidf", _build_tfidf()), ("clf", candidates[best_name])])
    final_pipeline.fit(X, y)
    final_classes = list(final_pipeline.classes_)

    bundle = {
        "model_name": f"TF-IDF + {best_name}",
        "pipeline": final_pipeline,
        "classes": final_classes,
    }
    metrics = {
        "selected_model": best_name,
        "classes": classes,
        "cv_comparison": cv_results,
        "split_method": "StratifiedGroupKFold (4-fold hold-out = 25%, grouped by archetype_id)",
        "train_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "total_samples": int(len(df)),
        "holdout_accuracy": round(acc, 4),
        "holdout_macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm,
        "classification_report": report,
    }
    return bundle, metrics


def train_quality_estimator(df: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== Training Model 2: Code Quality & Risk Estimator ===")
    X = df[FEATURE_COLUMNS].astype(float).values
    y = df["quality_score"].astype(float).values
    groups = df["archetype_id"].astype(str).values

    splitter = GroupKFold(n_splits=4)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    g_train = groups[train_idx]

    candidates = {
        "Ridge": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))]),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=1
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.06, random_state=42
        ),
    }

    gkf = GroupKFold(n_splits=5)
    cv_results: dict[str, dict[str, float]] = {}
    best_name = ""
    best_mae = float("inf")

    for name, reg in candidates.items():
        neg_mae = cross_val_score(
            reg, X_train, y_train, groups=g_train, cv=gkf, scoring="neg_mean_absolute_error", n_jobs=1
        )
        r2_cv = cross_val_score(reg, X_train, y_train, groups=g_train, cv=gkf, scoring="r2", n_jobs=1)
        mean_mae = float(-np.mean(neg_mae))
        mean_r2 = float(np.mean(r2_cv))
        cv_results[name] = {"cv_mae": round(mean_mae, 4), "cv_r2": round(mean_r2, 4)}
        print(f"  {name:<26} 5-fold Group CV MAE = {mean_mae:.3f}  |  R2 = {mean_r2:.4f}")
        if mean_mae < best_mae:
            best_mae = mean_mae
            best_name = name

    best_reg = candidates[best_name]
    best_reg.fit(X_train, y_train)
    y_pred = np.clip(best_reg.predict(X_test), 0.0, 100.0)

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(root_mean_squared_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    print(f"  Selected: {best_name}")
    print(f"  Hold-out MAE : {mae:.3f}  |  RMSE : {rmse:.3f}  |  R2 : {r2:.4f}")

    # Refit final model on full dataset
    final_reg = candidates[best_name]
    final_reg.fit(X, y)

    if hasattr(final_reg, "feature_importances_"):
        raw_imp = final_reg.feature_importances_
        imp_map = {
            col: round(float(val), 4) for col, val in zip(FEATURE_COLUMNS, raw_imp, strict=True)
        }
    elif isinstance(final_reg, Pipeline) and hasattr(final_reg.named_steps["reg"], "coef_"):
        coefs = np.abs(final_reg.named_steps["reg"].coef_)
        total = float(coefs.sum()) or 1.0
        imp_map = {
            col: round(float(val / total), 4)
            for col, val in zip(FEATURE_COLUMNS, coefs, strict=True)
        }
    else:
        imp_map = {}

    bundle = {
        "model_name": best_name,
        "model": final_reg,
        "feature_names": FEATURE_COLUMNS,
        "feature_importances": imp_map,
    }
    metrics = {
        "selected_model": best_name,
        "feature_names": FEATURE_COLUMNS,
        "cv_comparison": cv_results,
        "split_method": "GroupKFold (4-fold hold-out = 25%, grouped by archetype_id)",
        "train_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "total_samples": int(len(df)),
        "holdout_mae": round(mae, 4),
        "holdout_rmse": round(rmse, 4),
        "holdout_r2": round(r2, 4),
        "feature_importances": imp_map,
        "target_note": (
            "Quality targets are computed via the documented deterministic engineering rubric "
            "(Maintainability Index / complexity proxy, documentation ratio, nesting, smells). "
            "The ML regressor approximates and generalizes this rubric from structural features."
        ),
    }
    return bundle, metrics


def main() -> int:
    dataset_path = DATA_DIR / "code_dataset.csv"
    if not dataset_path.exists():
        print(f"ERROR: Dataset not found at {dataset_path}. Run scripts/build_dataset.py first.")
        return 1

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(dataset_path)
    print(f"Loaded dataset: {len(df)} rows across {df['language'].nunique()} languages.")

    lang_bundle, lang_metrics = train_language_classifier(df)
    qual_bundle, qual_metrics = train_quality_estimator(df)

    joblib.dump(lang_bundle, MODELS_DIR / "language_classifier.joblib", compress=3)
    joblib.dump(qual_bundle, MODELS_DIR / "quality_estimator.joblib", compress=3)

    all_metrics = {
        "trained_at": datetime.now(UTC).isoformat(),
        "dataset_path": "data/code_dataset.csv",
        "language_classifier": lang_metrics,
        "quality_estimator": qual_metrics,
    }
    (MODELS_DIR / "ml_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

    print("\nSaved artifacts:")
    print(f"  - {MODELS_DIR / 'language_classifier.joblib'}")
    print(f"  - {MODELS_DIR / 'quality_estimator.joblib'}")
    print(f"  - {MODELS_DIR / 'ml_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
