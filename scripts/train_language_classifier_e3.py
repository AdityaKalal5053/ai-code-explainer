"""Dedicated language-only trainer & atomic promoter for E3 + CalibratedLinearSVC.

Stage 2B-4B Checkpoint 1: IMPLEMENTATION ONLY — DO NOT EXECUTE WITHOUT
SEPARATE CHECKPOINT 2 APPROVAL.

Mandatory safeguards:
- Imports ``src.language_features`` so pickled artifacts reference
  ``src.language_features.RegexSyntaxTransformer`` (importable locally & on Cloud-Lite).
- Does NOT import ``src.config``, ``dotenv``, or read ``.env`` / ``os.environ``.
- NEVER reads, writes, or references the frozen OOD benchmark.
- NEVER modifies ``models/quality_estimator.joblib`` or its section of ``ml_metrics.json``;
  asserts pre/post SHA-256 identity of ``models/quality_estimator.joblib``.
- Requires an explicit ``--backup-dir`` outside the target files, copies existing
  ``language_classifier.joblib`` and ``ml_metrics.json``, and verifies SHA-256 equality
  between originals and backups BEFORE any replacement occurs.
- Writes new files via temporary files + atomic ``os.replace()``.
- Performs NO automatic rollback and NO ``git checkout``; on any post-write error,
  prints exact backup location and hashes and stops for manual rollback approval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.language_features import (  # noqa: E402
    E3_FEATURE_PIPELINE_VERSION,
    build_e3_feature_pipeline,
)

assert "src.config" not in sys.modules, "Forbidden transitive import: src.config"
assert "dotenv" not in sys.modules, "Forbidden transitive import: dotenv"

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
NEW_DATASET_CSV = DATA_DIR / "language_detection_samples.csv"
LEGACY_DATASET_CSV = DATA_DIR / "code_dataset.csv"
LANG_MODEL_PATH = MODELS_DIR / "language_classifier.joblib"
QUAL_MODEL_PATH = MODELS_DIR / "quality_estimator.joblib"
METRICS_JSON_PATH = MODELS_DIR / "ml_metrics.json"

SUPPORTED_LANGUAGES: tuple[str, ...] = (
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
)

ARTIFACT_SCHEMA_VERSION = "language_classifier_v2"
MODEL_DISPLAY_NAME = "E3 + CalibratedLinearSVC"
RANDOM_SEED = 42
EXPECTED_NEW_ROWS = 300
EXPECTED_LEGACY_CLEAN_ROWS = 120
EXPECTED_TOTAL_ROWS = 420
EXPECTED_ROWS_PER_CLASS = 42

# Recorded verified Stage 2B-3B Track B & Stage 2B-4A metrics (read-only audit references)
VERIFIED_STAGE2B3B_TRACK_B_SUMMARY: dict[str, Any] = {
    "cv_protocol": "3x5-fold StratifiedGroupKFold (same-language clusters, seeds 42/123/2026)",
    "combined_macro_f1_mean": 0.9415,
    "combined_macro_f1_std": 0.0280,
    "new_300_slice_macro_f1": 0.9216,
    "legacy_clean_120_slice_macro_f1": 0.9917,
    "combined_logloss": 0.3909,
    "combined_brier": 0.1467,
    "combined_min_precision": 0.86,
    "combined_min_recall": 0.89,
    "report_path": "docs/PHASE2_STAGE2B3B_REPORT.md",
}

VERIFIED_STAGE2B4A_OOD_SUMMARY: dict[str, Any] = {
    "total_cases": 49,
    "labeled_cases": 45,
    "ambiguous_cases": 4,
    "raw_accuracy": 0.9556,
    "raw_macro_f1": 0.9519,
    "raw_logloss_unrounded": 0.2837,
    "raw_brier_unrounded": 0.0919,
    "phase1_refined_accuracy": 0.9778,
    "phase1_refined_macro_f1": 0.9689,
    "ambiguous_marked_uncertain": 4,
    "clean_e2e_latency_p95_ms": 8.820,
    "gates_passed": "12/12",
    "report_path": "docs/PHASE2_STAGE2B4A_OOD_REPORT.md",
}

# Verified verbatim from docs/PHASE2_STAGE2B4A_OOD_REPORT.md (raw ML, 45 labeled cases).
# Row/column order explicitly follows SUPPORTED_LANGUAGES — distinct from sklearn pipe.classes_.
VERIFIED_STAGE2B4A_CM_CLASSES: list[str] = list(SUPPORTED_LANGUAGES)
VERIFIED_STAGE2B4A_RAW_CONFUSION_MATRIX: list[list[int]] = [
    [13, 0, 0, 1, 0, 0, 0, 0, 0, 0],  # Python (14)
    [0, 5, 0, 0, 0, 0, 0, 0, 0, 0],   # JavaScript (5)
    [0, 0, 4, 0, 0, 0, 0, 0, 0, 0],   # TypeScript (4)
    [0, 0, 0, 2, 0, 1, 0, 0, 0, 0],   # Java (3)
    [0, 0, 0, 0, 3, 0, 0, 0, 0, 0],   # C++ (3)
    [0, 0, 0, 0, 0, 4, 0, 0, 0, 0],   # C (4)
    [0, 0, 0, 0, 0, 0, 3, 0, 0, 0],   # Go (3)
    [0, 0, 0, 0, 0, 0, 0, 3, 0, 0],   # Rust (3)
    [0, 0, 0, 0, 0, 0, 0, 0, 3, 0],   # SQL (3)
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 3],   # HTML/CSS (3)
]
VERIFIED_STAGE2B4A_RAW_CLASSIFICATION_REPORT: dict[str, dict[str, float]] = {
    "Python": {"precision": 1.0, "recall": 0.9286, "f1-score": 0.963, "support": 14.0},
    "JavaScript": {"precision": 1.0, "recall": 1.0, "f1-score": 1.0, "support": 5.0},
    "TypeScript": {"precision": 1.0, "recall": 1.0, "f1-score": 1.0, "support": 4.0},
    "Java": {"precision": 0.6667, "recall": 0.6667, "f1-score": 0.6667, "support": 3.0},
    "C++": {"precision": 1.0, "recall": 1.0, "f1-score": 1.0, "support": 3.0},
    "C": {"precision": 0.8, "recall": 1.0, "f1-score": 0.8889, "support": 4.0},
    "Go": {"precision": 1.0, "recall": 1.0, "f1-score": 1.0, "support": 3.0},
    "Rust": {"precision": 1.0, "recall": 1.0, "f1-score": 1.0, "support": 3.0},
    "SQL": {"precision": 1.0, "recall": 1.0, "f1-score": 1.0, "support": 3.0},
    "HTML/CSS": {"precision": 1.0, "recall": 1.0, "f1-score": 1.0, "support": 3.0},
}


def _assert_stage2b4a_metrics_consistency() -> None:
    """Fail-closed internal verification of embedded Stage 2B-4A raw ML metrics."""
    n = len(VERIFIED_STAGE2B4A_CM_CLASSES)
    cm = VERIFIED_STAGE2B4A_RAW_CONFUSION_MATRIX
    rep = VERIFIED_STAGE2B4A_RAW_CLASSIFICATION_REPORT
    if len(cm) != n or any(len(row) != n for row in cm):
        raise AssertionError("Confusion matrix shape must be 10x10.")

    total = sum(sum(row) for row in cm)
    diag = sum(cm[i][i] for i in range(n))
    if total != 45 or diag != 43:
        raise AssertionError(f"Expected matrix total=45 diag=43, got total={total} diag={diag}.")

    f1_values: list[float] = []
    for i, cls in enumerate(VERIFIED_STAGE2B4A_CM_CLASSES):
        row_sum = sum(cm[i])
        col_sum = sum(cm[r][i] for r in range(n))
        tp = cm[i][i]
        prec = tp / col_sum if col_sum else 0.0
        rec = tp / row_sum if row_sum else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1_values.append(f1)

        entry = rep[cls]
        if int(entry["support"]) != row_sum:
            raise AssertionError(f"{cls} support mismatch: {entry['support']} vs row_sum={row_sum}")
        if abs(entry["precision"] - prec) > 1e-4:
            raise AssertionError(f"{cls} precision mismatch: {entry['precision']} vs {prec:.6f}")
        if abs(entry["recall"] - rec) > 1e-4:
            raise AssertionError(f"{cls} recall mismatch: {entry['recall']} vs {rec:.6f}")
        if abs(entry["f1-score"] - f1) > 1e-4:
            raise AssertionError(f"{cls} f1 mismatch: {entry['f1-score']} vs {f1:.6f}")

    acc = diag / total
    macro_f1 = sum(f1_values) / n
    if abs(acc - VERIFIED_STAGE2B4A_OOD_SUMMARY["raw_accuracy"]) > 1e-4:
        raise AssertionError(f"Accuracy mismatch: {acc:.6f} vs {VERIFIED_STAGE2B4A_OOD_SUMMARY['raw_accuracy']}")
    if abs(macro_f1 - VERIFIED_STAGE2B4A_OOD_SUMMARY["raw_macro_f1"]) > 1e-4:
        raise AssertionError(
            f"Macro-F1 mismatch: {macro_f1:.6f} vs {VERIFIED_STAGE2B4A_OOD_SUMMARY['raw_macro_f1']}"
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_combined_420_with_provenance() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load exact ``combined_420`` dataset and build full SHA-256 provenance metadata."""
    new_sha = sha256_file(NEW_DATASET_CSV)
    leg_sha = sha256_file(LEGACY_DATASET_CSV)

    new_df = pd.read_csv(NEW_DATASET_CSV)
    new_df["source_slice"] = "new_300"
    if len(new_df) != EXPECTED_NEW_ROWS or new_df["archetype_id"].nunique() != EXPECTED_NEW_ROWS:
        raise ValueError(
            f"Unexpected new_300 shape: rows={len(new_df)}, "
            f"unique_archetypes={new_df['archetype_id'].nunique()}"
        )

    legacy_full = pd.read_csv(LEGACY_DATASET_CSV)
    legacy_clean = legacy_full[legacy_full["variant"] == "clean"][
        ["sample_id", "archetype_id", "language", "code"]
    ].copy()
    legacy_clean["length_tier"] = "legacy_clean"
    legacy_clean["source_slice"] = "legacy_clean_120"
    if (
        len(legacy_clean) != EXPECTED_LEGACY_CLEAN_ROWS
        or legacy_clean["archetype_id"].nunique() != EXPECTED_LEGACY_CLEAN_ROWS
    ):
        raise ValueError(
            f"Unexpected legacy_clean_120 shape: rows={len(legacy_clean)}, "
            f"unique_archetypes={legacy_clean['archetype_id'].nunique()}"
        )
    legacy_clean["archetype_id"] = "leg_" + legacy_clean["archetype_id"].astype(str)

    combined = pd.concat(
        [
            new_df[["archetype_id", "language", "length_tier", "source_slice", "code"]],
            legacy_clean[["archetype_id", "language", "length_tier", "source_slice", "code"]],
        ],
        ignore_index=True,
    )
    if len(combined) != EXPECTED_TOTAL_ROWS:
        raise ValueError(f"Expected {EXPECTED_TOTAL_ROWS} combined rows, got {len(combined)}")

    class_counts = dict(sorted(Counter(combined["language"].astype(str).tolist()).items()))
    if set(class_counts.keys()) != set(SUPPORTED_LANGUAGES):
        raise ValueError(f"Canonical class mismatch: {sorted(class_counts.keys())}")
    if any(cnt != EXPECTED_ROWS_PER_CLASS for cnt in class_counts.values()):
        raise ValueError(f"Unexpected per-class counts (expected {EXPECTED_ROWS_PER_CLASS}): {class_counts}")

    provenance: dict[str, Any] = {
        "source_files": [
            {
                "path": "data/language_detection_samples.csv",
                "sha256": new_sha,
                "rows_selected": int(len(new_df)),
                "selection": "all rows (new_300)",
            },
            {
                "path": "data/code_dataset.csv",
                "sha256": leg_sha,
                "rows_selected": int(len(legacy_clean)),
                "selection": "variant == 'clean' only (legacy_clean_120)",
            },
        ],
        "total_rows": int(len(combined)),
        "class_distribution": class_counts,
        "random_seed": RANDOM_SEED,
        "feature_pipeline_version": E3_FEATURE_PIPELINE_VERSION,
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "runtime_versions": {
            "python": sys.version,
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "joblib": joblib.__version__,
        },
    }
    return combined, provenance


def create_verified_backup(backup_dir: Path) -> dict[str, str]:
    """Copy existing language classifier & metrics to a fresh, empty backup dir outside models/."""
    resolved_backup = backup_dir.resolve()
    resolved_models = MODELS_DIR.resolve()
    if resolved_backup == resolved_models or resolved_models in resolved_backup.parents:
        raise ValueError("--backup-dir must be outside models/.")
    if resolved_backup.exists():
        if not resolved_backup.is_dir():
            raise ValueError(f"--backup-dir exists and is not a directory: {resolved_backup}")
        if any(resolved_backup.iterdir()):
            raise FileExistsError(
                f"--backup-dir must be fresh and empty; refusing to overwrite: {resolved_backup}"
            )
    else:
        resolved_backup.mkdir(parents=True, exist_ok=False)

    backup_hashes: dict[str, str] = {}
    for src_path in (LANG_MODEL_PATH, METRICS_JSON_PATH):
        if not src_path.exists():
            raise FileNotFoundError(f"Required existing artifact missing for backup: {src_path}")
        src_sha = sha256_file(src_path)
        dst_path = resolved_backup / src_path.name
        if dst_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing backup file: {dst_path}")
        shutil.copy2(src_path, dst_path)
        dst_sha = sha256_file(dst_path)
        if dst_sha != src_sha:
            raise RuntimeError(
                f"Backup verification FAILED for {src_path.name}: src={src_sha} vs dst={dst_sha}. "
                "Aborting BEFORE modifying any target artifact."
            )
        backup_hashes[src_path.name] = dst_sha
    return backup_hashes


def _atomic_write_bytes(target_path: Path, payload: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=target_path.parent, prefix=f".{target_path.name}.tmp.")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def build_updated_metrics_payload(
    existing_metrics: dict[str, Any],
    provenance: dict[str, Any],
    pipeline_classes: list[str],
    trained_at: str,
) -> dict[str, Any]:
    """Update ONLY ``language_classifier`` while keeping ``quality_estimator`` verbatim."""
    if "quality_estimator" not in existing_metrics:
        raise ValueError("Existing ml_metrics.json is missing required 'quality_estimator' section.")
    _assert_stage2b4a_metrics_consistency()

    pipeline_classes_clean = [str(c) for c in pipeline_classes]
    if set(pipeline_classes_clean) != set(VERIFIED_STAGE2B4A_CM_CLASSES):
        raise AssertionError(f"Fitted pipeline classes mismatch: {pipeline_classes_clean}")

    updated = dict(existing_metrics)
    updated["language_classifier_trained_at"] = trained_at
    updated["language_dataset_note"] = (
        "combined_420 (data/language_detection_samples.csv [300] + "
        "data/code_dataset.csv variant=='clean' [120])"
    )
    # Preserve keys required by pages/6_Model_Insights.py with consistent, non-stale metrics
    updated["language_classifier"] = {
        "selected_model": "CalibratedLinearSVC",
        "model_name": MODEL_DISPLAY_NAME,
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "feature_pipeline_version": E3_FEATURE_PIPELINE_VERSION,
        # Matrix/report axis order (SUPPORTED_LANGUAGES) — kept distinct from sklearn pipe.classes_
        "classes": list(VERIFIED_STAGE2B4A_CM_CLASSES),
        "pipeline_classes_order": pipeline_classes_clean,
        "class_order_note": (
            "classes defines confusion_matrix row/column order (SUPPORTED_LANGUAGES). "
            "pipeline_classes_order records the actual fitted sklearn pipe.classes_ order used "
            "by predict_proba() columns (typically lexicographical). Do not assume both match."
        ),
        "cv_comparison": {
            "CalibratedLinearSVC": {
                "cv_macro_f1_mean": VERIFIED_STAGE2B3B_TRACK_B_SUMMARY["combined_macro_f1_mean"],
                "cv_macro_f1_std": VERIFIED_STAGE2B3B_TRACK_B_SUMMARY["combined_macro_f1_std"],
            },
        },
        "split_method": (
            "Stage 2B-3B Track B: 3x5-fold StratifiedGroupKFold (420 rows, 415 same-language "
            "clusters); Hold-out/Confusion Matrix: Stage 2B-4A frozen OOD benchmark (45 labeled cases)"
        ),
        "train_samples": int(provenance["total_rows"]),
        "test_samples": VERIFIED_STAGE2B4A_OOD_SUMMARY["labeled_cases"],
        "total_samples": int(provenance["total_rows"]),
        "holdout_accuracy": VERIFIED_STAGE2B4A_OOD_SUMMARY["raw_accuracy"],
        "holdout_macro_f1": VERIFIED_STAGE2B4A_OOD_SUMMARY["raw_macro_f1"],
        "confusion_matrix": [list(row) for row in VERIFIED_STAGE2B4A_RAW_CONFUSION_MATRIX],
        "classification_report": {
            cls: dict(vals) for cls, vals in VERIFIED_STAGE2B4A_RAW_CLASSIFICATION_REPORT.items()
        },
        "explicit_metric_provenance": {
            "training_rows": int(provenance["total_rows"]),
            "ood_labeled_test_cases": VERIFIED_STAGE2B4A_OOD_SUMMARY["labeled_cases"],
            "ood_ambiguous_cases": VERIFIED_STAGE2B4A_OOD_SUMMARY["ambiguous_cases"],
            "cv_source": VERIFIED_STAGE2B3B_TRACK_B_SUMMARY["report_path"],
            "holdout_source": VERIFIED_STAGE2B4A_OOD_SUMMARY["report_path"],
            "stale_303f997_metrics_retained": False,
        },
        "note": (
            "cv_comparison reports Stage 2B-3B Track B 3x5-fold StratifiedGroupKFold metrics; "
            "holdout_accuracy, holdout_macro_f1, confusion_matrix, and classification_report all "
            "report Stage 2B-4A frozen 45-case raw ML OOD evaluation metrics (matrix axes follow "
            "classes=SUPPORTED_LANGUAGES; predict_proba columns follow pipeline_classes_order)."
        ),
        "provenance": provenance,
        "stage2b3b_track_b_summary": VERIFIED_STAGE2B3B_TRACK_B_SUMMARY,
        "stage2b4a_ood_summary": VERIFIED_STAGE2B4A_OOD_SUMMARY,
    }
    return updated


def train_and_promote(backup_dir: Path) -> int:
    """Back up existing artifacts, fit E3 on combined_420, and atomically replace language model."""
    if not QUAL_MODEL_PATH.exists():
        raise FileNotFoundError(f"Quality estimator missing: {QUAL_MODEL_PATH}")
    pre_qual_sha = sha256_file(QUAL_MODEL_PATH)

    existing_metrics = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
    backup_hashes = create_verified_backup(backup_dir)
    print(f"Verified backup created in {backup_dir.resolve()}: {backup_hashes}")

    combined_df, provenance = load_combined_420_with_provenance()
    trained_at = datetime.now(UTC).isoformat()
    provenance["trained_at"] = trained_at

    X = combined_df["code"].astype(str).values
    y = combined_df["language"].astype(str).values

    pipe = Pipeline(
        [
            ("features", build_e3_feature_pipeline()),
            (
                "clf",
                CalibratedClassifierCV(
                    LinearSVC(C=2.0, random_state=RANDOM_SEED),
                    cv=3,
                    method="sigmoid",
                ),
            ),
        ]
    )
    pipe.fit(X, y)
    classes = [str(c) for c in pipe.classes_]
    if set(classes) != set(SUPPORTED_LANGUAGES):
        raise AssertionError(f"Unexpected fitted classes: {classes}")

    bundle: dict[str, Any] = {
        "model_name": MODEL_DISPLAY_NAME,
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "feature_pipeline_version": E3_FEATURE_PIPELINE_VERSION,
        "trained_at": trained_at,
        "pipeline": pipe,
        "classes": classes,
        "provenance": provenance,
    }

    # Build, serialize, and validate the complete metrics payload BEFORE replacing either live file
    updated_metrics = build_updated_metrics_payload(
        existing_metrics, provenance, classes, trained_at
    )
    metrics_payload = (json.dumps(updated_metrics, indent=2) + "\n").encode("utf-8")
    parsed_metrics = json.loads(metrics_payload.decode("utf-8"))
    if parsed_metrics.get("quality_estimator") != existing_metrics["quality_estimator"]:
        raise AssertionError("Serialized quality_estimator section differs from original; aborting.")

    # Serialize to a temp file in models/, smoke-verify load/inference, then atomically replace
    tmp_model_fd, tmp_model_name = tempfile.mkstemp(
        dir=MODELS_DIR, prefix=".language_classifier.joblib.tmp."
    )
    os.close(tmp_model_fd)
    tmp_model_path = Path(tmp_model_name)
    try:
        joblib.dump(bundle, tmp_model_path, compress=3)
        # Smoke-verify deserialization of the temp file before replacing live artifact
        loaded = joblib.load(tmp_model_path)
        _ = loaded["pipeline"].predict_proba(["def smoke(): return 1"])
        os.replace(tmp_model_path, LANG_MODEL_PATH)
    except Exception as exc:
        if tmp_model_path.exists():
            tmp_model_path.unlink(missing_ok=True)
        print(
            f"ERROR during E3 artifact serialization/replace: {exc}\n"
            f"NO automatic rollback performed. Verified backup remains at: {backup_dir.resolve()}",
            file=sys.stderr,
        )
        return 1

    try:
        _atomic_write_bytes(METRICS_JSON_PATH, metrics_payload)
    except Exception as exc:
        print(
            f"ERROR updating ml_metrics.json AFTER language_classifier.joblib replace: {exc}\n"
            f"NO automatic rollback performed. Manual rollback approval required.\n"
            f"Verified backup remains at: {backup_dir.resolve()} ({backup_hashes})",
            file=sys.stderr,
        )
        return 1

    post_qual_sha = sha256_file(QUAL_MODEL_PATH)
    if post_qual_sha != pre_qual_sha:
        print(
            f"CRITICAL: quality_estimator.joblib SHA-256 changed! "
            f"pre={pre_qual_sha} post={post_qual_sha}\n"
            f"NO automatic rollback performed. Stop and inspect immediately.",
            file=sys.stderr,
        )
        return 2

    new_lang_sha = sha256_file(LANG_MODEL_PATH)
    print(f"Updated {LANG_MODEL_PATH}: SHA-256={new_lang_sha}")
    print(f"Unchanged {QUAL_MODEL_PATH}: SHA-256={post_qual_sha}")
    print(f"Backup (manual rollback only): {backup_dir.resolve()}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train and atomically promote the language-only E3 classifier (Checkpoint 2)."
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        required=True,
        help="Non-committed directory where existing artifacts are backed up and SHA-256 verified.",
    )
    args = parser.parse_args()
    return train_and_promote(args.backup_dir)


if __name__ == "__main__":
    raise SystemExit(main())
