"""Read-only Stage 2A baseline evaluation for the existing ML language classifier.

Option B strict mode:
- Loads ONLY the existing saved ``models/language_classifier.joblib`` and
  ``models/ml_metrics.json``.
- Does NOT fit, train, or overwrite any model (not even in memory).
- Evaluates the strictly held-out OOD benchmark at
  ``tests/fixtures/language_eval_benchmark.json``, reporting raw ML predictions
  separately from Phase 1 deterministic refinement.
- Marks metrics unavailable without in-memory CV fitting honestly.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, MODELS_DIR, SUPPORTED_LANGUAGES  # noqa: E402
from src.language_detection import resolve_language_prediction  # noqa: E402
from src.ml_engine import MLEngine  # noqa: E402

BENCHMARK_PATH = PROJECT_ROOT / "tests" / "fixtures" / "language_eval_benchmark.json"
DATASET_PATH = DATA_DIR / "code_dataset.csv"
ALLOWED_CATEGORIES = frozenset(
    {
        "reported_issue",
        "short_idiom",
        "identifier_collision",
        "embedded_string",
        "standard",
        "ambiguous",
    }
)


def normalize_code(code: str) -> str:
    return "\n".join(line.rstrip() for line in code.replace("\r\n", "\n").replace("\r", "\n").strip().splitlines())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_validate_benchmark(
    benchmark_path: Path = BENCHMARK_PATH,
    dataset_path: Path = DATASET_PATH,
) -> tuple[list[dict[str, Any]], list[str]]:
    cases = json.loads(benchmark_path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Benchmark fixture must be a non-empty JSON list.")

    seen_ids: set[str] = set()
    canonical = set(SUPPORTED_LANGUAGES)
    required_keys = {"id", "category", "expected_language", "expect_uncertain", "code", "rationale"}

    for item in cases:
        missing = required_keys - set(item.keys())
        if missing:
            raise ValueError(f"Case {item.get('id', '?')} missing keys: {sorted(missing)}")
        cid = str(item["id"]).strip()
        if not cid or cid in seen_ids:
            raise ValueError(f"Invalid or duplicate benchmark id: {cid!r}")
        seen_ids.add(cid)

        if item["category"] not in ALLOWED_CATEGORIES:
            raise ValueError(f"Case {cid} has invalid category: {item['category']!r}")
        if not isinstance(item["expect_uncertain"], bool):
            raise ValueError(f"Case {cid} expect_uncertain must be bool.")
        if item["expect_uncertain"]:
            if item["expected_language"] is not None:
                raise ValueError(f"Ambiguous case {cid} must have expected_language=null.")
        elif item["expected_language"] not in canonical:
            raise ValueError(
                f"Case {cid} expected_language {item['expected_language']!r} not in canonical labels."
            )
        if not str(item["code"]).strip():
            raise ValueError(f"Case {cid} code must be non-empty.")
        if not str(item["rationale"]).strip():
            raise ValueError(f"Case {cid} rationale must be non-empty.")

    train_df = pd.read_csv(dataset_path)
    train_norm = {normalize_code(str(c)) for c in train_df["code"].tolist()}
    overlaps = [item["id"] for item in cases if normalize_code(item["code"]) in train_norm]
    return cases, overlaps


def evaluate_baseline() -> dict[str, Any]:
    cases, overlaps = load_and_validate_benchmark()
    engine = MLEngine(models_dir=MODELS_DIR)
    engine.load()
    assert engine._lang_bundle is not None

    pipe = engine._lang_bundle["pipeline"]
    classes = list(engine._lang_bundle["classes"])
    class_to_idx = {c: i for i, c in enumerate(classes)}

    existing_metrics = json.loads((MODELS_DIR / "ml_metrics.json").read_text(encoding="utf-8"))
    lc_metrics = existing_metrics["language_classifier"]
    selected_model = lc_metrics["selected_model"]
    cv_entry = lc_metrics["cv_comparison"][selected_model]

    # Warm up once before timing
    _ = engine.predict_language("def warmup(): return 1\n")

    latencies_ms: list[float] = []
    case_rows: list[dict[str, Any]] = []

    y_true: list[str] = []
    y_raw: list[str] = []
    y_refined: list[str] = []
    y_prob_rows: list[np.ndarray] = []

    for item in cases:
        code = str(item["code"])
        t0 = time.perf_counter()
        raw_pred = engine.predict_language(code, top_k=3)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        probs = pipe.predict_proba([code])[0]
        resolution = resolve_language_prediction(code, raw_pred)

        is_short = len(code.strip()) <= 120
        expected = item["expected_language"]
        expect_uncertain = bool(item["expect_uncertain"])

        raw_correct = (raw_pred.predicted_language == expected) if not expect_uncertain else None
        refined_correct = (resolution.resolved_language == expected) if not expect_uncertain else None
        uncertain_ok = (resolution.is_uncertain is True) if expect_uncertain else None

        if not expect_uncertain:
            y_true.append(str(expected))
            y_raw.append(raw_pred.predicted_language)
            y_refined.append(resolution.resolved_language)
            y_prob_rows.append(probs)

        case_rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "chars": len(code.strip()),
                "is_short": is_short,
                "expected": expected,
                "expect_uncertain": expect_uncertain,
                "raw_pred": raw_pred.predicted_language,
                "raw_conf": raw_pred.confidence,
                "margin": raw_pred.confidence_margin,
                "raw_low_conf": raw_pred.low_confidence,
                "refined_pred": resolution.resolved_language,
                "resolution_method": resolution.method,
                "refined_uncertain": resolution.is_uncertain,
                "raw_correct": raw_correct,
                "refined_correct": refined_correct,
                "uncertain_ok": uncertain_ok,
                "latency_ms": round(lat_ms, 2),
            }
        )

    y_prob_mat = np.vstack(y_prob_rows)
    y_true_idx = np.array([class_to_idx[lbl] for lbl in y_true])
    y_onehot = np.zeros_like(y_prob_mat)
    y_onehot[np.arange(len(y_true_idx)), y_true_idx] = 1.0

    ood_logloss = float(log_loss(y_true_idx, y_prob_mat, labels=list(range(len(classes)))))
    ood_brier = float(np.mean(np.sum((y_prob_mat - y_onehot) ** 2, axis=1)))

    raw_acc = float(accuracy_score(y_true, y_raw))
    raw_macro_f1 = float(f1_score(y_true, y_raw, labels=classes, average="macro", zero_division=0))
    ref_acc = float(accuracy_score(y_true, y_refined))
    ref_macro_f1 = float(f1_score(y_true, y_refined, labels=classes, average="macro", zero_division=0))

    short_rows = [r for r in case_rows if (not r["expect_uncertain"]) and r["is_short"]]
    amb_rows = [r for r in case_rows if r["expect_uncertain"]]

    p_raw, r_raw, f_raw, s_raw = precision_recall_fscore_support(
        y_true, y_raw, labels=classes, zero_division=0
    )
    per_class_ood = {
        cls: {
            "precision": round(float(p_raw[i]), 4),
            "recall": round(float(r_raw[i]), 4),
            "f1": round(float(f_raw[i]), 4),
            "support": int(s_raw[i]),
        }
        for i, cls in enumerate(classes)
    }

    lang_artifact = MODELS_DIR / "language_classifier.joblib"
    qual_artifact = MODELS_DIR / "quality_estimator.joblib"
    return {
        "mode": "Option B (strictly read-only; no model fitting)",
        "overlaps_with_training_csv": overlaps,
        "artifact_info": {
            "language_classifier_bytes": lang_artifact.stat().st_size,
            "language_classifier_sha256": sha256_file(lang_artifact),
            "quality_estimator_bytes": qual_artifact.stat().st_size,
            "quality_estimator_sha256": sha256_file(qual_artifact),
        },
        "existing_ml_metrics_json": {
            "selected_model": selected_model,
            "split_method": lc_metrics["split_method"],
            "train_samples": lc_metrics["train_samples"],
            "test_samples": lc_metrics["test_samples"],
            "total_samples": lc_metrics["total_samples"],
            "cv_macro_f1_mean": cv_entry["cv_macro_f1_mean"],
            "cv_macro_f1_std": cv_entry["cv_macro_f1_std"],
            "single_holdout_accuracy": lc_metrics["holdout_accuracy"],
            "single_holdout_macro_f1": lc_metrics["holdout_macro_f1"],
            "single_holdout_confusion_matrix": lc_metrics["confusion_matrix"],
            "single_holdout_per_class": {
                cls: lc_metrics["classification_report"][cls]
                for cls in lc_metrics["classes"]
            },
            "cv_unavailable_metrics": [
                "out-of-fold 5-fold CV accuracy",
                "out-of-fold 5-fold CV per-language precision/recall/F1",
                "out-of-fold 5-fold CV 10x10 confusion matrix",
                "CV log-loss",
                "CV multiclass Brier score",
            ],
        },
        "ood_benchmark_summary": {
            "total_cases": len(cases),
            "labeled_cases": len(y_true),
            "ambiguous_cases": len(amb_rows),
            "short_labeled_cases_le_120_chars": len(short_rows),
            "category_counts": dict(Counter(item["category"] for item in cases)),
            "raw_ml_accuracy": round(raw_acc, 4),
            "raw_ml_macro_f1": round(raw_macro_f1, 4),
            "raw_ml_correct": sum(1 for r in case_rows if r["raw_correct"] is True),
            "raw_ml_logloss": round(ood_logloss, 4),
            "raw_ml_brier_score": round(ood_brier, 4),
            "raw_ml_short_accuracy": round(
                sum(1 for r in short_rows if r["raw_correct"] is True) / len(short_rows), 4
            ),
            "raw_ml_short_correct": sum(1 for r in short_rows if r["raw_correct"] is True),
            "phase1_refined_accuracy": round(ref_acc, 4),
            "phase1_refined_macro_f1": round(ref_macro_f1, 4),
            "phase1_refined_correct": sum(1 for r in case_rows if r["refined_correct"] is True),
            "phase1_short_accuracy": round(
                sum(1 for r in short_rows if r["refined_correct"] is True) / len(short_rows), 4
            ),
            "phase1_short_correct": sum(1 for r in short_rows if r["refined_correct"] is True),
            "ambiguous_marked_uncertain": sum(1 for r in amb_rows if r["uncertain_ok"] is True),
            "per_class_raw_ml": per_class_ood,
            "latency_ms_median": round(float(np.median(latencies_ms)), 2),
            "latency_ms_p95": round(float(np.percentile(latencies_ms, 95)), 2),
            "latency_ms_mean": round(float(np.mean(latencies_ms)), 2),
        },
        "cases": case_rows,
    }


def main() -> int:
    report = evaluate_baseline()
    if "--json" in sys.argv:
        print(json.dumps(report, indent=2))
        return 0

    ai = report["artifact_info"]
    em = report["existing_ml_metrics_json"]
    os = report["ood_benchmark_summary"]

    print("=== Stage 2A Baseline Evaluation (Option B — Read-Only) ===")
    print(f"Benchmark overlaps with data/code_dataset.csv : {len(report['overlaps_with_training_csv'])}")
    print(f"language_classifier.joblib : {ai['language_classifier_bytes']:,} bytes | SHA-256: {ai['language_classifier_sha256']}")
    print(f"quality_estimator.joblib   : {ai['quality_estimator_bytes']:,} bytes | SHA-256: {ai['quality_estimator_sha256']}")
    print()
    print("--- Existing models/ml_metrics.json Summary ---")
    print(f"Selected model       : {em['selected_model']}")
    print(f"5-fold Group CV F1   : {em['cv_macro_f1_mean']:.4f} +/- {em['cv_macro_f1_std']:.4f}")
    print(f"Single 4-fold holdout: acc={em['single_holdout_accuracy']:.4f}, macro-F1={em['single_holdout_macro_f1']:.4f} (300 rows / 30 archetypes — optimistic)")
    print("Unavailable without in-memory CV fitting:")
    for m in em["cv_unavailable_metrics"]:
        print(f"  - {m}")
    print()
    print(f"--- Held-Out OOD Benchmark ({os['total_cases']} cases: {os['labeled_cases']} labeled, {os['ambiguous_cases']} ambiguous) ---")
    print(f"Raw ML Accuracy (labeled)   : {os['raw_ml_correct']}/{os['labeled_cases']} ({os['raw_ml_accuracy']:.1%})")
    print(f"Raw ML Macro-F1 (labeled)   : {os['raw_ml_macro_f1']:.4f}")
    print(f"Raw ML Short (<=120 chars)  : {os['raw_ml_short_correct']}/{os['short_labeled_cases_le_120_chars']} ({os['raw_ml_short_accuracy']:.1%})")
    print(f"Raw ML Log-Loss / Brier     : {os['raw_ml_logloss']:.4f} / {os['raw_ml_brier_score']:.4f}")
    print(f"Phase 1 Refined Accuracy    : {os['phase1_refined_correct']}/{os['labeled_cases']} ({os['phase1_refined_accuracy']:.1%})")
    print(f"Phase 1 Refined Macro-F1    : {os['phase1_refined_macro_f1']:.4f}")
    print(f"Phase 1 Short (<=120 chars) : {os['phase1_short_correct']}/{os['short_labeled_cases_le_120_chars']} ({os['phase1_short_accuracy']:.1%})")
    print(f"Ambiguous marked uncertain  : {os['ambiguous_marked_uncertain']}/{os['ambiguous_cases']}")
    print(f"Warm CPU latency (ms)       : median={os['latency_ms_median']:.2f}, mean={os['latency_ms_mean']:.2f}, p95={os['latency_ms_p95']:.2f}")
    print()
    print("--- Per-Class Raw ML (OOD Benchmark) ---")
    for cls, stats in os["per_class_raw_ml"].items():
        print(f"  {cls:<11} P={stats['precision']:.3f}  R={stats['recall']:.3f}  F1={stats['f1']:.3f}  n={stats['support']}")
    print()
    print("--- Case-by-Case Breakdown (Raw ML vs Phase 1 Refined) ---")
    for r in report["cases"]:
        exp = r["expected"] or "AMBIGUOUS"
        mark = (
            ("OK" if r["uncertain_ok"] else "MISS")
            if r["expect_uncertain"]
            else f"raw={'OK' if r['raw_correct'] else 'MISS'}, ref={'OK' if r['refined_correct'] else 'MISS'}"
        )
        print(
            f"  {r['id']:<15} len={r['chars']:>3} exp={exp:<10} "
            f"raw={r['raw_pred']:<10}({r['raw_conf']:.1%},m={r['margin']:.1%}) "
            f"ref={r['refined_pred']:<10}[{r['resolution_method']}] {mark}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
