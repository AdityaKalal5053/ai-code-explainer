"""Validation tests for the Stage 2A held-out OOD language-detection benchmark fixture."""

from __future__ import annotations

import json

from scripts.eval_language_baseline import (
    ALLOWED_CATEGORIES,
    BENCHMARK_PATH,
    DATASET_PATH,
    evaluate_baseline,
    load_and_validate_benchmark,
)
from src.config import SUPPORTED_LANGUAGES


def test_benchmark_fixture_schema_and_zero_training_overlap():
    assert BENCHMARK_PATH.exists()
    assert DATASET_PATH.exists()

    cases, overlaps = load_and_validate_benchmark(BENCHMARK_PATH, DATASET_PATH)
    assert len(cases) >= 40
    assert overlaps == [], f"Benchmark overlaps with training dataset: {overlaps}"

    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))

    for case in cases:
        assert case["category"] in ALLOWED_CATEGORIES
        assert str(case["rationale"]).strip()
        assert str(case["code"]).strip()


def test_benchmark_covers_all_canonical_languages_and_key_categories():
    cases = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    labeled_langs = {c["expected_language"] for c in cases if not c["expect_uncertain"]}
    assert labeled_langs == set(SUPPORTED_LANGUAGES)

    categories = {c["category"] for c in cases}
    assert {
        "reported_issue",
        "short_idiom",
        "identifier_collision",
        "embedded_string",
        "ambiguous",
        "standard",
    }.issubset(categories)

    rep_case = next(c for c in cases if c["id"] == "REP-001")
    assert rep_case["expected_language"] == "Python"
    assert "def add_numbers(a, b):" in rep_case["code"]
    assert "print(add_numbers(10, 20))" in rep_case["code"]


def test_baseline_evaluation_runs_read_only_without_error():
    report = evaluate_baseline()
    assert report["overlaps_with_training_csv"] == []
    assert report["ood_benchmark_summary"]["total_cases"] >= 40
    assert report["ood_benchmark_summary"]["labeled_cases"] >= 35
    assert report["ood_benchmark_summary"]["ambiguous_cases"] >= 4
    assert report["artifact_info"]["language_classifier_bytes"] > 0
    assert report["artifact_info"]["quality_estimator_bytes"] > 0
    assert report["existing_ml_metrics_json"]["cv_unavailable_metrics"]
