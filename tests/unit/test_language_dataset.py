"""Validation tests for the standalone Stage 2B-1 language-detection dataset."""

from __future__ import annotations

import ast
import json

import pandas as pd

from scripts.build_language_dataset import (
    AMBIGUITY_PROBES,
    BENCHMARK_JSON,
    EXPECTED_TIER_COUNTS,
    LEGACY_DATASET_CSV,
    OUTPUT_CSV,
    TIER_BOUNDS,
    code_tokens,
    normalize_code,
)
from src.config import SUPPORTED_LANGUAGES

EXPECTED_COLUMNS = [
    "sample_id",
    "archetype_id",
    "language",
    "length_tier",
    "char_count",
    "line_count",
    "style_tag",
    "has_collision_id",
    "code",
]


def test_language_dataset_schema_and_balance():
    assert OUTPUT_CSV.exists()
    df = pd.read_csv(OUTPUT_CSV)

    assert list(df.columns) == EXPECTED_COLUMNS
    assert len(df) == 300
    assert df["sample_id"].nunique() == 300
    assert df["archetype_id"].nunique() == 300
    assert set(df["language"].unique()) == set(SUPPORTED_LANGUAGES)

    ct = pd.crosstab(df["language"], df["length_tier"])
    for lang in SUPPORTED_LANGUAGES:
        for tier, expected_n in EXPECTED_TIER_COUNTS.items():
            assert int(ct.loc[lang, tier]) == expected_n

    for _, row in df.iterrows():
        lo, hi = TIER_BOUNDS[str(row["length_tier"])]
        code = str(row["code"])
        assert lo <= len(code) <= hi
        assert int(row["char_count"]) == len(code)
        assert int(row["line_count"]) == len(code.splitlines())


def test_language_dataset_no_exact_duplicates_or_benchmark_overlap():
    df = pd.read_csv(OUTPUT_CSV)
    norms = [normalize_code(str(c)) for c in df["code"].tolist()]
    assert len(norms) == len(set(norms))

    bench = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
    bench_norms = {normalize_code(str(item["code"])) for item in bench}
    assert set(norms).isdisjoint(bench_norms)

    # Confirm ambiguity probes stay separate and never appear inside the labeled CSV
    probe_norms = {normalize_code(p) for p in AMBIGUITY_PROBES}
    assert len(AMBIGUITY_PROBES) >= 8
    assert set(norms).isdisjoint(probe_norms)
    assert "Ambiguous" not in set(df["language"].unique())

    # Confirm standalone dataset does not merge/copy rows from data/code_dataset.csv
    legacy_df = pd.read_csv(LEGACY_DATASET_CSV)
    legacy_norms = {normalize_code(str(c)) for c in legacy_df["code"].tolist()}
    assert set(norms).isdisjoint(legacy_norms)


def test_python_samples_parse_cleanly_and_include_embedded_strings():
    df = pd.read_csv(OUTPUT_CSV)
    py_df = df[df["language"] == "Python"]
    assert len(py_df) == 30
    for code in py_df["code"].tolist():
        ast.parse(str(code))

    styles = set(py_df["style_tag"].tolist())
    assert {"embedded_sql", "embedded_html", "embedded_js", "untyped_print", "elif_branch"}.issubset(
        styles
    )
    assert int(df["has_collision_id"].sum()) >= 40
    # Ensure HTML/CSS contains HTML-only, CSS-only, and mixed examples
    web_styles = set(df[df["language"] == "HTML/CSS"]["style_tag"].tolist())
    assert {"html_only", "css_only", "mixed"} == web_styles
    # Sanity check tokenizer helper
    assert "result" in code_tokens("const result = 1;")
