"""Slow integration tests exercising real `microsoft/unixcoder-base-nine` CPU inference."""

import numpy as np
import pytest

from src.config import get_settings
from src.dl_engine import DLEngine


@pytest.mark.slow
def test_unixcoder_embedding_and_similarity_ordering():
    settings = get_settings()
    engine = DLEngine(model_name=settings.unixcoder_model, hf_home=settings.hf_home)
    if not engine.is_index_ready():
        pytest.skip("DL pattern index not built yet.")

    bsearch_a = (
        "def binary_search(nums, target):\n"
        "    left, right = 0, len(nums) - 1\n"
        "    while left <= right:\n"
        "        mid = (left + right) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        if nums[mid] < target:\n"
        "            left = mid + 1\n"
        "        else:\n"
        "            right = mid - 1\n"
        "    return -1\n"
    )
    bsearch_b = (
        "def search_sorted(arr, key):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        m = lo + (hi - lo) // 2\n"
        "        if arr[m] == key:\n"
        "            return m\n"
        "        if arr[m] < key:\n"
        "            lo = m + 1\n"
        "        else:\n"
        "            hi = m - 1\n"
        "    return -1\n"
    )
    unrelated_sql = "SELECT department_id, COUNT(*) FROM employees GROUP BY department_id HAVING COUNT(*) > 5;"

    vecs, _ = engine.embed_texts([bsearch_a])
    assert vecs.shape == (1, 768)
    assert abs(float(np.linalg.norm(vecs[0])) - 1.0) < 1e-4

    sim_same = engine.compare_snippets(bsearch_a, bsearch_b)
    sim_diff = engine.compare_snippets(bsearch_a, unrelated_sql)
    assert sim_same.cosine_similarity > sim_diff.cosine_similarity

    insights = engine.analyze(bsearch_a, language="Python", top_k=5)
    assert insights.is_native_language is True
    assert len(insights.top_matches) == 5
    assert insights.top_matches[0].similarity >= 0.85
    assert "Binary Search" in insights.top_matches[0].name
    assert len(insights.concept_tags) == 4


@pytest.mark.slow
def test_unixcoder_truncation_flag_set():
    settings = get_settings()
    engine = DLEngine(model_name=settings.unixcoder_model, hf_home=settings.hf_home)
    long_code = "def step(x):\n    return x + 1\n\n" * 120
    _, counts = engine.embed_texts([long_code])
    assert counts[0] > 512
