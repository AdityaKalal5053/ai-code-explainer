"""Precompute L2-normalized UniXcoder-base-nine embeddings for `data/code_patterns.csv`.

Saves `models/pattern_embeddings.npz` containing:
  - pattern_embeddings : float32 [N_patterns, 768]
  - concept_embeddings : float32 [N_concepts, 768]
  - model_name         : string array
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, MODELS_DIR, get_settings  # noqa: E402
from src.dl_engine import CONCEPT_CATALOG, DLEngine  # noqa: E402


def main() -> int:
    settings = get_settings()
    os.environ["HF_HOME"] = settings.hf_home
    Path(settings.hf_home).mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    patterns_path = DATA_DIR / "code_patterns.csv"
    if not patterns_path.exists():
        print(f"ERROR: {patterns_path} not found.")
        return 1

    df = pd.read_csv(patterns_path)
    print(f"Loaded {len(df)} curated patterns from {patterns_path}")
    print(f"Model   : {settings.unixcoder_model}")
    print(f"HF_HOME : {settings.hf_home}")

    engine = DLEngine(
        model_name=settings.unixcoder_model,
        models_dir=MODELS_DIR,
        data_dir=DATA_DIR,
        hf_home=settings.hf_home,
    )

    t0 = time.perf_counter()
    engine.load_model()
    load_sec = round(time.perf_counter() - t0, 2)
    print(f"Loaded transformer on CPU in {load_sec:.2f}s")

    t1 = time.perf_counter()
    pattern_vecs, token_counts = engine.embed_texts(df["code"].astype(str).tolist(), batch_size=8)
    concept_texts = [f"{name}: {desc}" for name, desc in CONCEPT_CATALOG]
    concept_vecs, _ = engine.embed_texts(concept_texts, batch_size=8)
    embed_sec = round(time.perf_counter() - t1, 2)

    out_npz = MODELS_DIR / "pattern_embeddings.npz"
    np.savez_compressed(
        out_npz,
        pattern_embeddings=pattern_vecs,
        concept_embeddings=concept_vecs,
        model_name=np.array([settings.unixcoder_model]),
    )

    # Benchmark single-snippet CPU inference latency honestly
    bench_code = str(df.iloc[0]["code"])
    t_b = time.perf_counter()
    engine.embed_texts([bench_code])
    single_ms = round((time.perf_counter() - t_b) * 1000.0, 2)

    meta = {
        "model_name": settings.unixcoder_model,
        "built_at": datetime.now(UTC).isoformat(),
        "pattern_count": int(len(df)),
        "concept_count": int(len(CONCEPT_CATALOG)),
        "embedding_dim": int(pattern_vecs.shape[1]),
        "max_token_count_in_corpus": int(max(token_counts)) if token_counts else 0,
        "cpu_model_load_seconds": load_sec,
        "corpus_embed_seconds": embed_sec,
        "single_snippet_inference_ms": single_ms,
        "hf_home": settings.hf_home,
    }
    (MODELS_DIR / "dl_metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Saved {out_npz} ({pattern_vecs.shape}) and models/dl_metrics.json")
    print(f"Single-snippet CPU inference benchmark: {single_ms} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
