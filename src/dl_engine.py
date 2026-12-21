"""Deep Learning code-understanding engine powered by `microsoft/unixcoder-base-nine`.

Provides genuine CPU-friendly transformer inference:
  1. L2-normalized 768-d embeddings via attention-masked mean pooling.
  2. Semantic pattern & anti-pattern retrieval via cosine similarity.
  3. Zero-shot natural-language concept tagging (cross-modal NL <-> PL space).
  4. Side-by-side code similarity / clone & refactor preservation scoring.

SECURITY: Loaded strictly via standard Hugging Face AutoModel/AutoTokenizer with
`trust_remote_code=False`.
"""

from __future__ import annotations

import importlib
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.config import DATA_DIR, MODELS_DIR, UNIXCODER_NATIVE_LANGUAGES, has_dl_dependencies
from src.utils import build_unified_diff, similarity_to_band

if TYPE_CHECKING:
    from src.schemas import ComparisonResult, DLInsights, PatternMatch

CONCEPT_CATALOG: list[tuple[str, str]] = [
    ("Binary Search", "divide and conquer search in a sorted array using low mid high pointers"),
    ("Sorting Algorithm", "sorting a collection of elements using merge sort quicksort or bubble sort"),
    ("Recursion", "recursive function calling itself with a base case and smaller subproblem"),
    ("Dynamic Programming", "memoization or dynamic programming table storing overlapping subproblems"),
    ("Graph Traversal", "breadth first search BFS or depth first search DFS over graph adjacency nodes"),
    ("Hash Map Lookup", "hash table dictionary or map counting frequencies or fast key lookup"),
    ("OOP & Classes", "object oriented class definition with constructor methods encapsulation and state"),
    ("Error Handling", "try except catch exception handling error propagation and fallback"),
    ("Async / HTTP API", "asynchronous HTTP fetch request handler returning JSON API response"),
    ("File & Data I/O", "reading writing CSV text files parsing streams and closing file handles"),
    ("String Processing", "regular expressions string parsing normalization splitting and palindrome checks"),
    ("Concurrency / Sync", "multithreading mutex lock channel worker concurrency synchronization"),
    ("SQL Querying", "SQL SELECT JOIN GROUP BY window function CTE relational database query"),
    ("UI Markup & Styling", "HTML tags form navigation layout CSS grid flexbox animation styling"),
    ("Data Structure", "linked list stack queue cache tree node implementation"),
    ("Input Validation", "checking input bounds null empty values parsing safe integers"),
]


class DLEngineError(RuntimeError):
    """Raised when transformer weights or pattern index cannot be loaded."""


class DLEngine:
    """CPU-cached wrapper around `microsoft/unixcoder-base-nine`."""

    def __init__(
        self,
        model_name: str = "microsoft/unixcoder-base-nine",
        models_dir: Path = MODELS_DIR,
        data_dir: Path = DATA_DIR,
        max_length: int = 512,
        hf_home: str | None = None,
        runtime_enabled: bool = True,
    ) -> None:
        self.model_name = model_name
        self.models_dir = Path(models_dir)
        self.data_dir = Path(data_dir)
        self.max_length = max_length
        self.hf_home = hf_home
        self.runtime_enabled = runtime_enabled
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._pattern_df: pd.DataFrame | None = None
        self._pattern_vecs: np.ndarray | None = None
        self._concept_vecs: np.ndarray | None = None

    @property
    def index_path(self) -> Path:
        return self.models_dir / "pattern_embeddings.npz"

    @property
    def patterns_csv_path(self) -> Path:
        return self.data_dir / "code_patterns.csv"

    def is_model_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def is_index_ready(self) -> bool:
        return self.index_path.exists() and self.patterns_csv_path.exists()

    def is_dependencies_installed(self) -> bool:
        """Check whether optional torch and transformers packages exist without importing them."""
        return has_dl_dependencies()

    def is_runtime_available(self) -> bool:
        """True only when runtime DL is enabled and required local packages are installed."""
        return bool(self.runtime_enabled and self.is_dependencies_installed())

    def runtime_unavailable_reason(self) -> str:
        """Return a clear, honest explanation when runtime UniXcoder is unavailable."""
        if not self.runtime_enabled:
            return (
                "UniXcoder runtime inference is disabled (ENABLE_RUNTIME_DL=false / Cloud-Lite mode). "
                "Run locally with requirements-dl.txt to enable live DL embeddings."
            )
        if not self.is_dependencies_installed():
            return (
                "Optional DL dependencies (torch, transformers) are not installed in this environment "
                "(Cloud-Lite mode). Install CPU-only PyTorch and requirements-dl.txt locally to enable UniXcoder."
            )
        return ""

    def get_status(self) -> tuple[str, str, str]:
        """Return ``(badge_label, pill_color, detail_message)`` for honest UI display."""
        runtime_ok = self.is_runtime_available()
        index_ok = self.is_index_ready()
        if runtime_ok and index_ok:
            return (
                "DL Ready",
                "green",
                "Local UniXcoder runtime and pattern embedding index are available.",
            )
        if runtime_ok and not index_ok:
            return (
                "DL Index Pending",
                "amber",
                "UniXcoder runtime is installed, but the local index is missing. Run: python scripts/build_pattern_index.py",
            )
        if not runtime_ok and index_ok:
            return ("DL Index Only", "amber", self.runtime_unavailable_reason())
        return ("DL Offline (Lite)", "gray", self.runtime_unavailable_reason())

    def _require_runtime(self) -> None:
        if not self.is_runtime_available():
            raise DLEngineError(self.runtime_unavailable_reason())

    def load_model(self) -> None:
        if self.is_model_loaded():
            return
        self._require_runtime()
        if self.hf_home:
            os.environ["HF_HOME"] = self.hf_home
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self._torch = torch
            try:
                # Prefer local cache first for fast, offline-safe startup
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    trust_remote_code=False,
                    local_files_only=True,
                )
                self._model = AutoModel.from_pretrained(
                    self.model_name,
                    trust_remote_code=False,
                    local_files_only=True,
                )
            except OSError:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    trust_remote_code=False,
                )
                self._model = AutoModel.from_pretrained(
                    self.model_name,
                    trust_remote_code=False,
                )
            self._model.to("cpu")
            self._model.eval()
        except Exception as exc:
            raise DLEngineError(
                f"Failed to load transformer '{self.model_name}': {exc}. "
                "Ensure internet access for the first download into HF_HOME."
            ) from exc

    def _load_index(self) -> None:
        if self._pattern_vecs is not None and self._pattern_df is not None:
            return
        if not self.patterns_csv_path.exists():
            raise DLEngineError(f"Pattern corpus missing at {self.patterns_csv_path}.")
        self._pattern_df = pd.read_csv(self.patterns_csv_path)
        if self.index_path.exists():
            data = np.load(self.index_path, allow_pickle=False)
            self._pattern_vecs = data["pattern_embeddings"].astype(np.float32)
            if "concept_embeddings" in data:
                self._concept_vecs = data["concept_embeddings"].astype(np.float32)
        else:
            raise DLEngineError(
                f"Pattern embedding index missing at {self.index_path}. "
                "Run: python scripts/build_pattern_index.py"
            )

    def embed_texts(self, texts: list[str], batch_size: int = 8) -> tuple[np.ndarray, list[int]]:
        """Encode one or more code/text strings into L2-normalized 768-d vectors."""
        self.load_model()
        torch = self._torch
        assert self._tokenizer is not None and self._model is not None

        all_vecs: list[np.ndarray] = []
        token_counts: list[int] = []

        # Measure raw token lengths before truncation for honest UI reporting
        for text in texts:
            raw_ids = self._tokenizer.encode(text, add_special_tokens=True, truncation=False)
            token_counts.append(len(raw_ids))

        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                outputs = self._model(**encoded)
                hidden = outputs.last_hidden_state  # [B, T, H]
                mask = encoded["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
                summed = torch.sum(hidden * mask, dim=1)
                denom = torch.clamp(mask.sum(dim=1), min=1e-9)
                pooled = summed / denom
                normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
                all_vecs.append(normed.cpu().numpy().astype(np.float32))

        matrix = np.vstack(all_vecs) if all_vecs else np.empty((0, 768), dtype=np.float32)
        return matrix, token_counts

    def _ensure_concept_vecs(self) -> np.ndarray:
        if self._concept_vecs is None:
            texts = [f"{name}: {desc}" for name, desc in CONCEPT_CATALOG]
            vecs, _ = self.embed_texts(texts, batch_size=8)
            self._concept_vecs = vecs
        return self._concept_vecs

    def analyze(self, code: str, language: str = "Python", top_k: int = 5) -> DLInsights:
        self._require_runtime()
        start = time.perf_counter()
        self._load_index()
        assert self._pattern_df is not None and self._pattern_vecs is not None

        vecs, counts = self.embed_texts([code])
        query_vec = vecs[0]
        token_count = counts[0]
        is_truncated = token_count > self.max_length

        # Cosine similarity with precomputed L2-normalized pattern corpus
        sims = self._pattern_vecs @ query_vec
        order = np.argsort(sims)[::-1][:top_k]

        schemas = importlib.import_module("src.schemas")
        top_matches: list[PatternMatch] = []
        for idx in order:
            row = self._pattern_df.iloc[int(idx)]
            top_matches.append(
                schemas.PatternMatch(
                    pattern_id=str(row["pattern_id"]),
                    name=str(row["name"]),
                    category=str(row["category"]),
                    kind=str(row["kind"]),
                    language=str(row["language"]),
                    similarity=round(float(np.clip(sims[idx], -1.0, 1.0)), 4),
                    description=str(row["description"]),
                    advice=str(row["advice"]),
                )
            )

        # Zero-shot NL-PL concept tagging
        concept_vecs = self._ensure_concept_vecs()
        c_sims = concept_vecs @ query_vec
        c_order = np.argsort(c_sims)[::-1][:4]
        concept_tags = [
            schemas.ConceptTag(
                concept=CONCEPT_CATALOG[int(idx)][0],
                score=round(float(np.clip(c_sims[idx], -1.0, 1.0)), 4),
                description=CONCEPT_CATALOG[int(idx)][1],
            )
            for idx in c_order
        ]

        is_native = language in UNIXCODER_NATIVE_LANGUAGES
        coverage_note = (
            f"{language} is natively covered in microsoft/unixcoder-base-nine pretraining."
            if is_native
            else (
                f"{language} is NOT explicitly in unixcoder-base-nine's 9 pretraining languages; "
                "results reflect zero-shot transfer and should be interpreted cautiously."
            )
        )

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return schemas.DLInsights(
            model_name=self.model_name,
            embedding_dim=int(query_vec.shape[0]),
            is_native_language=is_native,
            language_coverage_note=coverage_note,
            token_count=token_count,
            is_truncated=is_truncated,
            top_matches=top_matches,
            concept_tags=concept_tags,
            latency_ms=latency_ms,
        )

    def compare_snippets(
        self,
        code_a: str,
        code_b: str,
        label: str = "Semantic Comparison",
        label_a: str = "Snippet A",
        label_b: str = "Snippet B",
    ) -> ComparisonResult:
        self._require_runtime()
        start = time.perf_counter()
        vecs, counts = self.embed_texts([code_a, code_b], batch_size=2)
        sim = float(np.clip(np.dot(vecs[0], vecs[1]), -1.0, 1.0))

        # Shared concepts above a mild relative ranking
        concept_vecs = self._ensure_concept_vecs()
        top_a = set(int(i) for i in np.argsort(concept_vecs @ vecs[0])[::-1][:4])
        top_b = set(int(i) for i in np.argsort(concept_vecs @ vecs[1])[::-1][:4])
        shared = [CONCEPT_CATALOG[i][0] for i in sorted(top_a & top_b)]

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        schemas = importlib.import_module("src.schemas")
        return schemas.ComparisonResult(
            model_name=self.model_name,
            cosine_similarity=round(sim, 4),
            similarity_band=similarity_to_band(sim),
            label=label,
            shared_concepts=shared,
            token_count_a=counts[0],
            token_count_b=counts[1],
            is_truncated=(counts[0] > self.max_length or counts[1] > self.max_length),
            latency_ms=latency_ms,
            unified_diff=build_unified_diff(code_a, code_b, label_a=label_a, label_b=label_b),
        )
