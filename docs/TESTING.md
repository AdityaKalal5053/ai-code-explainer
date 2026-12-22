# Testing & Verification Documentation

## 1. Test Environment
- **OS:** Windows (CPU-only: Intel Core i5-10210U, 16 GB RAM, Intel UHD Graphics)
- **Python Environment:** Python `3.11.18` (verified in `D:\conda_envs\ai-code-explainer\python.exe`; portable `venv` commands shown below)
- **Hugging Face Cache:** `D:\hf_cache` on this machine (`microsoft/unixcoder-base-nine`, ~481.8 MB; defaults cross-platform to `~/.cache/huggingface` when `D:\hf_cache` does not exist)
- **Credentials State:** Neither `GEMINI_API_KEY` nor `SUPABASE_URL`/`SUPABASE_KEY` configured during local verification (tested in Offline / Local SQLite Fallback mode; Gemini client contract tested via mocks).

## 2. How to Run Tests

Activate your virtual environment (`.venv`) or Conda environment (`D:\conda_envs\ai-code-explainer`) first, then run:

```bash
# Fast unit + offline integration tests (excludes slow DL & live API tests)
python -m pytest -m "not slow and not live" -v

# Full local test suite (includes real UniXcoder-base-nine CPU inference tests)
python -m pytest -m "not live" -v

# Linting & setup diagnostics
python -m ruff check .
python scripts/verify_setup.py

# Optional live API tests (run ONLY after adding GEMINI_API_KEY / SUPABASE creds to .env)
python scripts/verify_setup.py --check-live
```

*(On Windows without activating the Conda environment, replace `python` with `& "D:\conda_envs\ai-code-explainer\python.exe"`.)*

## 3. Recorded Automated Verification Results

> **Important scope note:** The **`94 passed`** result below is a **selected non-live/non-slow run** excluding the two benchmark-reading test files (`tests/unit/test_language_eval_benchmark.py` and `tests/unit/test_language_dataset.py`) and the two slow local DL tests. It is **not** a complete run of every test file in the repository.

| Suite | Result | Details |
| :--- | :---: | :--- |
| **Selected non-live/non-slow run (Checkpoint 3A)** | **94 passed, 0 failed** | `ENABLE_RUNTIME_DL=false pytest -m "not live and not slow" --ignore=tests/unit/test_language_eval_benchmark.py --ignore=tests/unit/test_language_dataset.py tests -q` (previously verified in Checkpoint 3A; covers unit, config, Cloud-Lite DL, language detection/features, ML contract, mocked GenAI, Pydantic hot-reload, SQLite, ReportLab PDF, and orchestrator tests). |
| **Slow local DL tests (`tests/integration/test_dl_engine.py`)** | *Not re-run post-E3* | `2` CPU `unixcoder-base-nine` tests previously passed before E3 promotion; excluded in Cloud-Lite runs. |
| **Benchmark-reading test files** | *Excluded in Checkpoint 3A* | `tests/unit/test_language_dataset.py` (`3` `def test_` functions) and `tests/unit/test_language_eval_benchmark.py` (`3` `def test_` functions) were excluded to leave the frozen OOD benchmark untouched during regression verification. |
| **Live Streamlit E3 verification (Checkpoint 6C)** | **PASS** | `https://ai-code-explainer-aditya.streamlit.app/`: Model Insights showed `CalibratedLinearSVC`, `45 / 420`, `95.56%`, `0.9415`; Analyze Code auto-detected `add_numbers` + `print()` as `Python` via `ml` (`75.8%`), no errors. |
| **`ruff check .`** | **Passed** | Zero lint errors across all source, script, page, and test files (Checkpoint 3A). |
| **Live Gemini API check** | **SKIPPED** | `GEMINI_API_KEY` not configured (no fake outputs generated). |
| **Live Supabase DB check** | **SKIPPED** | `SUPABASE_URL` / `SUPABASE_KEY` not configured (SQLite fallback verified). |

## 4. Test Matrix Breakdown (`def test_` Function Counts)

| File | Scope | `def test_` | What Is Verified |
| :--- | :--- | :---: | :--- |
| `tests/unit/test_config.py` | Config / Cloud-Lite | 7 | `HF_HOME` override precedence & cross-platform fallback, `ENABLE_RUNTIME_DL` resolution, `get_settings()` defaults. |
| `tests/unit/test_validators.py` | Security & Input | 7 | Rejects empty/binary/oversized inputs, short-snippet warnings, UTF-8 upload decoding, `</user_code>` prompt-delimiter escaping, prompt validation. |
| `tests/unit/test_schema_compatibility.py` | Schema Regression | 3 | Streamlit hot-reload Pydantic class-identity mismatch, strict re-validation, SQLite/PDF/MD/JSON round-trip, cached `MLEngine` reload safety. |
| `tests/unit/test_static_analysis.py` | Static / AST | 4 | Python `ast` + `radon` metrics, safe `SyntaxError` handling, bare `except`, mutable defaults, `eval()`, nesting depth, recursion hint, SQL `SELECT *`, JS heuristics. |
| `tests/unit/test_ml_engine.py` | ML (`scikit-learn`) | 5 | Artifact-agnostic language prediction contract, probability validity, finite latency, quality score bounds & clean > broken ordering. |
| `tests/unit/test_language_detection.py` | Phase 1 Refinement & Exports | 15 | Direct E3 ML detection, conservative low-confidence AST refinement, triple-quoted string safety, non-Python false-positive guards, Markdown/PDF export resolution labeling, SQLite history round-trip. |
| `tests/unit/test_language_features.py` | E3 Feature Pipeline | 6 | Static AST/source equivalence of `src/language_features.py` (77 patterns, Python AST string masking) and synthetic behavioral tests *(dynamic parity vs. executed Stage 2B-3B script remains explicitly DEFERRED)*. |
| `tests/unit/test_dl_engine_cloud_lite.py` | Cloud-Lite DL | 3 | Disabled runtime DL behavior without `torch`/`transformers`, honest status reporting, graceful skip. |
| `tests/unit/test_repository_sqlite.py` | Persistence | 2 | Full CRUD (insert, list, language/risk/search filter, get, delete), comparisons, chat sessions/messages, quiz attempts, feedback logging. |
| `tests/unit/test_genai_engine.py` | GenAI (Mocked) | 5 | Honest `GenAINotConfiguredError` when key missing; Pydantic parsing of explanation, quiz, conversion, code gen, chat context; prompt delimiter presence; HTTP `429` error mapping. |
| `tests/unit/test_report_generator.py` | Exports | 3 | JSON round-trip, Markdown section integrity, valid PDF header (`%PDF`) & size > 5 KB. |
| `tests/integration/test_orchestrator.py` | Pipeline | 3 | Full offline pipeline (`ML + Static + ML Quality`), Cloud-Lite DL skip, and mocked GenAI Python patch cross-verification via `ast.parse()`. |
| `tests/unit/test_language_dataset.py` *(excluded in 3A)* | Dataset Hygiene | 3 | Stage 2B-1 standalone 300-row dataset validation and overlap checks. |
| `tests/unit/test_language_eval_benchmark.py` *(excluded in 3A)* | Frozen Benchmark | 3 | Stage 2A benchmark schema & overlap validation. |
| `tests/integration/test_dl_engine.py` *(slow)* | DL (`UniXcoder`) | 2 | Real CPU load from `HF_HOME` (`local_files_only=True`), 768-d L2-normalized vectors, similarity ordering, top-1 retrieval ≥ 0.85, >512-token truncation detection. |

*Total `def test_` definitions in repository: **71** across 15 files (parametrized expansion produces **94** test cases in the selected Checkpoint 3A run excluding the 2 benchmark-reading files and 2 slow DL tests).*

## 5. Measured ML & DL Benchmarks

### ML — Model 1: Programming Language Classifier (Promoted E3, 10 Classes)
- **Selected:** `E3 + CalibratedLinearSVC` (`src/language_features.py`: char/token TF-IDF + 77 regex cues + Python AST string masking)
- **Training set (`combined_420`):** `420` rows (`42`/language, `0` exact normalized duplicates; `300` from `data/language_detection_samples.csv` + `120` clean rows from `data/code_dataset.csv`)
- **Stage 2B-3B Track B (`3×5-fold StratifiedGroupKFold`, 415 same-language clusters):** Macro-F1 **`0.9415 ± 0.0280`** (`new_300` slice: `0.9216`, `legacy_clean_120` slice: `0.9917`; log-loss `0.3909`, Brier `0.1467`)
- **Stage 2B-4A frozen OOD benchmark (45 labeled + 4 ambiguous cases):**
  - Raw ML: **`43/45 (95.56%)`** accuracy, macro-F1 **`0.9519`**, log-loss `0.2837`, Brier `0.0919`
  - Phase 1 refined: **`44/45 (97.78%)`** accuracy, macro-F1 **`0.9689`**, `4/4` ambiguous marked uncertain
- **Historical legacy baseline (pre-E3, `scripts/train_ml_models.py`):** 5-fold `StratifiedGroupKFold` CV macro-F1 `0.8808 ± 0.0882` on `1,200` rows (157 exact duplicates). *(Note: running `scripts/train_ml_models.py` directly can overwrite the promoted E3 `language_classifier.joblib` and `ml_metrics.json`.)*

### ML — Model 2: Code Quality Estimator (Rubric Target, 1,200 rows)
- **Selected:** `GradientBoostingRegressor`
- **5-Fold GroupKFold CV:** MAE `2.638`, R² `0.8509`
- **Hold-out (300 unseen-archetype rows):** MAE `2.154`, RMSE `3.580`, R² `0.9162`
- **Comparison:** `RandomForestRegressor` CV MAE `2.785`, `Ridge` CV MAE `3.731`

### DL — `microsoft/unixcoder-base-nine` (Local CPU-Only)
- **Indexed corpus:** 72 patterns/anti-patterns + 16 NL concepts (`768-d` vectors)
- **Measured cold CPU model load:** `327.39 s`
- **Measured warm single-snippet CPU inference:** `131.74 ms`
- **Corpus embedding build time:** `7.88 s`
- **Disk cache size (`D:\hf_cache`):** `~481.8 MB`
