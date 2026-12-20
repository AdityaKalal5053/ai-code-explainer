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

| Suite | Result | Details |
| :--- | :---: | :--- |
| **`pytest -m "not live" -v`** | **41 passed in 15.38s** | All unit, `HF_HOME` config, orchestrator, mocked GenAI, Pydantic hot-reload regression, SQLite, ReportLab PDF, ML, and real `unixcoder-base-nine` DL integration tests passed. |
| **`ruff check .`** | **Passed** | Zero lint errors across all source, script, page, and test files. |
| **`scripts/verify_setup.py`** | **Passed** | 15/15 packages OK; 6/6 dataset/model/index artifacts OK locally. |
| **Live Gemini API check** | **SKIPPED** | `GEMINI_API_KEY` not configured (no fake outputs generated). |
| **Live Supabase DB check** | **SKIPPED** | `SUPABASE_URL` / `SUPABASE_KEY` not configured (SQLite fallback verified). |

## 4. Test Matrix Breakdown

| File | Scope | Tests | What Is Verified |
| :--- | :--- | :---: | :--- |
| `tests/unit/test_config.py` | Config / Portability | 5 | Explicit `HF_HOME` env override precedence, existing Windows `D:\hf_cache` selection, fallback when Windows cache path is absent, POSIX fallback to `~/.cache/huggingface`, and `get_settings()` default behavior. |
| `tests/unit/test_validators.py` | Security & Input | 7 | Rejects empty/binary/oversized inputs, short-snippet warnings, UTF-8 upload decoding, `</user_code>` prompt-delimiter escaping, prompt validation. |
| `tests/unit/test_schema_compatibility.py` | Schema Regression | 3 | Reproduces Streamlit hot-reload Pydantic class-identity mismatch; confirms strict re-validation, SQLite/PDF/MD/JSON round-trip, cached `MLEngine` reload safety, and continued rejection of invalid types. |
| `tests/unit/test_static_analysis.py` | Static / AST | 4 | Python `ast` + `radon` metrics, safe `SyntaxError` handling, bare `except`, mutable defaults, `eval()`, nesting depth, recursion hint, SQL `SELECT *`, JS heuristics. |
| `tests/unit/test_ml_engine.py` | ML (`scikit-learn`) | 8 | Predictions across Python, JS, Java, SQL, Go, Rust, HTML/CSS; probability sum ≤ 1; finite latency; quality score bounds & clean > broken ordering. |
| `tests/unit/test_repository_sqlite.py` | Persistence | 2 | Full CRUD (insert, list, language/risk/search filter, get, delete), comparisons, chat sessions/messages, quiz attempts, feedback logging. |
| `tests/unit/test_genai_engine.py` | GenAI (Mocked) | 5 | Honest `GenAINotConfiguredError` when key missing; Pydantic parsing of explanation, quiz, conversion, code gen, chat context; prompt delimiter presence; HTTP `429` error mapping. |
| `tests/unit/test_report_generator.py` | Exports | 3 | JSON round-trip, Markdown section integrity, valid PDF header (`%PDF`) & size > 5 KB. |
| `tests/integration/test_orchestrator.py` | Pipeline | 2 | Full offline pipeline (`ML + Static + ML Quality`) and mocked GenAI Python patch cross-verification via `ast.parse()`. |
| `tests/integration/test_dl_engine.py` *(slow)* | DL (`UniXcoder`) | 2 | Real CPU load from `D:\hf_cache` (`local_files_only=True`), 768-d L2-normalized vectors, binary-search vs. SQL similarity ordering, top-1 retrieval ≥ 0.85, >512-token truncation detection. |

*Total non-live tests: **41** (`5 + 7 + 3 + 4 + 8 + 2 + 5 + 3 + 2 + 2 = 41`).*

## 5. Measured ML & DL Benchmarks

### ML — Model 1: Programming Language Classifier (10 Classes, 1,200 rows)
- **Selected:** `CalibratedLinearSVC` (dual `char_wb` + code-token `TfidfVectorizer`)
- **5-Fold StratifiedGroupKFold CV Macro-F1:** `0.8808` (± `0.0882`) *(conservative generalization estimate)*
- **Single 4-fold archetype hold-out (300 rows):** Accuracy `1.0000`, Macro-F1 `1.0000`
- **Comparison:** `LogisticRegression` `0.8560`, `ComplementNB` `0.7384`

### ML — Model 2: Code Quality Estimator (Rubric Target, 1,200 rows)
- **Selected:** `GradientBoostingRegressor`
- **5-Fold GroupKFold CV:** MAE `2.638`, R² `0.8509`
- **Hold-out (300 unseen-archetype rows):** MAE `2.154`, RMSE `3.580`, R² `0.9162`
- **Comparison:** `RandomForestRegressor` CV MAE `2.785`, `Ridge` CV MAE `3.731`

### DL — `microsoft/unixcoder-base-nine` (CPU-Only)
- **Indexed corpus:** 72 patterns/anti-patterns + 16 NL concepts (`768-d` vectors)
- **Measured single-snippet CPU inference:** `131.74 ms`
- **Corpus embedding build time:** `7.88 s`
- **Disk cache size (`D:\hf_cache`):** `~481.8 MB`
