# AI Code Explainer

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-learn](https://img.shields.io/badge/ML-Scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![PyTorch CPU](https://img.shields.io/badge/DL-PyTorch%20CPU%20%2B%20UniXcoder--nine-EE4C2C?logo=pytorch&logoColor=white)](https://huggingface.co/microsoft/unixcoder-base-nine)
[![Tests](https://img.shields.io/badge/Tests-94%20passed%20(selected%20non--live%2Fnon--slow)-16A34A)](docs/TESTING.md)
[![Lint](https://img.shields.io/badge/Ruff-All%20checks%20passed-2563EB)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F172A)](LICENSE)

A modular, multi-paradigm AI platform for **understanding, debugging, analyzing, comparing, optimizing, and learning programming code**—designed with real, independently testable components across **Static/AST Analysis**, **Machine Learning**, **Deep Learning**, and optional **Generative AI**.

> **Live Demo & Honest Status Notice:** Live Cloud-Lite deployment: **[ai-code-explainer-aditya.streamlit.app](https://ai-code-explainer-aditya.streamlit.app/)** (runs Static AST, promoted E3 ML models, Report Exports, and ephemeral Local SQLite Fallback with `ENABLE_RUNTIME_DL=false`). UniXcoder Deep Learning runs in **full local DL setups** via `requirements-dl.txt` and is disabled on Streamlit Community Cloud. Neither `GEMINI_API_KEY` nor Supabase credentials are configured in the default environment, so Gemini-powered and cloud Supabase features remain unavailable until you add your own credentials. **No fake AI outputs are ever generated.**

---

## Project Overview

Learners and developers often juggle separate tools to inspect unfamiliar snippets, diagnose bugs, measure code quality, and verify refactors. **AI Code Explainer** brings these workflows into a single Streamlit multi-page application backed by strict input validation, zero execution of user-submitted code, leak-free ML evaluation, CPU-friendly transformer inference, and dual-mode persistence.

### Technology Stack

| Layer | Technologies | Purpose |
| :--- | :--- | :--- |
| **UI & Visualization** | Streamlit, Plotly, Pygments | Multi-page interactive web app, dashboards, syntax highlighting |
| **Data Processing** | Pandas, NumPy, Pydantic v2 | Dataset pipelines, numeric features, strict schema validation |
| **Static / AST Analysis** | Python `ast`, `radon`, safe regex | Objective metrics, cyclomatic complexity, Maintainability Index, Python syntax & smell checks |
| **Machine Learning (ML)** | Scikit-learn, Joblib | Trained 10-language classifier (`CalibratedLinearSVC`) & quality regressor (`GradientBoostingRegressor`) |
| **Deep Learning (DL)** | PyTorch (CPU), Hugging Face `transformers` | Pretrained `microsoft/unixcoder-base-nine` 768-d embeddings for pattern retrieval & code comparison |
| **Generative AI (Optional)** | Google `google-genai` SDK | Structured JSON explanations, bug audits, optimizations, Big-O reasoning, docs & stretch AI tools |
| **Persistence** | Supabase (PostgreSQL + RLS), SQLite | Production cloud DB schema with automatic local SQLite fallback |
| **Reporting** | ReportLab, Matplotlib | Pure-Python PDF, Markdown, and JSON report generation with embedded charts |
| **Quality & Testing** | pytest, Ruff, Black | Unit/integration/regression tests, linting, and code formatting |

---

## Features by Current Status

### 1. Verified Locally Offline *(no API keys required after local artifact build)*
- **Programming Language Detection (ML):** 10-language promoted E3 `scikit-learn` classifier (`CalibratedLinearSVC` with char/token TF-IDF + 77 regex syntax indicators + Python AST string masking) with top-3 probability bars and conservative low-confidence AST refinement that preserves raw ML predictions.
- **Static / AST Metrics & Checks:** Full Python `ast` + `radon` metrics (LOC/SLOC, cyclomatic complexity, Maintainability Index, Halstead volume, nesting depth, bare `except`, mutable defaults, recursion hint) plus safe regex/brace heuristics for non-Python languages. **User code is never executed.**
- **Code Quality Analysis & Scoring (ML):** `GradientBoostingRegressor` predicting 0–100 quality scores and risk bands from structural features against a documented engineering rubric.
- **Semantic Pattern & Anti-Pattern Retrieval (DL):** Pretrained `microsoft/unixcoder-base-nine` 768-d embeddings running locally on CPU (`131.74 ms` warm single-snippet benchmark) against 72 curated algorithms, patterns, data structures, and anti-patterns + 16 zero-shot NL↔PL concept tags.
- **Code-to-Code Semantic Comparison (DL):** Side-by-side cosine similarity gauge, shared concepts, and unified diff for clone detection and refactor verification.
- **Local History, Dashboards & Report Exports:** Search/filter/delete history stored in SQLite fallback, live Plotly analytics dashboard, Model Insights page, and downloadable **PDF**, **Markdown**, and **JSON** reports.

### 2. Implemented — Requires `GEMINI_API_KEY` *(currently not configured; mocked tests passed)*
- **Code Explanation & Line-by-Line Walkthrough:** Structured Pydantic JSON explanations tailored to `Beginner` vs. `Developer` learning mode.
- **Bug Detection & Patch Suggestions:** Root-cause audit and proposed fixes with local Python `ast.parse()` cross-verification.
- **Optimization & Refactoring Suggestions:** Actionable suggestions with automatic local complexity/similarity checks when Python/DL are available.
- **Time & Space Complexity Analysis:** Big-O time/space reasoning paired with offline loop/recursion indicators.
- **Summarization & Documentation Generation:** Executive summaries, parameter/return docs, and idiomatic docstrings.
- **Stretch AI Tools (`pages/3_AI_Tools.py`):** Code Converter (10 languages), Context-Aware AI Coding Assistant Chatbot, Interactive Programming Quizzes (with **deterministic Python grading**), and Natural-Language Code Generator.

### 3. Optional Supabase PostgreSQL Integration *(currently not configured)*
- Full PostgreSQL schema with foreign keys, JSONB columns, indexes, and Row Level Security enabled in [`sql/schema.sql`](sql/schema.sql).
- Automatic switch from **Local SQLite Fallback** to **Supabase PostgreSQL** once `SUPABASE_URL` and `SUPABASE_KEY` (`anon` / publishable key only) are configured in `.env` or `st.secrets`.

---

## Application Screenshots

| Home Page (Overview & Live System Status) | Analyze Code — DL Semantic (UniXcoder) Tab |
| :---: | :---: |
| ![Home Page](docs/screenshots/01_home_page.png) | ![Analyze Code DL Semantic Tab](docs/screenshots/02_analyze_dl_semantic.png) |
| **Analytics Dashboard (Live SQLite Metrics & Risk Donut)** | **Model Insights — ML Evaluation & Confusion Matrix** |
| ![Analytics Dashboard](docs/screenshots/03_analytics_dashboard.png) | ![Model Insights ML Evaluation](docs/screenshots/04_model_insights.png) |

*All screenshots were captured from the live local Streamlit app running in Offline / Local SQLite Fallback mode (`GEMINI_API_KEY` not configured). The high latency readout in the `Analyze Code` capture (`30,428 ms`) reflects cold model initialization during that browser session.*

---

## Language Support Matrix

| Language | ML Detection | Static Metrics | Local Syntax Check | ML Quality Score | DL (`unixcoder-base-nine`) | GenAI *(API key)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Python** | Full (10-class) | **Full (`ast` + `radon`)** | **Full (`ast.parse`)** | **Full (primary)** | **Pretrained (native)** | Full |
| **JavaScript** | Full (10-class) | Heuristic | Not local | Heuristic features | **Pretrained (native)** | Full |
| **Java** | Full (10-class) | Heuristic | Not local | Heuristic features | **Pretrained (native)** | Full |
| **Go** | Full (10-class) | Heuristic | Not local | Heuristic features | **Pretrained (native)** | Full |
| **C** | Full (10-class) | Heuristic | Not local | Heuristic features | **Pretrained (native)** | Full |
| **C++** | Full (10-class) | Heuristic | Not local | Heuristic features | **Pretrained (native)** | Full |
| **TypeScript** | Full (10-class) | Heuristic | Not local | Heuristic features | Zero-shot (JS-adjacent) | Full |
| **Rust** | Full (10-class) | Heuristic | Not local | Heuristic features | Zero-shot | Full |
| **SQL** | Full (10-class) | Basic (clauses) | Not local | Basic (cautionary) | Zero-shot | Full |
| **HTML/CSS** | Full (10-class) | Basic (tags/rules) | Not local | Basic (cautionary) | Zero-shot | Full |

---

## Installation & Quick Start

This project supports two clean installation profiles:

- **Cloud-Lite (default `requirements.txt`, recommended for Streamlit Community Cloud free tier):** Includes Static AST, the two compact `scikit-learn` ML artifacts (`models/language_classifier.joblib` and `models/quality_estimator.joblib`, serialized with `scikit-learn 1.9.1` on Python 3.11), the curated pattern corpus browser (`data/code_patterns.csv`), Dashboards, PDF/Markdown/JSON export, and optional Gemini/Supabase integrations. `torch` and `transformers` are **omitted** so builds stay fast and within free-tier RAM limits.
- **Full Local DL (`requirements-dl.txt`, optional):** Adds CPU-only PyTorch, Hugging Face `transformers`, and the local `microsoft/unixcoder-base-nine` pattern index (`models/pattern_embeddings.npz`, kept local and excluded via `.gitignore`).

> **First-Time DL Download Note:** `scripts/build_pattern_index.py` downloads `microsoft/unixcoder-base-nine` (`~482 MB`) from Hugging Face Hub once and caches it in `HF_HOME` (default: `D:\hf_cache` on Windows if that folder already exists, otherwise `~/.cache/huggingface`).

### Option 1 — Cloud-Lite Setup (`venv`, Python 3.11 — matches Streamlit Cloud)

**Windows (PowerShell):**
```powershell
git clone https://github.com/AdityaKalal5053/ai-code-explainer.git
cd ai-code-explainer

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env

python scripts/verify_setup.py
python -m streamlit run app.py
```

**Linux / macOS (Bash/Zsh):**
```bash
git clone https://github.com/AdityaKalal5053/ai-code-explainer.git
cd ai-code-explainer

python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements-dev.txt
cp .env.example .env

python scripts/verify_setup.py
python -m streamlit run app.py
```

### Option 2 — Full Local DL Setup (Adds UniXcoder on CPU)

After activating your Python 3.11 environment and installing `requirements.txt` (or `requirements-dev.txt`), install CPU-only PyTorch first to avoid large CUDA downloads, then layer `requirements-dl.txt` and build the local index:

```bash
# Install CPU-only PyTorch first
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dl.txt

# Generate local DL embedding index (excluded from Git via .gitignore)
python scripts/build_pattern_index.py

# Optional: retrain promoted E3 language classifier ONLY (requires a fresh external backup dir)
# python scripts/train_language_classifier_e3.py --backup-dir <new_external_backup_dir>
#
# WARNING: scripts/train_ml_models.py trains the quality estimator AND the legacy baseline
# language classifier. Running it directly can replace the promoted E3
# models/language_classifier.joblib and models/ml_metrics.json.
# python scripts/train_ml_models.py
# python scripts/build_dataset.py
# python scripts/build_patterns_csv.py
```

### Option 3 — Conda Alternative (Windows Example)

```powershell
conda create -y --prefix D:\conda_envs\ai-code-explainer --override-channels -c conda-forge python=3.11 pip
conda activate D:\conda_envs\ai-code-explainer

python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt -r requirements-dl.txt
Copy-Item .env.example .env

python scripts/build_pattern_index.py
python scripts/verify_setup.py
python -m streamlit run app.py
```

### Streamlit Community Cloud Deployment (Cloud-Lite)

1. Select **Python 3.11** in Streamlit Community Cloud **Advanced Settings** and point the entry file to `app.py`.
2. Streamlit installs the lightweight `requirements.txt` automatically (no `torch` / `transformers`). Runtime UniXcoder is safely disabled by `ENABLE_RUNTIME_DL=auto` (or explicitly via `ENABLE_RUNTIME_DL = "false"` in **App Settings → Secrets**), so the app never downloads ~482 MB weights or hits free-tier RAM limits.
3. Optional integrations (**Gemini GenAI** and **Supabase PostgreSQL**) can be enabled in **App Settings → Secrets** using the keys shown in `.env.example`.
4. **Ephemeral SQLite Notice:** When Supabase is not configured on Streamlit Community Cloud, history falls back to `data/local_history.db`, which is **ephemeral** on cloud containers and resets whenever the app sleeps or redeploys. Configure Supabase PostgreSQL for persistent cloud history.

See [`docs/SETUP_GEMINI_SUPABASE.md`](docs/SETUP_GEMINI_SUPABASE.md) for optional Gemini API, Supabase PostgreSQL, `ENABLE_RUNTIME_DL`, and `HF_HOME` configuration.

---

## Real Measured Model Benchmarks

- **ML Language Classifier (`E3 + CalibratedLinearSVC`, promoted):** `3×5-fold StratifiedGroupKFold` CV (`combined_420`: 420 rows, 415 same-language clusters) macro-F1 **`0.9415 ± 0.0280`** (`new_300` slice: `0.9216`, `legacy_clean_120` slice: `0.9917`; log-loss `0.3909`, Brier `0.1467`). Stage 2B-4A frozen **45-case OOD benchmark** (+ 4 ambiguous): raw ML **`43/45 (95.56%)`**, macro-F1 **`0.9519`** (log-loss `0.2837`, Brier `0.0919`); Phase 1 refined **`44/45 (97.78%)`**, macro-F1 **`0.9689`**, `4/4` ambiguous marked uncertain. *(Historical legacy baseline prior to E3: `0.8808 ± 0.0882` CV on 1,200 rows containing 157 exact duplicates. Because the OOD set has 45 labeled cases—3–5 per non-Python language—1 case equals 2.22%.)*
- **ML Quality Estimator (`GradientBoostingRegressor`):** 5-fold `GroupKFold` CV MAE **`2.638`**, R² **`0.8509`**; hold-out MAE **`2.154`**, RMSE **`3.580`**, R² **`0.9162`** *(trained on a documented deterministic rubric — see [`data/DATASET_CARD.md`](data/DATASET_CARD.md))*.
- **DL Semantic Encoder (`microsoft/unixcoder-base-nine`, local CPU-only):** `768-d` embeddings over 72 curated patterns + 16 NL concepts; measured warm single-snippet CPU inference **`131.74 ms`**, cold CPU load **`327.39 s`** (`~481.8 MB` cached).

---

## Testing & Linting

```bash
# Previously verified selected non-live/non-slow run (excludes the 2 benchmark-reading files):
ENABLE_RUNTIME_DL=false python -m pytest -m "not live and not slow" \
  --ignore=tests/unit/test_language_eval_benchmark.py \
  --ignore=tests/unit/test_language_dataset.py tests -q   # 94 passed (0 failed)

python -m ruff check .                                    # All checks passed
```

The `94 passed` count is **not** the complete project test suite: it covers the selected non-live/non-slow run excluding `tests/unit/test_language_eval_benchmark.py` and `tests/unit/test_language_dataset.py` (3 `def test_` functions each) and the 2 slow local DL tests in `tests/integration/test_dl_engine.py`. Optional live Gemini/Supabase checks remain skipped until credentials are added to `.env`.

---

## Documentation & Reports

| Document | Description |
| :--- | :--- |
| [Project Report PDF](docs/AI_Code_Explainer_Project_Report.pdf) | 7-page polished report with architecture diagram, ML/DL charts, support matrix & embedded screenshots |
| [Architecture Notes](docs/ARCHITECTURE.md) | Layered system design, security decisions, and model selection rationale |
| [Gemini & Supabase Setup](docs/SETUP_GEMINI_SUPABASE.md) | Step-by-step configuration guide, `HF_HOME` setup & troubleshooting |
| [Testing Documentation](docs/TESTING.md) | Full test matrix, commands, measured benchmarks & honest live-check status |
| [Dataset Card](data/DATASET_CARD.md) | Provenance, schema, leak-free split strategy, rubric formula & limitations |
| [Supabase SQL Schema](sql/schema.sql) | PostgreSQL DDL, indexes, JSONB columns & RLS policy templates |
| [MIT License](LICENSE) | Open-source license terms |

---

## Project Structure

```text
app.py                      # Streamlit entry point & live overview
pages/                      # 6 multi-page app views (Core + Stretch + Insights)
src/                        # Modular Static, ML, DL, GenAI, DB, PDF & UI helpers
scripts/                    # Reproducible dataset, ML training, DL indexing & diagnostics
data/                       # code_dataset.csv, language_detection_samples.csv, code_patterns.csv, DATASET_CARD.md, samples
models/                     # ML .joblib models + JSON metrics; pattern_embeddings.npz local-only (.gitignore)
requirements.txt            # Lightweight Cloud-Lite dependencies (no torch/transformers)
requirements-dl.txt         # Optional local DL dependencies (CPU PyTorch + transformers)
sql/schema.sql              # Supabase PostgreSQL DDL + indexes + RLS templates
tests/                      # 71 def test_ functions across 15 files (see docs/TESTING.md for run scopes)
docs/                       # Setup guide, architecture notes, testing report, Phase 2 reports, screenshots & PDF report
```

## Security Notes
- Zero execution (`eval`, `exec`, `subprocess`) of user-submitted code.
- Pretrained Hugging Face model loaded strictly with `trust_remote_code=False`.
- Untrusted user code wrapped in `<user_code>` delimiters before Gemini prompts.
- Secrets loaded exclusively from `.env` / `st.secrets` / ephemeral session input (never committed).
- Supabase `service_role` keys are never used in client code; RLS is enabled on all tables.

## Limitations
- **Gemini features require an API key:** Not configured by default; live Gemini calls have not been run in this environment (verified via mocked contract tests only).
- **Supabase not configured by default:** Local runs persist to SQLite until project credentials are added. On Streamlit Community Cloud, SQLite storage (`data/local_history.db`) is **ephemeral** and resets on container sleep or redeploy.
- **Cloud-Lite DL mode:** Default `requirements.txt` omits `torch` and `transformers` to stay within Streamlit Community Cloud free-tier limits; live UniXcoder inference runs in full local setups via `requirements-dl.txt`, while the curated pattern corpus browser works everywhere.
- **Rubric-derived quality target:** The ML quality estimator approximates a documented static-quality rubric rather than proprietary production defect logs.
- **Non-Python static depth:** AST parsing and local syntax validation are Python-only; other languages use heuristics.
- **DL context & language coverage:** UniXcoder truncates inputs beyond 512 tokens (warning shown in UI) and operates zero-shot on TypeScript, Rust, SQL, and HTML/CSS.

## Roadmap
- Run live end-to-end verification against Gemini API and Supabase PostgreSQL once credentials are provisioned.
- Add Tree-sitter parsers for AST-level static metrics across non-Python languages.
- Add Supabase Auth integration for public multi-user deployments.
- Expand the reference pattern corpus and refresh full-width desktop screenshots.

## License
Released under the [MIT License](LICENSE).

## Author
**Aditya Kalal** — GitHub: [@AdityaKalal5053](https://github.com/AdityaKalal5053) · Repository: [ai-code-explainer](https://github.com/AdityaKalal5053/ai-code-explainer)
