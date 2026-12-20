# AI Code Explainer

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-learn](https://img.shields.io/badge/ML-Scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![PyTorch CPU](https://img.shields.io/badge/DL-PyTorch%20CPU%20%2B%20UniXcoder--nine-EE4C2C?logo=pytorch&logoColor=white)](https://huggingface.co/microsoft/unixcoder-base-nine)
[![Tests](https://img.shields.io/badge/Tests-41%20passed%20(non--live)-16A34A)](docs/TESTING.md)
[![Lint](https://img.shields.io/badge/Ruff-All%20checks%20passed-2563EB)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F172A)](LICENSE)

A modular, multi-paradigm AI platform for **understanding, debugging, analyzing, comparing, optimizing, and learning programming code**—designed with real, independently testable components across **Static/AST Analysis**, **Machine Learning**, **Deep Learning**, and optional **Generative AI**.

> **Honest Status Notice:** Neither `GEMINI_API_KEY` nor Supabase credentials are configured in the default repository environment. All local Static, ML, DL, SQLite History, Dashboard, and Report Export features run offline (after the one-time local artifact build below), while Gemini-powered and cloud Supabase features remain unavailable until you add your own credentials. **No fake AI outputs are ever generated.**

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
- **Programming Language Detection (ML):** 10-language `scikit-learn` TF-IDF + `CalibratedLinearSVC` classifier with top-3 probability bars and low-confidence warnings.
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

Binary model artifacts (`models/*.joblib` and `models/pattern_embeddings.npz`) are intentionally **excluded from Git**. Running `scripts/train_ml_models.py` and `scripts/build_pattern_index.py` is **required on a fresh clone** for full ML and DL functionality (the app still starts gracefully in Static-only mode without them).

> **First-Time Download Note:** `scripts/build_pattern_index.py` downloads `microsoft/unixcoder-base-nine` (`~482 MB`) from Hugging Face Hub once and caches it in `HF_HOME` (default: `D:\hf_cache` on Windows if that folder already exists, otherwise `~/.cache/huggingface`).

### Option 1 — Portable Setup (`venv`, Python 3.11)

**Windows (PowerShell):**
```powershell
git clone https://github.com/AdityaKalal5053/ai-code-explainer.git
cd ai-code-explainer

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install CPU-only PyTorch first to avoid large CUDA downloads
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt

Copy-Item .env.example .env

# Required on a fresh clone: generate local ML & DL artifacts
python scripts/train_ml_models.py
python scripts/build_pattern_index.py

# Optional: only needed to regenerate the committed CSV datasets
# python scripts/build_dataset.py
# python scripts/build_patterns_csv.py

python scripts/verify_setup.py
python -m streamlit run app.py
```

**Linux / macOS (Bash/Zsh):**
```bash
git clone https://github.com/AdityaKalal5053/ai-code-explainer.git
cd ai-code-explainer

python3.11 -m venv .venv
source .venv/bin/activate

# Install CPU-only PyTorch first
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt

cp .env.example .env

# Required on a fresh clone: generate local ML & DL artifacts
python scripts/train_ml_models.py
python scripts/build_pattern_index.py

python scripts/verify_setup.py
python -m streamlit run app.py
```

### Option 2 — Conda Alternative (Windows Example)

```powershell
conda create -y --prefix D:\conda_envs\ai-code-explainer --override-channels -c conda-forge python=3.11 pip
conda activate D:\conda_envs\ai-code-explainer

python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env

python scripts/train_ml_models.py
python scripts/build_pattern_index.py

python scripts/verify_setup.py
python -m streamlit run app.py
```

See [`docs/SETUP_GEMINI_SUPABASE.md`](docs/SETUP_GEMINI_SUPABASE.md) for optional Gemini API, Supabase PostgreSQL, and `HF_HOME` configuration.

---

## Real Measured Model Benchmarks

- **ML Language Classifier (`CalibratedLinearSVC`):** 5-fold `StratifiedGroupKFold` CV macro-F1 **`0.8808 ± 0.0882`** across 1,200 archetype-grouped snippets (`10` languages). Single 4-fold hold-out (300 rows): `1.0000` accuracy / macro-F1 *(use the 5-fold CV score as the conservative estimate)*.
- **ML Quality Estimator (`GradientBoostingRegressor`):** 5-fold `GroupKFold` CV MAE **`2.638`**, R² **`0.8509`**; hold-out MAE **`2.154`**, RMSE **`3.580`**, R² **`0.9162`** *(trained on a documented deterministic rubric — see [`data/DATASET_CARD.md`](data/DATASET_CARD.md))*.
- **DL Semantic Encoder (`microsoft/unixcoder-base-nine`, CPU):** `768-d` embeddings over 72 curated patterns + 16 NL concepts; measured warm single-snippet CPU inference **`131.74 ms`** (`~481.8 MB` cached).

---

## Testing & Linting

```bash
python -m pytest -m "not live" -v   # 41 passed in 15.38s
python -m ruff check .              # All checks passed
```

Optional live Gemini/Supabase checks remain skipped until credentials are added to `.env`.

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
data/                       # code_dataset.csv, code_patterns.csv, DATASET_CARD.md, samples
models/                     # Committed JSON metrics; .joblib & .npz generated locally (not in Git)
sql/schema.sql              # Supabase PostgreSQL DDL + indexes + RLS templates
tests/                      # Unit & integration test suites (41 non-live tests)
docs/                       # Setup guide, architecture notes, testing report, screenshots & PDF report
```

## Security Notes
- Zero execution (`eval`, `exec`, `subprocess`) of user-submitted code.
- Pretrained Hugging Face model loaded strictly with `trust_remote_code=False`.
- Untrusted user code wrapped in `<user_code>` delimiters before Gemini prompts.
- Secrets loaded exclusively from `.env` / `st.secrets` / ephemeral session input (never committed).
- Supabase `service_role` keys are never used in client code; RLS is enabled on all tables.

## Limitations
- **Gemini features require an API key:** Not configured by default; live Gemini calls have not been run in this environment (verified via mocked contract tests only).
- **Supabase not configured by default:** Local runs persist to SQLite until project credentials are added.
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
