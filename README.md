# AI Code Explainer

A modular, multi-paradigm AI platform built with **Python**, **Streamlit**, **Scikit-learn**, **PyTorch + Hugging Face (`microsoft/unixcoder-base-nine`)**, **Google Gemini (`google-genai`)**, **Supabase PostgreSQL** (with **SQLite** local fallback), **Plotly**, and **ReportLab**.

Helps developers and learners **understand, debug, analyze, compare, optimize, convert, and learn** programming code — with **zero fake outputs** and full **Offline Mode** support when no API key is configured.

---

## Key Capabilities

### Core Features (Verified & Tested)
1. **Programming Language Detection (ML):** 10-language `scikit-learn` TF-IDF + `CalibratedLinearSVC` classifier with top-3 probability bars and low-confidence warnings.
2. **Static / AST Metrics & Checks:** Full Python `ast` + `radon` metrics (cyclomatic complexity, Maintainability Index, Halstead volume, nesting depth, bare `except`, mutable defaults, recursion hint) plus safe regex/brace heuristics for non-Python languages. **User code is never executed.**
3. **Code Quality Analysis & Scoring (ML):** `GradientBoostingRegressor` predicting 0–100 quality scores & risk bands from structural features against a transparently documented engineering rubric.
4. **Semantic Pattern & Anti-Pattern Retrieval (DL):** Pretrained `microsoft/unixcoder-base-nine` 768-d embeddings running locally on CPU (~132 ms/snippet) to match code against 72 curated algorithms, patterns, data structures, and anti-patterns + 16 zero-shot NL↔PL concept tags.
5. **Code-to-Code Semantic Comparison (DL):** Side-by-side cosine similarity gauge, shared concepts, and unified diff for clone detection and refactor verification.
6. **Code Explanation & Line-by-Line Walkthrough (GenAI):** Structured Pydantic JSON explanations from Gemini *(requires `GEMINI_API_KEY`)*.
7. **Bug Detection & Patch Suggestions (Static + GenAI):** Offline Python AST checks + Gemini root-cause audit with local `ast.parse()` cross-verification on suggested Python fixes.
8. **Optimization & Refactoring Suggestions (GenAI + DL + Static Delta):** Actionable suggestions with automatic local complexity/similarity checks.
9. **Time & Space Complexity Analysis:** Offline loop/recursion indicators + Gemini Big-O reasoning.
10. **Beginner-Friendly Learning Mode:** Working `Beginner` vs. `Developer` prompt & glossary toggle.
11. **Summarization & Documentation Generation:** Executive summary, input/output docs, and idiomatic docstrings.
12. **Persistent History, Reports & Dashboards:** Supabase PostgreSQL (or local SQLite fallback), search/filter/delete, downloadable **PDF**, **Markdown**, and **JSON** reports, and live **Plotly** dashboards.

### Stretch AI Tools (`pages/3_AI_Tools.py`)
13. **Code Converter** across 10 languages (with local Python syntax & DL similarity verification).
14. **Context-Aware AI Coding Assistant Chatbot** (grounded in active snippet & persisted to DB).
15. **Interactive Programming Quizzes** (Gemini MCQs + **deterministic Python grading** + score tracking).
16. **Natural-Language Code Generator** (with one-click handoff to the full analyzer).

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

## Honest Offline Mode (No API Key Required)

You can run the full application right after installation **without** any Gemini or Supabase credentials:
- **Required local artifact build on a fresh clone:** `models/*.joblib` and `models/pattern_embeddings.npz` are generated locally and intentionally excluded from Git. Run `scripts/train_ml_models.py` and `scripts/build_pattern_index.py` once after installing dependencies (the app still starts gracefully in Static-only mode without them). First-time UniXcoder setup downloads `~482 MB` from Hugging Face Hub into `HF_HOME` (default: `D:\hf_cache` if it exists on Windows, otherwise `~/.cache/huggingface`).
- **Works immediately offline (after local artifact build):** ML Language Detection, Static/AST Metrics, ML Quality Scoring, UniXcoder DL Semantic Matching & Code Comparison, SQLite History, Plotly Dashboard, Model Insights, and PDF/MD/JSON Exports.
- **Requires `GEMINI_API_KEY`:** Generative AI tabs & Stretch AI Tools show clear setup instructions (no fake responses).
- **Optional Supabase:** Add `SUPABASE_URL` & `SUPABASE_KEY` (`anon` key only) to switch automatically from **Local SQLite Fallback** to **Supabase PostgreSQL**.

Full step-by-step guide: [`docs/SETUP_GEMINI_SUPABASE.md`](docs/SETUP_GEMINI_SUPABASE.md).

---

## Quick Start (Windows / Conda)

```powershell
# 1. Create Python 3.11 environment (placed on D: if C: space is tight)
conda create -y --prefix D:\conda_envs\ai-code-explainer --override-channels -c conda-forge python=3.11 pip

# 2. Install CPU-only PyTorch first (keeps disk footprint compact)
& "D:\conda_envs\ai-code-explainer\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3. Install project & dev dependencies
& "D:\conda_envs\ai-code-explainer\python.exe" -m pip install -r requirements-dev.txt

# 4. Configure environment (optional API keys)
Copy-Item .env.example .env

# 5. Required on a fresh clone: generate local ML & DL artifacts
#    (Binary .joblib and .npz artifacts are intentionally excluded from Git.)
#    Note: build_pattern_index.py downloads microsoft/unixcoder-base-nine (~482 MB)
#    from Hugging Face Hub on first run (internet required once; cached in HF_HOME).
& "D:\conda_envs\ai-code-explainer\python.exe" scripts/train_ml_models.py
& "D:\conda_envs\ai-code-explainer\python.exe" scripts/build_pattern_index.py

#    (Optional) Only needed if you want to regenerate the committed CSV datasets:
# & "D:\conda_envs\ai-code-explainer\python.exe" scripts/build_dataset.py
# & "D:\conda_envs\ai-code-explainer\python.exe" scripts/build_patterns_csv.py

# 6. Verify setup & run app
& "D:\conda_envs\ai-code-explainer\python.exe" scripts/verify_setup.py
& "D:\conda_envs\ai-code-explainer\python.exe" -m streamlit run app.py
```

---

## Real Measured Model Benchmarks

- **ML Language Classifier (`CalibratedLinearSVC`):** 5-fold `StratifiedGroupKFold` CV macro-F1 **`0.8808 ± 0.0882`** across 1,200 archetype-grouped snippets (`10` languages). Single 4-fold hold-out (300 rows): `1.0000` accuracy / macro-F1 *(report CV score as the conservative estimate)*.
- **ML Quality Estimator (`GradientBoostingRegressor`):** 5-fold `GroupKFold` CV MAE **`2.638`**, R² **`0.8509`**; Hold-out MAE **`2.154`**, RMSE **`3.580`**, R² **`0.9162`** *(trained on documented rubric target — see [`data/DATASET_CARD.md`](data/DATASET_CARD.md))*.
- **DL Semantic Encoder (`microsoft/unixcoder-base-nine`, CPU):** `768-d` embeddings over 72 curated patterns + 16 NL concepts; measured single-snippet CPU inference **`131.74 ms`**.

---

## Testing & Linting

```powershell
& "D:\conda_envs\ai-code-explainer\python.exe" -m pytest -m "not live" -v   # 36 passed
& "D:\conda_envs\ai-code-explainer\python.exe" -m ruff check .               # All checks passed
```

See [`docs/TESTING.md`](docs/TESTING.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for full details.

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
tests/                      # Unit & integration test suites
docs/                       # Setup guide, architecture notes, testing report & PDF report
```

## Security Notes
- Zero execution (`eval`, `exec`, `subprocess`) of user-submitted code.
- Pretrained Hugging Face model loaded strictly with `trust_remote_code=False`.
- Untrusted user code wrapped in `<user_code>` delimiters before Gemini prompts.
- Secrets loaded exclusively from `.env` / `st.secrets` / ephemeral session input (never committed).
- Supabase `service_role` keys are never used in client code; RLS is enabled on all tables.
