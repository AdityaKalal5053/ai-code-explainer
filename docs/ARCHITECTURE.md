# Architecture & Engineering Design Notes

## 1. Layered Design

AI Code Explainer follows a strict separation of concerns across four layers:

1. **Presentation (`app.py`, `pages/*.py`, `src/ui_helpers.py`)**
   - Multi-page Streamlit UI containing layout, Plotly visualizations, and user interaction only.
   - Zero ML training, SQL queries, or prompt construction embedded in page scripts.
2. **Orchestration & Services (`src/orchestrator.py`, `src/validators.py`, `src/config.py`, `src/report_generator.py`)**
   - Validates and normalizes untrusted input before any engine sees it.
   - Coordinates enabled engines and merges outputs into a typed Pydantic `AnalysisResult`.
   - Runs **local cross-verification** on GenAI-suggested Python patches/refactors (`ast.parse`, static metric deltas, UniXcoder cosine similarity when loaded).
3. **Analysis Engines (Independent & Composable)**
   - `src/static_analysis.py` — Deterministic Python `ast` + `radon` metrics and documented non-Python regex/brace heuristics.
   - `src/ml_engine.py` — Trained `scikit-learn` TF-IDF 10-language classifier (`CalibratedLinearSVC`) and structural quality regressor (`GradientBoostingRegressor`).
   - `src/dl_engine.py` — Pretrained `microsoft/unixcoder-base-nine` running on CPU with `torch.no_grad()`, attention-masked mean pooling, L2-normalized 768-d embeddings, and cosine similarity against a precomputed `.npz` pattern index.
   - `src/genai_engine.py` — Optional Google `google-genai` SDK wrapper enforcing Pydantic structured JSON schemas, prompt-injection delimiters, retry/backoff, and honest offline errors.
4. **Persistence (`src/repository.py`, `sql/schema.sql`)**
   - Abstract `HistoryRepository` interface implemented by `SupabaseRepository` (production PostgreSQL) and `SQLiteRepository` (local development fallback).
   - Storage mode is always surfaced transparently in the sidebar and page headers.

## 2. Key Architectural Decisions

- **No code execution:** User code is strictly parsed (`ast.parse`) or tokenized—never passed to `eval`, `exec`, or `subprocess`.
- **Safe transformer loading:** `AutoModel.from_pretrained(..., trust_remote_code=False)` on CPU avoids arbitrary remote code execution and unnecessary GPU/CUDA bloat.
- **Why `microsoft/unixcoder-base-nine`:** Same compact ~125M RoBERTa footprint (~500 MB) as `unixcoder-base`, while natively covering 6 of our 10 target languages (`Python`, `JavaScript`, `Java`, `Go`, `C`, `C++`). The remaining 4 (`TypeScript`, `Rust`, `SQL`, `HTML/CSS`) are explicitly labeled zero-shot in both the UI and Language Support Matrix.
- **Pure-Python PDF reports:** ReportLab + Matplotlib PNGs avoid GTK/Cairo/Chromium runtime failures on Windows while keeping Plotly for interactive dashboard charts in Streamlit.
- **Honest leak-free ML validation:** `scripts/train_ml_models.py` groups splits by `archetype_id` (`StratifiedGroupKFold` / `GroupKFold`) so style variants of the same program never leak across train and test sets.
