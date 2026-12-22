# Configuration Guide — Enabling Gemini API & Supabase PostgreSQL

> **Current Default Status:** Neither a **Gemini API key** nor **Supabase credentials** are configured by default. Both integrations are **optional**.

Out of the box (using the committed ML artifacts, or after optional local DL setup), **AI Code Explainer** runs cleanly in **Offline / Local Development Mode** with **zero API keys**:
- Static / AST analysis (`ast`, `radon`, heuristics) ✅
- ML Language Detection (10 languages, promoted E3 `CalibratedLinearSVC`) ✅
- ML Code Quality Scoring (`GradientBoostingRegressor`, `scikit-learn`) ✅
- DL Semantic Pattern Matching & Code Comparison (`microsoft/unixcoder-base-nine` on CPU — **full local DL setups only** via `requirements-dl.txt`; disabled in Cloud-Lite mode) ✅
- Persistent History & Analytics Dashboard (**Local SQLite Fallback**) ✅
- PDF, Markdown & JSON Report Exports ✅

Follow the steps below whenever you are ready to enable **Google Gemini** and/or **Supabase PostgreSQL**.

---

## 1. Create Your Local `.env` File

From the cloned repository root (`ai-code-explainer/`):

- **Windows (PowerShell):**
  ```powershell
  Copy-Item .env.example .env
  ```
- **Linux / macOS:**
  ```bash
  cp .env.example .env
  ```

> **Security Rule:** `.env` is listed in `.gitignore`. **Never** commit real API keys to GitHub.

---

## 2. Enable Google Gemini API *(optional — currently not configured)*

Unlocks:
- Line-by-line code explanations & Beginner/Developer learning modes
- AI bug detection & patched code suggestions (cross-verified locally with `ast.parse`)
- Code optimization & refactoring suggestions
- Big-O time & space complexity reasoning
- Automatic code summarization & docstring generation
- Stretch AI Tools: Code Conversion, Context-Aware Chatbot, Interactive Quizzes, Code Generation

### Steps
1. Open **Google AI Studio**: https://aistudio.google.com/
2. Sign in and click **Get API key → Create API key**.
3. Copy the generated key into `.env`:
   ```env
   GEMINI_API_KEY=AIza...your_key_here...
   GEMINI_MODEL=gemini-3.8-flash
   ```
   *(Optional lightweight alternative: `GEMINI_MODEL=gemini-2.5-flash-lite`.)*
4. **Alternative (no file edit):** Paste the key into the app's sidebar under **Gemini API Key (Optional Session Override)**. Session keys live only in memory for that browser tab and are never written to disk or the database.
5. Verify connectivity (with your virtual/Conda env active):
   ```bash
   python scripts/verify_setup.py --check-live
   ```
6. Restart Streamlit (`python -m streamlit run app.py`). The sidebar badge switches from **Gemini Offline** to **Gemini Active**.

---

## 3. Enable Supabase PostgreSQL *(optional — currently not configured)*

Replaces the local SQLite fallback with persistent cloud PostgreSQL storage while keeping the exact same interface.

### Steps
1. Create a free account & new project at https://supabase.com/
2. Wait for the database to finish provisioning (~1 minute).
3. In the Supabase Dashboard, open **SQL Editor → New Query**.
4. Copy the entire contents of [`sql/schema.sql`](../sql/schema.sql), paste it in, and click **Run**.
5. Open **Project Settings → API** and copy:
   - **Project URL** (`https://<project-ref>.supabase.co`)
   - **`anon` / publishable key** (⚠️ **NEVER** use the `service_role` secret key in client apps!)
6. Add both to `.env`:
   ```env
   SUPABASE_URL=https://your-project-ref.supabase.co
   SUPABASE_KEY=your_anon_publishable_key
   ```
7. **Row Level Security (RLS) Setup:**
   - All tables in `sql/schema.sql` enable RLS by default.
   - For a **public multi-user deployment**, enable **Supabase Auth** and uncomment the `auth.uid() = profile_id` policy template in `sql/schema.sql`.
   - For a **private single-user portfolio demo**, add explicit scoped policies in Supabase SQL Editor before querying with the `anon` key.
8. Verify connectivity:
   ```bash
   python scripts/verify_setup.py --check-live
   ```
9. Restart Streamlit. The sidebar storage badge switches from **Local SQLite Fallback** to **Supabase PostgreSQL**.

---

## 4. Installation Profiles: Cloud-Lite vs. Full Local DL

To keep free-tier cloud deployments fast and within ~1 GB RAM limits, heavy Deep Learning dependencies (`torch` and `transformers`) are separated into **`requirements-dl.txt`**:

- **Small ML artifacts** (`models/language_classifier.joblib` and `models/quality_estimator.joblib`, serialized with `scikit-learn 1.9.1` on Python 3.11) are kept compact (~1.9 MB total) for Cloud-Lite deployment.
- **DL pattern index** (`models/pattern_embeddings.npz`) is intentionally listed in `.gitignore` and kept local-only.
- **`ENABLE_RUNTIME_DL`** defaults to `auto` (enables UniXcoder automatically when `torch` and `transformers` are installed locally, and disables it safely in Cloud-Lite environments). You can explicitly set `ENABLE_RUNTIME_DL=false` in `.env` or Streamlit Secrets to force Cloud-Lite behavior even when DL packages are present.

### Cloud-Lite Installation (Matches Streamlit Community Cloud)

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Full Local DL Installation (Adds UniXcoder on CPU)

After installing `requirements.txt`, install the CPU-only PyTorch wheel first to avoid large CUDA downloads, then install `requirements-dl.txt`:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dl.txt
python scripts/build_pattern_index.py
```

*(Note: `data/code_dataset.csv`, `data/language_detection_samples.csv`, and `data/code_patterns.csv` are already committed. To retrain **only the promoted E3 language classifier**, use `python scripts/train_language_classifier_e3.py --backup-dir <new_external_backup_dir>`. **WARNING:** `scripts/train_ml_models.py` trains the quality estimator and the **legacy baseline** language classifier; running it directly can overwrite both the promoted E3 `models/language_classifier.joblib` and `models/ml_metrics.json`.)*

### Conda Alternative (Windows Example)
```powershell
conda create -y --prefix D:\conda_envs\ai-code-explainer --override-channels -c conda-forge python=3.11 pip
conda activate D:\conda_envs\ai-code-explainer
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-dl.txt
python scripts/build_pattern_index.py
```

- **First-time internet requirement (local DL only):** Running `scripts/build_pattern_index.py` (or opening Semantic Compare with runtime DL enabled before caching) requires an **internet connection once** to download `microsoft/unixcoder-base-nine` (`~482 MB`) from Hugging Face Hub into `HF_HOME`. Subsequent runs load locally from cache.

### Configuring `HF_HOME` Across Operating Systems
If `HF_HOME` is unset, `src/config.py` uses `D:\hf_cache` on Windows **only when that folder exists**, and falls back to `~/.cache/huggingface` everywhere else. You can always override it explicitly in `.env` or your shell:

- **Windows (PowerShell / `.env`):** `HF_HOME=D:\hf_cache`
- **Linux (`.env` or shell):** `HF_HOME=/home/youruser/.cache/huggingface`
- **macOS (`.env` or shell):** `HF_HOME=/Users/youruser/.cache/huggingface`

### Streamlit Community Cloud Deployment & Secrets
1. Choose **Python 3.11** in **Advanced Settings** and set the main file path to `app.py`.
2. Streamlit installs `requirements.txt` (Cloud-Lite) automatically — no `torch` or `transformers` are downloaded, and UniXcoder runtime inference stays safely disabled.
3. Optional keys can be added in **App Settings → Secrets** (TOML format):
   ```toml
   ENABLE_RUNTIME_DL = "false" # Optional explicit safeguard (auto-disabled without torch/transformers)
   GEMINI_API_KEY = "..."      # Optional: unlocks GenAI tabs & stretch tools
   SUPABASE_URL = "..."        # Optional: enables persistent PostgreSQL history
   SUPABASE_KEY = "..."        # Optional: anon/publishable key ONLY
   ```
   `src/config.py` reads `st.secrets` automatically.
4. **Ephemeral SQLite Notice:** Without Supabase credentials on Streamlit Community Cloud, history is written to `data/local_history.db` inside the container filesystem. That database is **ephemeral** and resets whenever the cloud app sleeps, restarts, or redeploys.

---

## 5. Troubleshooting

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| Sidebar shows `DL Offline (Lite)` or `DL Index Only` | Running Cloud-Lite (`ENABLE_RUNTIME_DL=false` or `torch`/`transformers` omitted) | Expected on Streamlit Cloud free tier. Pattern corpus browsing still works; install `requirements-dl.txt` locally for live UniXcoder inference. |
| Sidebar shows `DL Index Pending` | DL packages are installed locally, but `models/pattern_embeddings.npz` has not been built | Run `python scripts/build_pattern_index.py` locally. |
| Sidebar shows `ML Missing` / `ML Load Error` | `.joblib` artifacts missing or incompatible `scikit-learn` minor version | Verify `scikit-learn>=1.9,<2.0` on Python 3.11. To rebuild the promoted E3 language classifier, run `python scripts/train_language_classifier_e3.py --backup-dir <new_external_backup_dir>`. (`scripts/train_ml_models.py` is legacy/quality-estimator only and WARNING: can overwrite the promoted E3 `language_classifier.joblib` and `ml_metrics.json`.) |
| UniXcoder download hangs or fails | No internet access or low disk space in `HF_HOME` | Verify internet connectivity for the one-time `~482 MB` download and point `HF_HOME` to a drive with free space. |
| `Gemini API authentication failed` / `401` / `403` | Invalid or mistyped `GEMINI_API_KEY` | Double-check `.env` (no quotes/spaces) or re-enter in the sidebar override. |
| `Gemini API rate limit or quota reached` (`429`) | Free-tier quota exhausted temporarily | Wait and retry, or switch `GEMINI_MODEL` to `gemini-2.5-flash-lite`. |
| Sidebar stays on `Local SQLite Fallback` after setting Supabase | Missing `sql/schema.sql` tables, wrong URL/key, or restrictive RLS policy | Confirm `sql/schema.sql` ran, use the `anon` key (not `service_role`), check RLS policies, and test with `python scripts/verify_setup.py --check-live`. |
