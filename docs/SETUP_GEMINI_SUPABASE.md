# Configuration Guide — Enabling Gemini API & Supabase PostgreSQL

> **Current Default Status:** Neither a **Gemini API key** nor **Supabase credentials** are configured by default. Both integrations are **optional**.

Out of the box (after generating local ML & DL artifacts), **AI Code Explainer** runs cleanly in **Offline / Local Development Mode** with **zero API keys**:
- Static / AST analysis (`ast`, `radon`, heuristics) ✅
- ML Language Detection (10 languages, `scikit-learn`) ✅
- ML Code Quality Scoring (`scikit-learn`) ✅
- DL Semantic Pattern Matching & Code Comparison (`microsoft/unixcoder-base-nine` on CPU) ✅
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

## 4. Fresh-Clone Setup (Portable `venv`, Conda Alternative & Cloud)

Binary model artifacts (`models/language_classifier.joblib`, `models/quality_estimator.joblib`, and `models/pattern_embeddings.npz`) are intentionally **not committed to Git**. After installing dependencies, generate them once for full ML & DL functionality.

### Portable Python 3.11 Virtual Environment (`venv`)
**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### Conda Alternative (Windows Example)
```powershell
conda create -y --prefix D:\conda_envs\ai-code-explainer --override-channels -c conda-forge python=3.11 pip
conda activate D:\conda_envs\ai-code-explainer
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### Generate ML & DL Artifacts *(required on a fresh clone)*
```bash
python scripts/train_ml_models.py
python scripts/build_pattern_index.py
```
*(Note: `data/code_dataset.csv` and `data/code_patterns.csv` are already committed, so `build_dataset.py` and `build_patterns_csv.py` are optional.)*

- **First-time internet requirement:** Running `scripts/build_pattern_index.py` (or opening Semantic Compare before caching) requires an **internet connection once** to download `microsoft/unixcoder-base-nine` (`~482 MB`) from Hugging Face Hub into `HF_HOME`. Subsequent runs load locally from cache.

### Configuring `HF_HOME` Across Operating Systems
If `HF_HOME` is unset, `src/config.py` uses `D:\hf_cache` on Windows **only when that folder exists**, and falls back to `~/.cache/huggingface` everywhere else. You can always override it explicitly in `.env` or your shell:

- **Windows (PowerShell / `.env`):** `HF_HOME=D:\hf_cache`
- **Linux (`.env` or shell):** `HF_HOME=/home/youruser/.cache/huggingface`
- **macOS (`.env` or shell):** `HF_HOME=/Users/youruser/.cache/huggingface`

### Streamlit Community Cloud Secrets
Paste the same keys into **App Settings → Secrets** in TOML format (`GEMINI_API_KEY = "..."`, `SUPABASE_URL = "..."`, `SUPABASE_KEY = "..."`). `src/config.py` reads `st.secrets` automatically.

---

## 5. Troubleshooting

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| Sidebar shows `ML Missing` / `DL Pending` | Local artifacts not generated yet on a fresh clone | Run `python scripts/train_ml_models.py` and `python scripts/build_pattern_index.py`. |
| UniXcoder download hangs or fails | No internet access or low disk space in `HF_HOME` | Verify internet connectivity for the one-time `~482 MB` download and point `HF_HOME` to a drive with free space. |
| `Gemini API authentication failed` / `401` / `403` | Invalid or mistyped `GEMINI_API_KEY` | Double-check `.env` (no quotes/spaces) or re-enter in the sidebar override. |
| `Gemini API rate limit or quota reached` (`429`) | Free-tier quota exhausted temporarily | Wait and retry, or switch `GEMINI_MODEL` to `gemini-2.5-flash-lite`. |
| Sidebar stays on `Local SQLite Fallback` after setting Supabase | Missing `sql/schema.sql` tables, wrong URL/key, or restrictive RLS policy | Confirm `sql/schema.sql` ran, use the `anon` key (not `service_role`), check RLS policies, and test with `python scripts/verify_setup.py --check-live`. |
