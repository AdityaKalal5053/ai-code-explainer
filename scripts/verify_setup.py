"""Diagnostic script to verify Python environment, dependencies, artifacts, and optional live APIs."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, MODELS_DIR, _read_secret_or_env, get_settings  # noqa: E402

REQUIRED_IMPORTS = [
    ("streamlit", "streamlit"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("plotly", "plotly"),
    ("sklearn", "scikit-learn"),
    ("joblib", "joblib"),
    ("radon", "radon"),
    ("pydantic", "pydantic"),
    ("dotenv", "python-dotenv"),
    ("google.genai", "google-genai"),
    ("supabase", "supabase"),
    ("reportlab", "reportlab"),
    ("matplotlib", "matplotlib"),
]

OPTIONAL_DL_IMPORTS = [
    ("torch", "torch (CPU)"),
    ("transformers", "transformers"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify AI Code Explainer setup.")
    parser.add_argument(
        "--check-live",
        action="store_true",
        help="Attempt live ping checks against Gemini and Supabase when keys are configured.",
    )
    args = parser.parse_args()

    print("=== AI Code Explainer — Setup Verification ===")
    print(f"Python executable : {sys.executable}")
    print(f"Python version    : {sys.version.split()[0]}")
    print(f"Project root      : {PROJECT_ROOT}")
    print()

    missing = 0
    for mod_name, label in REQUIRED_IMPORTS:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK]   {label:<18} ({ver})")
        except Exception as exc:
            print(f"  [FAIL] {label:<18} -> {exc}")
            missing += 1

    print()
    raw_dl_flag = _read_secret_or_env("ENABLE_RUNTIME_DL", "auto").strip().lower()
    dl_explicitly_enabled = raw_dl_flag in {"1", "true", "yes", "on"}
    missing_dl = 0
    print("--- Optional Local Deep Learning Dependencies ---")
    for mod_name, label in OPTIONAL_DL_IMPORTS:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK]   {label:<18} ({ver})")
        except Exception as exc:
            if dl_explicitly_enabled:
                print(f"  [FAIL] {label:<18} -> {exc}")
                missing += 1
                missing_dl += 1
            else:
                print(f"  [OPT]  {label:<18} -> not installed (optional; Cloud-Lite mode)")
    if missing_dl:
        print(
            "  HINT: ENABLE_RUNTIME_DL is explicitly enabled. Install optional CPU-only DL "
            "dependencies with:\n"
            "    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
            "    python -m pip install -r requirements-dl.txt"
        )

    print()
    settings = get_settings()
    print(f"HF_HOME           : {settings.hf_home}")
    print(f"UniXcoder model   : {settings.unixcoder_model}")
    print(f"Runtime DL active : {'YES' if settings.enable_runtime_dl else 'NO (Cloud-Lite / disabled)'}")
    print(f"Gemini configured : {'YES (' + settings.masked_gemini_key + ')' if settings.gemini_configured else 'NO (offline mode active)'}")
    print(f"Supabase config   : {'YES' if settings.supabase_configured else 'NO (SQLite fallback active)'}")
    print()

    for label, path in [
        ("ML Dataset", DATA_DIR / "code_dataset.csv"),
        ("Pattern Corpus", DATA_DIR / "code_patterns.csv"),
        ("Lang Classifier", MODELS_DIR / "language_classifier.joblib"),
        ("Quality Estimator", MODELS_DIR / "quality_estimator.joblib"),
        ("ML Metrics", MODELS_DIR / "ml_metrics.json"),
        ("DL Pattern Index", MODELS_DIR / "pattern_embeddings.npz"),
    ]:
        status = "OK" if path.exists() else "PENDING"
        print(f"  [{status:<7}] {label:<18} -> {path.relative_to(PROJECT_ROOT)}")

    if args.check_live:
        print("\n--- Live Integration Checks ---")
        if settings.gemini_configured:
            try:
                from google import genai

                client = genai.Client(api_key=settings.gemini_api_key)
                resp = client.models.generate_content(
                    model=settings.gemini_model,
                    contents="Reply with the single word OK.",
                )
                print(f"  [OK]   Gemini live check -> {resp.text.strip()[:40]}")
            except Exception as exc:
                print(f"  [FAIL] Gemini live check -> {exc}")
        else:
            print("  [SKIP] Gemini live check (GEMINI_API_KEY not set)")

        if settings.supabase_configured:
            try:
                from supabase import create_client

                sb = create_client(settings.supabase_url, settings.supabase_key)
                sb.table("code_analyses").select("id").limit(1).execute()
                print("  [OK]   Supabase live check -> connected & queried code_analyses")
            except Exception as exc:
                print(f"  [FAIL] Supabase live check -> {exc}")
        else:
            print("  [SKIP] Supabase live check (SUPABASE_URL / SUPABASE_KEY not set)")

    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
