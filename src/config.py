"""Application configuration, environment loading, and credential status."""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
SQL_DIR = PROJECT_ROOT / "sql"

# Load local .env if present (does not override already-set environment variables)
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _read_secret_or_env(name: str, default: str = "") -> str:
    """Read a setting from environment variables, falling back to Streamlit secrets."""
    val = os.getenv(name)
    if val is not None and str(val).strip() != "":
        return str(val).strip()
    try:
        import streamlit as st

        if name in st.secrets:
            secret_val = str(st.secrets[name]).strip()
            if secret_val:
                return secret_val
    except Exception:
        # Running outside Streamlit runtime or no secrets.toml configured
        pass
    return default


def _as_bool(value: str, default: bool = True) -> bool:
    if not value:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AppSettings:
    """Immutable snapshot of runtime configuration."""

    gemini_api_key: str
    gemini_model: str
    supabase_url: str
    supabase_key: str
    hf_home: str
    unixcoder_model: str
    enable_local_fallback: bool
    max_code_chars: int
    max_code_lines: int
    local_db_path: Path
    enable_runtime_dl: bool = False

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key and not self.gemini_api_key.startswith("your_"))

    @property
    def supabase_configured(self) -> bool:
        return bool(
            self.supabase_url
            and self.supabase_key
            and self.supabase_url.startswith("http")
            and "your-project" not in self.supabase_url
            and not self.supabase_key.startswith("your_")
        )

    @property
    def masked_gemini_key(self) -> str:
        if not self.gemini_configured:
            return "Not configured"
        if len(self.gemini_api_key) <= 8:
            return "****"
        return f"{self.gemini_api_key[:4]}...{self.gemini_api_key[-4:]}"


def default_hf_home(
    platform_name: str | None = None,
    windows_cache_dir: Path | None = None,
) -> str:
    """Return a safe cross-platform default for Hugging Face model caching.

    Preserves ``D:\\hf_cache`` on Windows machines where it already exists, and
    otherwise falls back to the standard ``~/.cache/huggingface`` directory.
    """
    active_os = os.name if platform_name is None else platform_name
    if active_os == "nt":
        win_cache = Path(r"D:\hf_cache") if windows_cache_dir is None else windows_cache_dir
        if win_cache.exists():
            return str(win_cache)
    return str(Path.home() / ".cache" / "huggingface")


def has_dl_dependencies() -> bool:
    """Detect whether optional PyTorch and transformers packages are installed.

    Uses ``importlib.util.find_spec`` so neither library is imported and no model
    weights are ever downloaded during availability checks.
    """
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )


def resolve_enable_runtime_dl(
    raw_value: str | None,
    deps_available: bool | None = None,
) -> bool:
    """Resolve whether runtime UniXcoder inference should be enabled.

    - ``false`` / ``0`` / ``no`` / ``off``: always disabled (Cloud-Lite override).
    - ``true`` / ``1`` / ``yes`` / ``on``: enabled only when DL packages exist.
    - empty / ``auto``: auto-enabled locally when ``torch`` and ``transformers``
      are installed, and safely disabled in Cloud-Lite environments without them.
    """
    deps_ok = has_dl_dependencies() if deps_available is None else deps_available
    normalized = (raw_value or "").strip().lower()
    if normalized in {"", "auto"}:
        return deps_ok
    if normalized in {"0", "false", "no", "off"}:
        return False
    if normalized in {"1", "true", "yes", "on"}:
        return deps_ok
    return False


def get_settings(
    override_gemini_key: str | None = None,
    override_gemini_model: str | None = None,
) -> AppSettings:
    """Load settings fresh so sidebar session overrides work without restarting."""
    raw_db_path = _read_secret_or_env("LOCAL_DB_PATH", "data/local_history.db")
    db_path = Path(raw_db_path)
    if not db_path.is_absolute():
        db_path = PROJECT_ROOT / db_path

    hf_home = _read_secret_or_env("HF_HOME", default_hf_home())
    if hf_home:
        os.environ.setdefault("HF_HOME", hf_home)

    gemini_key = (
        override_gemini_key.strip()
        if override_gemini_key and override_gemini_key.strip()
        else _read_secret_or_env("GEMINI_API_KEY", "")
    )
    gemini_model = (
        override_gemini_model.strip()
        if override_gemini_model and override_gemini_model.strip()
        else _read_secret_or_env("GEMINI_MODEL", "gemini-3.8-flash")
    )

    try:
        max_chars = int(_read_secret_or_env("MAX_CODE_CHARS", "20000"))
    except ValueError:
        max_chars = 20000

    try:
        max_lines = int(_read_secret_or_env("MAX_CODE_LINES", "600"))
    except ValueError:
        max_lines = 600

    return AppSettings(
        gemini_api_key=gemini_key,
        gemini_model=gemini_model,
        supabase_url=_read_secret_or_env("SUPABASE_URL", ""),
        supabase_key=_read_secret_or_env("SUPABASE_KEY", ""),
        hf_home=hf_home,
        unixcoder_model=_read_secret_or_env("UNIXCODER_MODEL", "microsoft/unixcoder-base-nine"),
        enable_local_fallback=_as_bool(_read_secret_or_env("ENABLE_LOCAL_FALLBACK", "true"), True),
        max_code_chars=max(500, max_chars),
        max_code_lines=max(50, max_lines),
        local_db_path=db_path,
        enable_runtime_dl=resolve_enable_runtime_dl(_read_secret_or_env("ENABLE_RUNTIME_DL", "auto")),
    )


SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "Python",
    "JavaScript",
    "TypeScript",
    "Java",
    "C++",
    "C",
    "Go",
    "Rust",
    "SQL",
    "HTML/CSS",
)

UNIXCODER_NATIVE_LANGUAGES: frozenset[str] = frozenset(
    {"Python", "JavaScript", "Java", "Go", "C", "C++"}
)

GEMINI_MODEL_OPTIONS: tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-2.5-flash-lite",
    "gemini-flash-latest",
)
