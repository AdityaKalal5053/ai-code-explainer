"""Unit tests for cross-platform HF_HOME default selection and env override."""

from __future__ import annotations

from pathlib import Path

from src import config


def test_hf_home_explicit_env_override_takes_precedence(monkeypatch):
    custom_dir = str(Path("/custom/hf/cache"))
    monkeypatch.setenv("HF_HOME", custom_dir)
    settings = config.get_settings()
    assert settings.hf_home == custom_dir


def test_default_hf_home_uses_existing_windows_cache_dir(tmp_path: Path):
    win_cache = tmp_path / "hf_cache"
    win_cache.mkdir()
    assert config.default_hf_home(platform_name="nt", windows_cache_dir=win_cache) == str(win_cache)


def test_default_hf_home_falls_back_when_windows_cache_missing(tmp_path: Path):
    missing = tmp_path / "does_not_exist"
    expected = str(Path.home() / ".cache" / "huggingface")
    assert config.default_hf_home(platform_name="nt", windows_cache_dir=missing) == expected


def test_default_hf_home_on_posix_uses_user_cache():
    expected = str(Path.home() / ".cache" / "huggingface")
    assert config.default_hf_home(platform_name="posix") == expected


def test_get_settings_uses_default_when_hf_home_unset(monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(config, "default_hf_home", lambda: "/fallback/hf")
    assert config.get_settings().hf_home == "/fallback/hf"


def test_resolve_enable_runtime_dl_matrix():
    # Auto follows installed DL package availability
    assert config.resolve_enable_runtime_dl("auto", deps_available=True) is True
    assert config.resolve_enable_runtime_dl("auto", deps_available=False) is False
    assert config.resolve_enable_runtime_dl("", deps_available=True) is True
    assert config.resolve_enable_runtime_dl(None, deps_available=False) is False

    # Explicit false always disables (Cloud-Lite override)
    assert config.resolve_enable_runtime_dl("false", deps_available=True) is False
    assert config.resolve_enable_runtime_dl("0", deps_available=True) is False
    assert config.resolve_enable_runtime_dl("off", deps_available=True) is False

    # Explicit true still requires optional dependencies to be installed
    assert config.resolve_enable_runtime_dl("true", deps_available=True) is True
    assert config.resolve_enable_runtime_dl("true", deps_available=False) is False

    # Unknown values fail closed
    assert config.resolve_enable_runtime_dl("maybe", deps_available=True) is False


def test_get_settings_honors_enable_runtime_dl_override(monkeypatch):
    monkeypatch.setenv("ENABLE_RUNTIME_DL", "false")
    assert config.get_settings().enable_runtime_dl is False

    monkeypatch.setenv("ENABLE_RUNTIME_DL", "auto")
    monkeypatch.setattr(config, "has_dl_dependencies", lambda: False)
    assert config.get_settings().enable_runtime_dl is False

    monkeypatch.setattr(config, "has_dl_dependencies", lambda: True)
    assert config.get_settings().enable_runtime_dl is True
