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
