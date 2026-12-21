"""Fast unit tests for Cloud-Lite DL runtime guards (no model downloads or heavy imports)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src import dl_engine as dl_mod
from src.dl_engine import DLEngine, DLEngineError


def _make_index_files(models_dir: Path, data_dir: Path) -> None:
    (models_dir / "pattern_embeddings.npz").write_bytes(b"placeholder")
    (data_dir / "code_patterns.csv").write_text("pattern_id,name\nP1,Test\n", encoding="utf-8")


def test_disabled_runtime_never_loads_model_or_downloads(tmp_path: Path, monkeypatch):
    models_dir = tmp_path / "models"
    data_dir = tmp_path / "data"
    models_dir.mkdir()
    data_dir.mkdir()
    _make_index_files(models_dir, data_dir)

    import builtins

    real_import = builtins.__import__
    called = {"import_attempt": False}

    def _guarded_import(name, *args, **kwargs):
        if name in {"torch", "transformers"} or name.startswith(("torch.", "transformers.")):
            called["import_attempt"] = True
            raise AssertionError("transformers/torch must not be imported when runtime DL is disabled")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)
    monkeypatch.setattr(dl_mod, "has_dl_dependencies", lambda: True)
    engine = DLEngine(models_dir=models_dir, data_dir=data_dir, runtime_enabled=False)

    assert engine.is_runtime_available() is False
    label, color, detail = engine.get_status()
    assert label == "DL Index Only"
    assert color == "amber"
    assert "disabled" in detail.lower()

    with pytest.raises(DLEngineError, match="disabled"):
        engine.load_model()
    with pytest.raises(DLEngineError, match="disabled"):
        engine.analyze("def f(): return 1\n")
    with pytest.raises(DLEngineError, match="disabled"):
        engine.compare_snippets("def a(): pass", "def b(): pass")

    assert called["import_attempt"] is False


def test_missing_dl_dependencies_disables_runtime_cleanly(tmp_path: Path, monkeypatch):
    models_dir = tmp_path / "models"
    data_dir = tmp_path / "data"
    models_dir.mkdir()
    data_dir.mkdir()

    monkeypatch.setattr(dl_mod, "has_dl_dependencies", lambda: False)
    engine = DLEngine(models_dir=models_dir, data_dir=data_dir, runtime_enabled=True)

    assert engine.is_dependencies_installed() is False
    assert engine.is_runtime_available() is False

    label, color, detail = engine.get_status()
    assert label == "DL Offline (Lite)"
    assert color == "gray"
    assert "not installed" in detail.lower()

    with pytest.raises(DLEngineError, match="not installed"):
        engine.load_model()
    with pytest.raises(DLEngineError, match="not installed"):
        engine.compare_snippets("x = 1", "x = 2")


def test_dl_status_labels_cover_local_states(tmp_path: Path, monkeypatch):
    models_dir = tmp_path / "models"
    data_dir = tmp_path / "data"
    models_dir.mkdir()
    data_dir.mkdir()

    monkeypatch.setattr(dl_mod, "has_dl_dependencies", lambda: True)
    engine = DLEngine(models_dir=models_dir, data_dir=data_dir, runtime_enabled=True)

    label, color, _ = engine.get_status()
    assert (label, color) == ("DL Index Pending", "amber")

    _make_index_files(models_dir, data_dir)
    label, color, _ = engine.get_status()
    assert (label, color) == ("DL Ready", "green")
