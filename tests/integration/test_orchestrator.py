"""Integration tests for AnalysisOrchestrator (offline + mocked GenAI cross-verification)."""

import json
from types import SimpleNamespace

from src.dl_engine import DLEngine
from src.genai_engine import GenAIEngine
from src.ml_engine import MLEngine
from src.orchestrator import AnalysisOrchestrator


def test_orchestrator_offline_pipeline():
    ml = MLEngine()
    ml.load()
    orch = AnalysisOrchestrator(ml_engine=ml, dl_engine=None, genai_engine=None)
    code = "def add(a: int, b: int) -> int:\n    \"\"\"Sum.\"\"\"\n    return a + b\n"
    result = orch.run(code, run_dl=False, run_genai=False)
    assert result.detected_language == "Python"
    assert result.quality_score is not None and result.quality_score >= 60.0
    assert result.genai_output is None
    assert "ml_language" in result.engines_run
    assert "static_analysis" in result.engines_run
    assert "ml_quality" in result.engines_run


def test_orchestrator_mocked_genai_cross_verifies_python_patch():
    class _RouterClient:
        def __init__(self) -> None:
            class _Models:
                def generate_content(self, model, contents, config):
                    schema = config.get("response_schema")
                    name = schema.__name__ if schema else ""
                    if name == "BugAuditResponse":
                        payload = {
                            "overall_status": "Fixed mutable default",
                            "issues": [
                                {"severity": "High", "line_number": "1", "issue_type": "Mutable Default", "explanation": "Shared list", "fix_hint": "Use None"}
                            ],
                            "patched_code": "def append_one(x, items=None):\n    if items is None:\n        items = []\n    items.append(x)\n    return items\n",
                        }
                    else:
                        payload = {"summary": "ok"}
                    return SimpleNamespace(text=json.dumps(payload))

            self.models = _Models()

    ml = MLEngine()
    ml.load()
    gen = GenAIEngine(api_key="dummy", client=_RouterClient())
    orch = AnalysisOrchestrator(ml_engine=ml, dl_engine=None, genai_engine=gen)
    buggy = "def append_one(x, items=[]):\n    items.append(x)\n    return items\n"
    result = orch.run(buggy, run_dl=False, run_genai=True, genai_tasks=("bugs",))
    assert result.genai_output is not None
    assert result.genai_output.bug_fix_verification is not None
    assert result.genai_output.bug_fix_verification.syntax_valid is True


def test_orchestrator_skips_dl_cleanly_when_runtime_disabled():
    ml = MLEngine()
    ml.load()
    dl = DLEngine(runtime_enabled=False)
    orch = AnalysisOrchestrator(ml_engine=ml, dl_engine=dl, genai_engine=None)
    code = "def add(a: int, b: int) -> int:\n    return a + b\n"
    result = orch.run(code, run_dl=True, run_genai=False)
    assert result.dl_insights is None
    assert "dl_unixcoder" not in result.engines_run
    assert "ml_language" in result.engines_run
    assert "ml_quality" in result.engines_run
    assert any("disabled" in w.lower() for w in result.warnings)
