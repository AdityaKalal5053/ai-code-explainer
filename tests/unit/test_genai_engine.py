"""Unit tests for GenAIEngine using a mocked google-genai client (no API key needed)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.genai_engine import GenAIEngine, GenAINotConfiguredError, GenAIRateLimitError


class _FakeModels:
    def __init__(self, payload: dict | Exception) -> None:
        self.payload = payload
        self.last_prompt: str = ""

    def generate_content(self, model: str, contents: str, config: dict):
        self.last_prompt = contents
        if isinstance(self.payload, Exception):
            raise self.payload
        return SimpleNamespace(text=json.dumps(self.payload))


class _FakeClient:
    def __init__(self, payload: dict | Exception) -> None:
        self.models = _FakeModels(payload)


def test_unconfigured_raises_honest_error():
    engine = GenAIEngine(api_key="")
    assert not engine.is_configured
    with pytest.raises(GenAINotConfiguredError):
        engine.explain_code("x = 1", "Python")


def test_structured_explanation_parsed_and_code_delimited():
    fake_payload = {
        "summary": "Adds two numbers.",
        "mental_model": "Like a calculator.",
        "line_by_line": [
            {"line_range": "1-2", "code_snippet": "def add(a,b): return a+b", "explanation": "Defines add.", "concept": "Function"}
        ],
        "key_takeaways": ["Pure function"],
        "glossary": [{"term": "Parameter", "definition": "Input variable"}],
    }
    fake_client = _FakeClient(fake_payload)
    engine = GenAIEngine(api_key="dummy", client=fake_client)
    resp = engine.explain_code("def add(a,b): return a+b", "Python", learning_mode="beginner")
    assert resp.summary == "Adds two numbers."
    assert len(resp.line_by_line) == 1
    assert "<user_code>" in fake_client.models.last_prompt
    assert "</user_code>" in fake_client.models.last_prompt


def test_rate_limit_error_mapped():
    fake_client = _FakeClient(RuntimeError("429 quota exceeded"))
    engine = GenAIEngine(api_key="dummy", max_retries=0, client=fake_client)
    with pytest.raises(GenAIRateLimitError):
        engine.explain_code("x = 1", "Python")


def test_quiz_schema_validation():
    fake_payload = {
        "title": "Binary Search Quiz",
        "language": "Python",
        "difficulty": "medium",
        "questions": [
            {
                "question": "What is the time complexity of binary search?",
                "options": ["O(1)", "O(log n)", "O(n)", "O(n^2)"],
                "correct_index": 1,
                "explanation": "Search space halves each iteration.",
                "topic": "Complexity",
            }
        ],
    }
    engine = GenAIEngine(api_key="dummy", client=_FakeClient(fake_payload))
    quiz = engine.generate_quiz("def bs(): pass", "Python", difficulty="medium", num_questions=1)
    assert quiz.questions[0].correct_index == 1


def test_stretch_conversion_generation_and_chat():
    conv_payload = {
        "source_language": "Python",
        "target_language": "JavaScript",
        "converted_code": "function add(a, b) { return a + b; }",
        "conversion_notes": ["Replaced def with function"],
        "idiom_differences": ["Braces instead of indentation"],
    }
    conv = GenAIEngine(api_key="dummy", client=_FakeClient(conv_payload)).convert_code(
        "def add(a, b): return a + b", "Python", "JavaScript"
    )
    assert conv.target_language == "JavaScript"

    gen_payload = {
        "language": "Python",
        "code": "def rev(s: str) -> str:\n    return s[::-1]\n",
        "explanation": "Reverses string using slicing.",
        "assumptions": ["Input is a str"],
        "time_complexity": "O(n)",
    }
    gen = GenAIEngine(api_key="dummy", client=_FakeClient(gen_payload)).generate_code(
        "Reverse a string", "Python", "beginner"
    )
    assert gen.time_complexity == "O(n)"

    chat_client = _FakeClient({"reply": "ok"})
    reply = GenAIEngine(api_key="dummy", client=chat_client).chat_with_context(
        history=[{"role": "user", "content": "Hi"}],
        user_message="Explain slicing",
        code_context="s[::-1]",
        language="Python",
    )
    assert reply
    assert "<user_code>" in chat_client.models.last_prompt
