"""Unit tests for the local SQLite fallback repository (full CRUD & stretch tables)."""

from pathlib import Path

from src.repository import SQLiteRepository
from src.schemas import AnalysisResult, ComparisonResult
from src.static_analysis import analyze_static
from src.utils import hash_code


def _sample_result(code: str, language: str = "Python", score: float = 82.5, risk: str = "Low") -> AnalysisResult:
    return AnalysisResult(
        title=f"{language} sample",
        code_hash=hash_code(code),
        source_code=code,
        detected_language=language,
        language_confidence=0.95,
        quality_score=score,
        risk_level=risk,
        learning_mode="beginner",
        static_metrics=analyze_static(code, language),
        engines_run=["ml_language", "static_analysis", "ml_quality"],
    )


def test_analysis_crud_and_filtering(tmp_path: Path):
    repo = SQLiteRepository(tmp_path / "test.db")
    r1 = _sample_result("def alpha(): return 1", "Python", 88.0, "Low")
    r2 = _sample_result("SELECT * FROM users;", "SQL", 42.0, "High")

    id1 = repo.save_analysis(r1)
    id2 = repo.save_analysis(r2)

    all_rows = repo.list_analyses()
    assert len(all_rows) == 2

    py_rows = repo.list_analyses(language="Python")
    assert len(py_rows) == 1 and py_rows[0]["id"] == id1

    high_rows = repo.list_analyses(risk_level="High")
    assert len(high_rows) == 1 and high_rows[0]["id"] == id2

    search_rows = repo.list_analyses(search_query="alpha")
    assert len(search_rows) == 1

    fetched = repo.get_analysis(id1)
    assert fetched is not None and fetched["detected_language"] == "Python"

    assert repo.delete_analysis(id1) is True
    assert repo.get_analysis(id1) is None
    assert repo.delete_analysis("nonexistent-id") is False


def test_comparison_chat_quiz_and_feedback(tmp_path: Path):
    repo = SQLiteRepository(tmp_path / "test.db")
    res_id = repo.save_analysis(_sample_result("def f(): return 1"))

    comp = ComparisonResult(
        model_name="microsoft/unixcoder-base-nine",
        cosine_similarity=0.87,
        similarity_band="High semantic similarity",
        label="Refactor Check",
    )
    repo.save_comparison("def f(): return 1", "def g(): return 1", comp)
    assert len(repo.list_comparisons()) == 1

    sid = repo.create_chat_session("Tutor session", analysis_id=res_id)
    repo.add_chat_message(sid, "user", "What does f return?")
    repo.add_chat_message(sid, "assistant", "It returns the integer 1.")
    msgs = repo.list_chat_messages(sid)
    assert len(msgs) == 2 and msgs[0]["role"] == "user"

    repo.save_quiz_attempt(
        title="Python Quiz",
        language="Python",
        difficulty="easy",
        questions=[{"question": "Q?", "options": ["A", "B", "C", "D"], "correct_index": 0, "explanation": "A"}],
        user_answers=[0],
        score=1,
        total_questions=1,
        analysis_id=res_id,
    )
    assert len(repo.list_quiz_attempts()) == 1

    fb_id = repo.save_feedback(res_id, 1, "Clear explanation")
    assert fb_id
