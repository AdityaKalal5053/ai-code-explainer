"""Dual-mode persistence layer: Supabase PostgreSQL (production) & SQLite (local fallback).

Always reports the REAL active storage backend so the UI never pretends Supabase is
connected when running locally or offline.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config import AppSettings
from src.schemas import AnalysisResult, ComparisonResult


class RepositoryError(RuntimeError):
    """Raised on database read/write failures."""


class HistoryRepository(ABC):
    """Abstract persistence interface implemented by Supabase and SQLite backends."""

    backend_name: str
    is_cloud: bool
    status_detail: str = ""

    @abstractmethod
    def save_analysis(self, result: AnalysisResult) -> str: ...

    @abstractmethod
    def list_analyses(
        self,
        language: str | None = None,
        risk_level: str | None = None,
        search_query: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]: ...

    @abstractmethod
    def get_analysis(self, analysis_id: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def delete_analysis(self, analysis_id: str) -> bool: ...

    @abstractmethod
    def save_comparison(self, snippet_a: str, snippet_b: str, comp: ComparisonResult) -> str: ...

    @abstractmethod
    def list_comparisons(self, limit: int = 50) -> list[dict[str, Any]]: ...

    @abstractmethod
    def save_conversion(
        self,
        source_language: str,
        target_language: str,
        source_code: str,
        converted_code: str,
        semantic_similarity: float | None,
        genai_model: str,
        analysis_id: str | None = None,
    ) -> str: ...

    @abstractmethod
    def create_chat_session(self, title: str, analysis_id: str | None = None) -> str: ...

    @abstractmethod
    def add_chat_message(self, session_id: str, role: str, content: str) -> None: ...

    @abstractmethod
    def list_chat_messages(self, session_id: str) -> list[dict[str, Any]]: ...

    @abstractmethod
    def save_quiz_attempt(
        self,
        title: str,
        language: str,
        difficulty: str,
        questions: list[dict[str, Any]],
        user_answers: list[int],
        score: int,
        total_questions: int,
        analysis_id: str | None = None,
    ) -> str: ...

    @abstractmethod
    def list_quiz_attempts(self, limit: int = 100) -> list[dict[str, Any]]: ...

    @abstractmethod
    def save_feedback(self, analysis_id: str, rating: int, comment: str = "") -> str: ...


class SQLiteRepository(HistoryRepository):
    """Local SQLite fallback repository (genuine persistence for offline/dev use)."""

    backend_name = "Local SQLite Fallback"
    is_cloud = False

    def __init__(self, db_path: Path, status_detail: str = "Supabase not configured") -> None:
        self.db_path = Path(db_path)
        self.status_detail = status_detail
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS code_analyses (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    code_hash TEXT NOT NULL,
                    source_code TEXT NOT NULL,
                    detected_language TEXT NOT NULL,
                    language_confidence REAL,
                    quality_score REAL,
                    risk_level TEXT,
                    learning_mode TEXT NOT NULL DEFAULT 'beginner',
                    static_metrics TEXT NOT NULL,
                    ml_details TEXT NOT NULL,
                    dl_insights TEXT NOT NULL,
                    genai_output TEXT,
                    genai_model TEXT,
                    engines_run TEXT NOT NULL,
                    is_truncated_for_dl INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sq_created ON code_analyses(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_sq_lang ON code_analyses(detected_language);

                CREATE TABLE IF NOT EXISTS code_comparisons (
                    id TEXT PRIMARY KEY,
                    snippet_a TEXT NOT NULL,
                    snippet_b TEXT NOT NULL,
                    similarity_score REAL NOT NULL,
                    similarity_band TEXT,
                    model_name TEXT NOT NULL,
                    comparison_label TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS code_conversions (
                    id TEXT PRIMARY KEY,
                    analysis_id TEXT,
                    source_language TEXT NOT NULL,
                    target_language TEXT NOT NULL,
                    source_code TEXT NOT NULL,
                    converted_code TEXT NOT NULL,
                    semantic_similarity REAL,
                    genai_model TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id TEXT PRIMARY KEY,
                    analysis_id TEXT,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS quiz_attempts (
                    id TEXT PRIMARY KEY,
                    analysis_id TEXT,
                    title TEXT NOT NULL,
                    language TEXT NOT NULL,
                    difficulty TEXT NOT NULL,
                    questions TEXT NOT NULL,
                    user_answers TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    total_questions INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS analysis_feedback (
                    id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    rating INTEGER NOT NULL,
                    comment TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES code_analyses(id) ON DELETE CASCADE
                );
                """
            )

    @staticmethod
    def _deserialize_analysis(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "title": row["title"],
            "code_hash": row["code_hash"],
            "source_code": row["source_code"],
            "detected_language": row["detected_language"],
            "language_confidence": row["language_confidence"],
            "quality_score": row["quality_score"],
            "risk_level": row["risk_level"],
            "learning_mode": row["learning_mode"],
            "static_metrics": json.loads(row["static_metrics"] or "{}"),
            "ml_details": json.loads(row["ml_details"] or "{}"),
            "dl_insights": json.loads(row["dl_insights"] or "{}"),
            "genai_output": json.loads(row["genai_output"]) if row["genai_output"] else None,
            "genai_model": row["genai_model"],
            "engines_run": json.loads(row["engines_run"] or "[]"),
            "is_truncated_for_dl": bool(row["is_truncated_for_dl"]),
            "created_at": row["created_at"],
        }

    def save_analysis(self, result: AnalysisResult) -> str:
        rec_id = result.id or str(uuid.uuid4())
        ml_details = {
            "language_prediction": (
                result.language_prediction.model_dump() if result.language_prediction else None
            ),
            "quality_prediction": (
                result.quality_prediction.model_dump() if result.quality_prediction else None
            ),
        }
        now_iso = result.created_at.isoformat() if result.created_at else datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO code_analyses (
                    id, title, code_hash, source_code, detected_language, language_confidence,
                    quality_score, risk_level, learning_mode, static_metrics, ml_details,
                    dl_insights, genai_output, genai_model, engines_run, is_truncated_for_dl, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec_id,
                    result.title,
                    result.code_hash,
                    result.source_code,
                    result.detected_language,
                    result.language_confidence,
                    result.quality_score,
                    result.risk_level,
                    result.learning_mode,
                    json.dumps(result.static_metrics.model_dump()),
                    json.dumps(ml_details),
                    json.dumps(result.dl_insights.model_dump() if result.dl_insights else {}),
                    json.dumps(result.genai_output.model_dump()) if result.genai_output else None,
                    result.genai_model,
                    json.dumps(result.engines_run),
                    1 if result.is_truncated_for_dl else 0,
                    now_iso,
                ),
            )
        return rec_id

    def list_analyses(
        self,
        language: str | None = None,
        risk_level: str | None = None,
        search_query: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if language and language != "All":
            clauses.append("detected_language = ?")
            params.append(language)
        if risk_level and risk_level != "All":
            clauses.append("risk_level = ?")
            params.append(risk_level)
        if search_query and search_query.strip():
            clauses.append("(title LIKE ? OR source_code LIKE ?)")
            like = f"%{search_query.strip()}%"
            params.extend([like, like])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM code_analyses {where} ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._deserialize_analysis(r) for r in rows]

    def get_analysis(self, analysis_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM code_analyses WHERE id = ?", (analysis_id,)).fetchone()
        return self._deserialize_analysis(row) if row else None

    def delete_analysis(self, analysis_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM code_analyses WHERE id = ?", (analysis_id,))
        return cur.rowcount > 0

    def save_comparison(self, snippet_a: str, snippet_b: str, comp: ComparisonResult) -> str:
        rec_id = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO code_comparisons (
                    id, snippet_a, snippet_b, similarity_score, similarity_band,
                    model_name, comparison_label, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec_id,
                    snippet_a,
                    snippet_b,
                    comp.cosine_similarity,
                    comp.similarity_band,
                    comp.model_name,
                    comp.label,
                    datetime.now(UTC).isoformat(),
                ),
            )
        return rec_id

    def list_comparisons(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM code_comparisons ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def save_conversion(
        self,
        source_language: str,
        target_language: str,
        source_code: str,
        converted_code: str,
        semantic_similarity: float | None,
        genai_model: str,
        analysis_id: str | None = None,
    ) -> str:
        rec_id = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO code_conversions (
                    id, analysis_id, source_language, target_language, source_code,
                    converted_code, semantic_similarity, genai_model, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec_id,
                    analysis_id,
                    source_language,
                    target_language,
                    source_code,
                    converted_code,
                    semantic_similarity,
                    genai_model,
                    datetime.now(UTC).isoformat(),
                ),
            )
        return rec_id

    def create_chat_session(self, title: str, analysis_id: str | None = None) -> str:
        sid = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO chat_sessions (id, analysis_id, title, created_at) VALUES (?, ?, ?, ?)",
                (sid, analysis_id, title, datetime.now(UTC).isoformat()),
            )
        return sid

    def add_chat_message(self, session_id: str, role: str, content: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO chat_messages (id, session_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
                (str(uuid.uuid4()), session_id, role, content, datetime.now(UTC).isoformat()),
            )

    def list_chat_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content, created_at FROM chat_messages WHERE session_id = ? ORDER BY created_at ASC",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def save_quiz_attempt(
        self,
        title: str,
        language: str,
        difficulty: str,
        questions: list[dict[str, Any]],
        user_answers: list[int],
        score: int,
        total_questions: int,
        analysis_id: str | None = None,
    ) -> str:
        qid = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO quiz_attempts (
                    id, analysis_id, title, language, difficulty, questions,
                    user_answers, score, total_questions, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    qid,
                    analysis_id,
                    title,
                    language,
                    difficulty,
                    json.dumps(questions),
                    json.dumps(user_answers),
                    score,
                    total_questions,
                    datetime.now(UTC).isoformat(),
                ),
            )
        return qid

    def list_quiz_attempts(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM quiz_attempts ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["questions"] = json.loads(item["questions"])
            item["user_answers"] = json.loads(item["user_answers"])
            results.append(item)
        return results

    def save_feedback(self, analysis_id: str, rating: int, comment: str = "") -> str:
        fid = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO analysis_feedback (id, analysis_id, rating, comment, created_at) VALUES (?, ?, ?, ?, ?)",
                (fid, analysis_id, int(rating), comment.strip(), datetime.now(UTC).isoformat()),
            )
        return fid


class SupabaseRepository(HistoryRepository):
    """Production Supabase PostgreSQL repository via official `supabase-py` client."""

    backend_name = "Supabase PostgreSQL"
    is_cloud = True

    def __init__(self, url: str, key: str) -> None:
        from supabase import create_client

        self.url = url
        self.client = create_client(url, key)
        self.status_detail = "Connected to Supabase"

    def ping(self) -> None:
        self.client.table("code_analyses").select("id").limit(1).execute()

    def save_analysis(self, result: AnalysisResult) -> str:
        ml_details = {
            "language_prediction": (
                result.language_prediction.model_dump() if result.language_prediction else None
            ),
            "quality_prediction": (
                result.quality_prediction.model_dump() if result.quality_prediction else None
            ),
        }
        payload = {
            "title": result.title,
            "code_hash": result.code_hash,
            "source_code": result.source_code,
            "detected_language": result.detected_language,
            "language_confidence": result.language_confidence,
            "quality_score": result.quality_score,
            "risk_level": result.risk_level,
            "learning_mode": result.learning_mode,
            "static_metrics": result.static_metrics.model_dump(),
            "ml_details": ml_details,
            "dl_insights": result.dl_insights.model_dump() if result.dl_insights else {},
            "genai_output": result.genai_output.model_dump() if result.genai_output else None,
            "genai_model": result.genai_model,
            "engines_run": result.engines_run,
            "is_truncated_for_dl": result.is_truncated_for_dl,
        }
        if result.id:
            payload["id"] = result.id
        resp = self.client.table("code_analyses").insert(payload).execute()
        if not resp.data:
            raise RepositoryError("Supabase insert returned no record.")
        return str(resp.data[0]["id"])

    def list_analyses(
        self,
        language: str | None = None,
        risk_level: str | None = None,
        search_query: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        query = self.client.table("code_analyses").select("*").order("created_at", desc=True).limit(limit)
        if language and language != "All":
            query = query.eq("detected_language", language)
        if risk_level and risk_level != "All":
            query = query.eq("risk_level", risk_level)
        if search_query and search_query.strip():
            term = search_query.strip()
            query = query.or_(f"title.ilike.%{term}%,source_code.ilike.%{term}%")
        resp = query.execute()
        return list(resp.data or [])

    def get_analysis(self, analysis_id: str) -> dict[str, Any] | None:
        resp = self.client.table("code_analyses").select("*").eq("id", analysis_id).limit(1).execute()
        return resp.data[0] if resp.data else None

    def delete_analysis(self, analysis_id: str) -> bool:
        resp = self.client.table("code_analyses").delete().eq("id", analysis_id).execute()
        return bool(resp.data)

    def save_comparison(self, snippet_a: str, snippet_b: str, comp: ComparisonResult) -> str:
        resp = (
            self.client.table("code_comparisons")
            .insert(
                {
                    "snippet_a": snippet_a,
                    "snippet_b": snippet_b,
                    "similarity_score": comp.cosine_similarity,
                    "similarity_band": comp.similarity_band,
                    "model_name": comp.model_name,
                    "comparison_label": comp.label,
                }
            )
            .execute()
        )
        return str(resp.data[0]["id"]) if resp.data else ""

    def list_comparisons(self, limit: int = 50) -> list[dict[str, Any]]:
        resp = (
            self.client.table("code_comparisons")
            .select("*")
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return list(resp.data or [])

    def save_conversion(
        self,
        source_language: str,
        target_language: str,
        source_code: str,
        converted_code: str,
        semantic_similarity: float | None,
        genai_model: str,
        analysis_id: str | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "source_language": source_language,
            "target_language": target_language,
            "source_code": source_code,
            "converted_code": converted_code,
            "semantic_similarity": semantic_similarity,
            "genai_model": genai_model,
        }
        if analysis_id:
            payload["analysis_id"] = analysis_id
        resp = self.client.table("code_conversions").insert(payload).execute()
        return str(resp.data[0]["id"]) if resp.data else ""

    def create_chat_session(self, title: str, analysis_id: str | None = None) -> str:
        payload: dict[str, Any] = {"title": title}
        if analysis_id:
            payload["analysis_id"] = analysis_id
        resp = self.client.table("chat_sessions").insert(payload).execute()
        return str(resp.data[0]["id"])

    def add_chat_message(self, session_id: str, role: str, content: str) -> None:
        self.client.table("chat_messages").insert(
            {"session_id": session_id, "role": role, "content": content}
        ).execute()

    def list_chat_messages(self, session_id: str) -> list[dict[str, Any]]:
        resp = (
            self.client.table("chat_messages")
            .select("role,content,created_at")
            .eq("session_id", session_id)
            .order("created_at", desc=False)
            .execute()
        )
        return list(resp.data or [])

    def save_quiz_attempt(
        self,
        title: str,
        language: str,
        difficulty: str,
        questions: list[dict[str, Any]],
        user_answers: list[int],
        score: int,
        total_questions: int,
        analysis_id: str | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "title": title,
            "language": language,
            "difficulty": difficulty,
            "questions": questions,
            "user_answers": user_answers,
            "score": score,
            "total_questions": total_questions,
        }
        if analysis_id:
            payload["analysis_id"] = analysis_id
        resp = self.client.table("quiz_attempts").insert(payload).execute()
        return str(resp.data[0]["id"]) if resp.data else ""

    def list_quiz_attempts(self, limit: int = 100) -> list[dict[str, Any]]:
        resp = (
            self.client.table("quiz_attempts")
            .select("*")
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return list(resp.data or [])

    def save_feedback(self, analysis_id: str, rating: int, comment: str = "") -> str:
        resp = (
            self.client.table("analysis_feedback")
            .insert({"analysis_id": analysis_id, "rating": int(rating), "comment": comment.strip()})
            .execute()
        )
        return str(resp.data[0]["id"]) if resp.data else ""


def build_repository(settings: AppSettings) -> HistoryRepository:
    """Create the active repository based on configuration and connectivity."""
    if settings.supabase_configured:
        try:
            repo = SupabaseRepository(settings.supabase_url, settings.supabase_key)
            repo.ping()
            return repo
        except Exception as exc:
            if not settings.enable_local_fallback:
                raise RepositoryError(f"Failed to connect to Supabase: {exc}") from exc
            return SQLiteRepository(
                settings.local_db_path,
                status_detail=f"Supabase unreachable ({type(exc).__name__}); using SQLite fallback",
            )

    if not settings.enable_local_fallback:
        raise RepositoryError(
            "Supabase is not configured and ENABLE_LOCAL_FALLBACK is false. "
            "See docs/SETUP_GEMINI_SUPABASE.md."
        )
    return SQLiteRepository(
        settings.local_db_path,
        status_detail="Supabase not configured — running genuine local SQLite storage",
    )
