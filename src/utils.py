"""Shared helper utilities (hashing, AST check, diffs, risk bands, formatting)."""

from __future__ import annotations

import ast
import difflib
import hashlib
from typing import Literal


def hash_code(code: str) -> str:
    """Compute a deterministic SHA-256 hash of normalized source code."""
    normalized = code.replace("\r\n", "\n").replace("\r", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def check_python_syntax(code: str) -> tuple[bool, str | None]:
    """Validate Python syntax strictly via ast.parse() — zero code execution."""
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as exc:
        line_info = f"line {exc.lineno}" if exc.lineno else "unknown line"
        msg = exc.msg or "Invalid Python syntax"
        return False, f"SyntaxError at {line_info}: {msg}"
    except ValueError as exc:
        return False, f"ValueError while parsing Python AST: {exc}"


def score_to_risk(score: float) -> Literal["Low", "Moderate", "High"]:
    """Map a 0-100 quality score to an interpretable maintenance risk band."""
    if score >= 75.0:
        return "Low"
    if score >= 50.0:
        return "Moderate"
    return "High"


def similarity_to_band(similarity: float) -> str:
    """Human-friendly description for UniXcoder cosine similarity scores."""
    if similarity >= 0.90:
        return "Near-identical / Very High"
    if similarity >= 0.75:
        return "High semantic similarity"
    if similarity >= 0.55:
        return "Moderate similarity"
    if similarity >= 0.35:
        return "Weak similarity"
    return "Low / Unrelated"


def build_unified_diff(code_a: str, code_b: str, label_a: str = "Original", label_b: str = "Modified") -> str:
    """Return a clean unified diff string between two snippets."""
    lines_a = code_a.replace("\r\n", "\n").splitlines(keepends=False)
    lines_b = code_b.replace("\r\n", "\n").splitlines(keepends=False)
    diff = difflib.unified_diff(lines_a, lines_b, fromfile=label_a, tofile=label_b, lineterm="")
    return "\n".join(diff)


def derive_snippet_title(code: str, language: str = "Code") -> str:
    """Create a concise human-readable title from the first meaningful line."""
    for raw_line in code.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "//", "/*", "*", "--", "<!--")):
            continue
        snippet = line[:54] + ("..." if len(line) > 54 else "")
        return f"{language}: {snippet}"
    return f"{language} snippet"


def extension_for_language(language: str) -> str:
    """Map display language names to common file extensions."""
    return {
        "Python": "py",
        "JavaScript": "js",
        "TypeScript": "ts",
        "Java": "java",
        "C++": "cpp",
        "C": "c",
        "Go": "go",
        "Rust": "rs",
        "SQL": "sql",
        "HTML/CSS": "html",
    }.get(language, "txt")
