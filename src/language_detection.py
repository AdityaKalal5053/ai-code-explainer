"""Conservative deterministic safeguard for uncertain ML language predictions.

Zero external dependencies, zero code execution (uses ``ast.parse`` and
``tokenize`` only), and safe for Cloud-Lite deployments. Never treats a bare
successful ``ast.parse()`` as proof that input is Python — requires explicit
Python-specific syntax cues.

Known limitation / documented ambiguity:
A standalone ``print("...")`` call without a trailing semicolon is valid syntax
in Python as well as some languages outside the 10 supported classes (such as
Swift, Ruby, Kotlin, Lua, and R). It is kept as a beginner-friendly Python cue
when ML confidence is uncertain and no non-Python cues are present.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass

from src.schemas import LanguagePrediction, LanguageResolutionMethod

LOW_CONFIDENCE_THRESHOLD = 0.60
LOW_MARGIN_THRESHOLD = 0.15

_PYTHON_ITER_HELPERS = frozenset({"range", "enumerate", "zip", "reversed", "sorted"})
_C_INCLUDE_RE = re.compile(r"^\s*#\s*include\s*[<\"].+[\">]")


@dataclass(frozen=True)
class LanguageResolution:
    """Final language resolution keeping original ML prediction intact."""

    resolved_language: str
    method: LanguageResolutionMethod
    note: str
    is_uncertain: bool
    evidence: tuple[str, ...] = ()


def _tokenize_safe(code: str) -> list[tokenize.TokenInfo]:
    """Tokenize Python source safely without raising on partial/malformed tokens."""
    try:
        return list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError):
        return []


def _has_c_include_directive(tokens: list[tokenize.TokenInfo]) -> bool:
    """Detect C/C++ ``#include <...>`` comments without matching inside Python strings."""
    return any(tok.type == tokenize.COMMENT and _C_INCLUDE_RE.match(tok.string) for tok in tokens)


def _lines_ending_with_semicolon(tokens: list[tokenize.TokenInfo]) -> set[int]:
    """Return 1-based line numbers whose last code token (ignoring comments) is ``;``."""
    last_code_token_by_line: dict[int, str] = {}
    for tok in tokens:
        if tok.type in {
            tokenize.COMMENT,
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.ENDMARKER,
        }:
            continue
        last_code_token_by_line[tok.start[0]] = tok.string
    return {lineno for lineno, text in last_code_token_by_line.items() if text == ";"}


def detect_strong_python_syntax(code: str) -> tuple[str, ...]:
    """Return concrete Python-specific syntax cues found via ``ast.parse``.

    Parses strictly with ``ast.parse()`` first so non-Python syntax embedded
    inside Python triple-quoted string literals (e.g. SQL, HTML, or JS snippets)
    never suppresses genuine Python detection. Real JS/TS/Java/C/C++/Go/Rust/SQL/HTML
    declarations fail ``ast.parse()`` immediately.

    Returns an empty tuple when:
    - ``code`` does not parse as valid Python AST,
    - ``code`` contains a C/C++ ``#include <...>`` directive comment, or
    - ``code`` only contains ambiguous statements (e.g. ``x = 1``,
      ``result = a + b``, ``foo()``) without Python-specific syntax.
    """
    stripped = code.strip()
    if not stripped:
        return ()

    try:
        tree = ast.parse(stripped)
    except (SyntaxError, ValueError):
        return ()

    tokens = _tokenize_safe(stripped)
    if _has_c_include_directive(tokens):
        return ()
    semicolon_lines = _lines_ending_with_semicolon(tokens)

    lines = stripped.splitlines()
    cues: list[str] = []

    def _add(label: str) -> None:
        if label not in cues:
            cues.append(label)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _add("def function definition")
            if getattr(node, "body", None) and any(
                getattr(stmt, "col_offset", 0) > node.col_offset for stmt in node.body
            ):
                _add("indented Python block")
        elif isinstance(node, ast.ClassDef):
            _add("class ...: block definition")
        elif isinstance(node, ast.ImportFrom):
            _add("from ... import statement")
        elif isinstance(node, ast.ExceptHandler):
            _add("except exception handler")
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            _add("with context manager")
        elif isinstance(node, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
            _add("Python comprehension")
        elif isinstance(node, ast.If):
            if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
                child_line = node.orelse[0].lineno - 1
                if 0 <= child_line < len(lines) and lines[child_line].lstrip().startswith("elif"):
                    _add("elif branch")
        elif isinstance(node, ast.For):
            iter_node = node.iter
            if (
                isinstance(iter_node, ast.Call)
                and isinstance(iter_node.func, ast.Name)
                and iter_node.func.id in _PYTHON_ITER_HELPERS
            ):
                _add(f"for ... in {iter_node.func.id}(...) loop")
            elif isinstance(iter_node, ast.Call) and isinstance(iter_node.func, ast.Attribute):
                if iter_node.func.attr in {"items", "keys", "values"}:
                    _add(f"for ... in .{iter_node.func.attr}() loop")
        elif (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "print"
        ):
            end_lineno = getattr(node, "end_lineno", None) or node.lineno
            if end_lineno not in semicolon_lines:
                _add("print() call")

    return tuple(cues)


def resolve_language_prediction(code: str, ml_pred: LanguagePrediction) -> LanguageResolution:
    """Resolve final language from an ML prediction using conservative safeguards.

    - Confident ML predictions (``low_confidence=False``) are preserved untouched.
    - Uncertain ML predictions (low top-1 probability or narrow top-1/top-2 margin)
      are refined to Python **only** when strong Python-specific AST syntax cues
      are present.
    - Otherwise, the prediction remains transparently marked ``uncertain``.
    """
    margin = ml_pred.confidence_margin
    if margin is None:
        if len(ml_pred.top_predictions) >= 2:
            margin = max(0.0, ml_pred.top_predictions[0][1] - ml_pred.top_predictions[1][1])
        else:
            margin = ml_pred.confidence

    is_uncertain = (
        ml_pred.low_confidence
        or ml_pred.confidence < LOW_CONFIDENCE_THRESHOLD
        or margin < LOW_MARGIN_THRESHOLD
    )

    if not is_uncertain:
        return LanguageResolution(
            resolved_language=ml_pred.predicted_language,
            method="ml",
            note=(
                f"Detected by ML classifier ({ml_pred.predicted_language}, "
                f"{ml_pred.confidence:.1%} confidence, margin {margin:.1%})."
            ),
            is_uncertain=False,
        )

    py_cues = detect_strong_python_syntax(code)
    if py_cues:
        cue_summary = ", ".join(py_cues)
        if ml_pred.predicted_language == "Python":
            note = (
                f"Low ML confidence ({ml_pred.confidence:.1%}, margin {margin:.1%}); "
                f"confirmed as Python via AST syntax evidence ({cue_summary})."
            )
        else:
            note = (
                f"Low ML confidence ({ml_pred.predicted_language} at {ml_pred.confidence:.1%}, "
                f"margin {margin:.1%}); refined to Python via AST syntax evidence ({cue_summary})."
            )
        return LanguageResolution(
            resolved_language="Python",
            method="deterministic_refinement",
            note=note,
            is_uncertain=False,
            evidence=py_cues,
        )

    return LanguageResolution(
        resolved_language=ml_pred.predicted_language,
        method="uncertain",
        note=(
            f"Uncertain ML prediction ({ml_pred.predicted_language} at {ml_pred.confidence:.1%}, "
            f"margin {margin:.1%}): insufficient language-specific syntax evidence to confirm. "
            "Select the language manually if this guess is incorrect."
        ),
        is_uncertain=True,
    )
