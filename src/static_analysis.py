"""Deterministic static analysis engine (Python AST + radon, safe cross-language heuristics).

SECURITY GUARANTEE: User-submitted code is NEVER executed (no eval, exec, or subprocess).
"""

from __future__ import annotations

import ast
import re
from collections import Counter

from radon.complexity import cc_visit
from radon.metrics import h_visit, mi_visit

from src.schemas import StaticIssue, StaticMetrics
from src.utils import check_python_syntax

_BRACE_LANGUAGES = {"JavaScript", "TypeScript", "Java", "C", "C++", "Go", "Rust"}

_FUNC_PATTERNS: dict[str, re.Pattern[str]] = {
    "JavaScript": re.compile(
        r"\b(?:async\s+)?function\s+\w+\s*\(|\b(?:const|let|var)\s+\w+\s*=\s*(?:async\s*)?\([^)]*\)\s*=>"
    ),
    "TypeScript": re.compile(
        r"\b(?:async\s+)?function\s+\w+\s*[<(]|\b(?:const|let|var)\s+\w+\s*=\s*(?:async\s*)?\([^)]*\)\s*(?::[^=]+)?=>"
    ),
    "Java": re.compile(
        r"\b(?:public|private|protected|static|\s)+\s[\w<>\[\]]+\s+\w+\s*\([^;]*\)\s*\{"
    ),
    "C": re.compile(r"\b(?:int|void|char|float|double|long|short|struct\s+\w+)\s*\*?\s*\w+\s*\([^;]*\)\s*\{"),
    "C++": re.compile(
        r"\b(?:int|void|char|float|double|bool|auto|std::\w+|string|vector<[^>]+>)\s*[&*]?\s*(?:\w+::)?\w+\s*\([^;]*\)\s*(?:const\s*)?\{"
    ),
    "Go": re.compile(r"\bfunc\s+(?:\([^)]*\)\s*)?\w*\s*\("),
    "Rust": re.compile(r"\b(?:pub\s+)?(?:async\s+)?fn\s+\w+"),
}

_CLASS_PATTERN = re.compile(r"\b(?:class|struct|interface|enum|trait|record)\s+\w+")
_IMPORT_PATTERN = re.compile(r"^\s*(?:import\s+|from\s+|#include\s+|using\s+|use\s+|require\s*\()", re.M)
_LOOP_PATTERN = re.compile(r"\b(?:for|while|foreach|loop)\b")
_BRANCH_PATTERN = re.compile(r"\b(?:if|else\s+if|elif|case|catch|switch)\b|&&|\|\||\?")
_TOKEN_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _line_stats(code: str, comment_prefixes: tuple[str, ...]) -> dict[str, float | int]:
    lines = code.splitlines()
    loc = len(lines)
    blank = 0
    comment = 0
    code_lines: list[str] = []
    in_block_comment = False

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            blank += 1
            continue

        if in_block_comment:
            comment += 1
            if "*/" in stripped or "-->" in stripped:
                in_block_comment = False
            continue

        if stripped.startswith(("/*", "<!--")):
            comment += 1
            if "*/" not in stripped and "-->" not in stripped:
                in_block_comment = True
            continue

        if stripped.startswith(comment_prefixes):
            comment += 1
            continue

        code_lines.append(stripped)

    sloc = len(code_lines)
    lengths = [len(ln) for ln in lines if ln.strip()]
    avg_len = sum(lengths) / len(lengths) if lengths else 0.0
    max_len = max(lengths) if lengths else 0
    long_ratio = sum(1 for ln_len in lengths if ln_len > 100) / len(lengths) if lengths else 0.0

    counts = Counter(code_lines)
    dup_lines = sum(c - 1 for c in counts.values() if c > 1)
    dup_ratio = dup_lines / sloc if sloc else 0.0

    tokens = _TOKEN_PATTERN.findall(code)
    uniq_ratio = len(set(tokens)) / len(tokens) if tokens else 0.0

    comment_ratio = comment / (sloc + comment) if (sloc + comment) else 0.0

    return {
        "loc": loc,
        "sloc": sloc,
        "blank_lines": blank,
        "comment_lines": comment,
        "comment_ratio": round(comment_ratio, 4),
        "avg_line_length": round(avg_len, 2),
        "max_line_length": max_len,
        "long_line_ratio": round(long_ratio, 4),
        "duplicate_line_ratio": round(dup_ratio, 4),
        "unique_token_ratio": round(uniq_ratio, 4),
    }


def _python_max_nesting(tree: ast.AST) -> int:
    """Compute maximum nesting depth of control-flow blocks in a Python AST."""
    nesting_nodes = (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.With,
        ast.AsyncWith,
        ast.Try,
        ast.Match,
    )

    def walk_depth(node: ast.AST, current: int) -> int:
        best = current
        for child in ast.iter_child_nodes(node):
            next_depth = current + 1 if isinstance(child, nesting_nodes) else current
            if isinstance(child, ast.If) and isinstance(node, ast.If) and child in node.orelse:
                # elif is a sibling branch, not deeper nesting
                next_depth = current
            best = max(best, walk_depth(child, next_depth))
        return best

    return walk_depth(tree, 0)


def _python_recursion_hint(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_name = node.name
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                    if sub.func.id == fn_name:
                        return True
    return False


def _analyze_python(code: str) -> StaticMetrics:
    stats = _line_stats(code, ("#",))
    syntax_ok, syntax_err = check_python_syntax(code)
    issues: list[StaticIssue] = []
    notes: list[str] = ["Full Python AST and radon structural metrics."]

    if not syntax_ok:
        issues.append(
            StaticIssue(
                severity="Critical",
                rule_id="PY-SYNTAX",
                message=syntax_err or "Invalid Python syntax",
                suggestion="Fix the syntax error before running full structural or runtime analysis.",
            )
        )
        return StaticMetrics(
            language_used="Python",
            analysis_depth="full_ast",
            syntax_valid=False,
            syntax_error=syntax_err,
            issues=issues,
            notes=notes + ["AST metrics skipped because syntax parsing failed."],
            smell_count=1,
            **stats,
        )

    tree = ast.parse(code)
    func_nodes = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    class_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    import_nodes = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    loop_nodes = [n for n in ast.walk(tree) if isinstance(n, (ast.For, ast.AsyncFor, ast.While))]

    max_nesting = _python_max_nesting(tree)
    has_recursion = _python_recursion_hint(tree)

    bare_except = 0
    mutable_defaults = 0
    missing_docstrings = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            bare_except += 1
            issues.append(
                StaticIssue(
                    line_number=node.lineno,
                    severity="High",
                    rule_id="PY-BARE-EXCEPT",
                    message="Bare 'except:' catches system-exiting exceptions and hides bugs.",
                    suggestion="Catch a specific exception type (e.g., ValueError, KeyError, Exception).",
                )
            )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec"}:
                issues.append(
                    StaticIssue(
                        line_number=node.lineno,
                        severity="High",
                        rule_id="PY-DYNAMIC-EXEC",
                        message=f"Call to '{node.func.id}()' introduces code-injection security risk.",
                        suggestion="Replace dynamic execution with safe parsing (e.g., ast.literal_eval) or explicit logic.",
                    )
                )

    for fn in func_nodes:
        defaults = list(fn.args.defaults) + [d for d in fn.args.kw_defaults if d is not None]
        for d in defaults:
            if isinstance(d, (ast.List, ast.Dict, ast.Set)):
                mutable_defaults += 1
                issues.append(
                    StaticIssue(
                        line_number=fn.lineno,
                        severity="High",
                        rule_id="PY-MUTABLE-DEFAULT",
                        message=f"Function '{fn.name}' uses a mutable default argument.",
                        suggestion="Use None as the default and initialize a fresh list/dict/set inside the function.",
                    )
                )
        if not ast.get_docstring(fn) and not fn.name.startswith("_"):
            missing_docstrings += 1
            if stats["sloc"] >= 10:
                issues.append(
                    StaticIssue(
                        line_number=fn.lineno,
                        severity="Low",
                        rule_id="PY-DOCSTRING",
                        message=f"Public function '{fn.name}' is missing a docstring.",
                        suggestion="Add a short docstring describing purpose, parameters, and return value.",
                    )
                )

    if max_nesting >= 4:
        issues.append(
            StaticIssue(
                severity="Medium",
                rule_id="PY-DEEP-NESTING",
                message=f"Maximum nesting depth is {max_nesting} (>= 4), reducing readability.",
                suggestion="Flatten nested logic with early returns, guard clauses, or helper functions.",
            )
        )

    if stats["max_line_length"] > 120:
        issues.append(
            StaticIssue(
                severity="Low",
                rule_id="PY-LONG-LINE",
                message=f"Longest line is {stats['max_line_length']} characters (> 120).",
                suggestion="Wrap long expressions for PEP 8 readability.",
            )
        )

    # Radon metrics (safe wrappers)
    avg_cc = 1.0
    max_cc = 1.0
    try:
        blocks = cc_visit(code)
        if blocks:
            complexities = [b.complexity for b in blocks]
            avg_cc = sum(complexities) / len(complexities)
            max_cc = max(complexities)
        else:
            # Module-level branches count fallback
            branch_hits = sum(
                1
                for n in ast.walk(tree)
                if isinstance(n, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp))
            )
            avg_cc = float(1 + branch_hits)
            max_cc = avg_cc
    except Exception:
        avg_cc = float(1 + len(loop_nodes))
        max_cc = avg_cc

    cyclomatic = round(max(avg_cc, max_cc * 0.85), 2)

    mi_score: float | None = None
    try:
        mi_score = round(float(mi_visit(code, multi=True)), 2)
    except Exception:
        mi_score = None

    halstead_vol: float | None = None
    try:
        h_report = h_visit(code)
        halstead_vol = round(float(h_report.total.volume), 2)
    except Exception:
        halstead_vol = None

    if cyclomatic >= 10:
        issues.append(
            StaticIssue(
                severity="Medium",
                rule_id="PY-HIGH-CC",
                message=f"Cyclomatic complexity is {cyclomatic} (high branching).",
                suggestion="Split complex branches into focused, independently testable functions.",
            )
        )

    smell_count = bare_except + mutable_defaults + (1 if max_nesting >= 4 else 0) + (
        1 if stats["max_line_length"] > 120 else 0
    )

    return StaticMetrics(
        language_used="Python",
        analysis_depth="full_ast",
        syntax_valid=True,
        syntax_error=None,
        function_count=len(func_nodes),
        class_count=len(class_nodes),
        import_count=len(import_nodes),
        loop_count=len(loop_nodes),
        has_recursion_hint=has_recursion,
        max_nesting_depth=max_nesting,
        cyclomatic_complexity=cyclomatic,
        maintainability_index=mi_score,
        halstead_volume=halstead_vol,
        smell_count=smell_count,
        bare_except_count=bare_except,
        mutable_default_count=mutable_defaults,
        missing_docstring_count=missing_docstrings,
        issues=issues,
        notes=notes,
        **stats,
    )


def _brace_max_nesting(code: str) -> int:
    """Estimate maximum brace nesting depth outside simple string literals."""
    depth = 0
    best = 0
    in_str: str | None = None
    escaped = False
    for ch in code:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if in_str:
            if ch == in_str:
                in_str = None
            continue
        if ch in ('"', "'", "`"):
            in_str = ch
            continue
        if ch == "{":
            depth += 1
            best = max(best, depth)
        elif ch == "}":
            depth = max(0, depth - 1)
    return best


def _analyze_heuristic(code: str, language: str) -> StaticMetrics:
    issues: list[StaticIssue] = []
    if language == "SQL":
        stats = _line_stats(code, ("--",))
        upper = code.upper()
        joins = len(re.findall(r"\bJOIN\b", upper))
        subqueries = max(0, len(re.findall(r"\bSELECT\b", upper)) - 1)
        wheres = len(re.findall(r"\bWHERE\b", upper))
        complexity = round(1.0 + joins * 1.5 + subqueries * 2.0 + wheres * 0.5, 2)
        smells = 0
        if "SELECT *" in upper:
            smells += 1
            issues.append(
                StaticIssue(
                    severity="Medium",
                    rule_id="SQL-SELECT-STAR",
                    message="Query uses 'SELECT *', which can fetch unnecessary columns.",
                    suggestion="Explicitly list required columns for clarity and performance.",
                )
            )
        return StaticMetrics(
            language_used="SQL",
            analysis_depth="basic",
            syntax_valid=None,
            loop_count=0,
            max_nesting_depth=subqueries,
            cyclomatic_complexity=complexity,
            smell_count=smells,
            issues=issues,
            notes=[
                "Basic SQL clause heuristics only. Local SQL syntax validation is not performed."
            ],
            **stats,
        )

    if language == "HTML/CSS":
        stats = _line_stats(code, ("/*",))
        tags = len(re.findall(r"<[a-zA-Z][^>]*>", code))
        rules = len(re.findall(r"\{[^}]*\}", code))
        nesting = _brace_max_nesting(code)
        complexity = round(1.0 + (tags / 12.0) + (rules / 6.0), 2)
        smells = 1 if "style=" in code.lower() else 0
        if smells:
            issues.append(
                StaticIssue(
                    severity="Low",
                    rule_id="HTML-INLINE-STYLE",
                    message="Inline 'style=' attributes detected.",
                    suggestion="Move visual styling into reusable CSS classes.",
                )
            )
        return StaticMetrics(
            language_used="HTML/CSS",
            analysis_depth="basic",
            syntax_valid=None,
            max_nesting_depth=nesting,
            cyclomatic_complexity=complexity,
            smell_count=smells,
            issues=issues,
            notes=[
                "Basic markup/stylesheet metrics only. Local HTML/CSS validation is not performed."
            ],
            **stats,
        )

    # Brace/keyword heuristic languages
    stats = _line_stats(code, ("//", "#"))
    func_pat = _FUNC_PATTERNS.get(language)
    func_count = len(func_pat.findall(code)) if func_pat else 0
    class_count = len(_CLASS_PATTERN.findall(code))
    import_count = len(_IMPORT_PATTERN.findall(code))
    loop_count = len(_LOOP_PATTERN.findall(code))
    branch_count = len(_BRANCH_PATTERN.findall(code))
    nesting = _brace_max_nesting(code)
    complexity = round(1.0 + branch_count * 0.8 + loop_count * 1.0, 2)

    smells = 0
    if nesting >= 5:
        smells += 1
        issues.append(
            StaticIssue(
                severity="Medium",
                rule_id="GEN-DEEP-NESTING",
                message=f"Estimated brace nesting depth is {nesting} (>= 5).",
                suggestion="Extract helper functions or use early returns to reduce nesting.",
            )
        )
    if stats["max_line_length"] > 120:
        smells += 1
        issues.append(
            StaticIssue(
                severity="Low",
                rule_id="GEN-LONG-LINE",
                message=f"Longest line is {stats['max_line_length']} characters (> 120).",
                suggestion="Break long lines to improve readability.",
            )
        )

    depth = "heuristic" if language in _BRACE_LANGUAGES else "basic"
    return StaticMetrics(
        language_used=language,
        analysis_depth=depth,
        syntax_valid=None,
        function_count=func_count,
        class_count=class_count,
        import_count=import_count,
        loop_count=loop_count,
        max_nesting_depth=nesting,
        cyclomatic_complexity=complexity,
        smell_count=smells,
        issues=issues,
        notes=[
            f"Heuristic regex/brace metrics for {language}. "
            "Full AST metrics and local syntax checks are Python-only."
        ],
        **stats,
    )


def analyze_static(code: str, language: str = "Python") -> StaticMetrics:
    """Extract deterministic structural metrics for the specified language."""
    if language == "Python":
        return _analyze_python(code)
    return _analyze_heuristic(code, language)


def compute_rubric_quality_score(metrics: StaticMetrics) -> float:
    """Documented deterministic engineering quality rubric (0-100).

    Used transparently both as:
      1. The baseline quality target in `data/code_dataset.csv` for training the ML regressor.
      2. A reference baseline shown alongside the ML prediction for explainability.
    """
    if metrics.syntax_valid is False:
        return 12.0

    # Base score derived from Maintainability Index (Python) or complexity proxy
    if metrics.maintainability_index is not None:
        base = max(0.0, min(100.0, metrics.maintainability_index))
    else:
        base = 88.0 - (metrics.cyclomatic_complexity - 1.0) * 3.0

    # Documentation bonus / small penalty
    doc_adj = 0.0
    if metrics.sloc >= 8:
        if metrics.comment_ratio >= 0.12:
            doc_adj = 5.0
        elif metrics.comment_ratio >= 0.05:
            doc_adj = 2.0
        else:
            doc_adj = -3.0

    # Structural penalties
    nesting_pen = max(0, metrics.max_nesting_depth - 2) * 4.5
    cc_pen = max(0.0, metrics.cyclomatic_complexity - 6.0) * 2.5
    line_pen = metrics.long_line_ratio * 18.0
    dup_pen = metrics.duplicate_line_ratio * 20.0
    smell_pen = metrics.bare_except_count * 10.0 + metrics.mutable_default_count * 9.0
    generic_smell_pen = max(0, metrics.smell_count - metrics.bare_except_count - metrics.mutable_default_count) * 4.0

    # Blend slightly toward clean readable midpoint for very tiny valid snippets
    score = base + doc_adj - nesting_pen - cc_pen - line_pen - dup_pen - smell_pen - generic_smell_pen
    if metrics.sloc <= 5 and metrics.syntax_valid is not False and metrics.smell_count == 0:
        score = max(score, 78.0)

    return round(max(0.0, min(100.0, score)), 2)


def static_metrics_to_ml_features(metrics: StaticMetrics) -> dict[str, float]:
    """Convert StaticMetrics into the exact numeric feature dict consumed by ML quality model."""
    return {
        "sloc": float(metrics.sloc),
        "comment_ratio": float(metrics.comment_ratio),
        "cyclomatic_complexity": float(metrics.cyclomatic_complexity),
        "max_nesting_depth": float(metrics.max_nesting_depth),
        "avg_line_length": float(metrics.avg_line_length),
        "max_line_length": float(metrics.max_line_length),
        "long_line_ratio": float(metrics.long_line_ratio),
        "duplicate_line_ratio": float(metrics.duplicate_line_ratio),
        "unique_token_ratio": float(metrics.unique_token_ratio),
        "function_count": float(metrics.function_count),
        "loop_count": float(metrics.loop_count),
        "smell_count": float(metrics.smell_count),
        "bare_except_count": float(metrics.bare_except_count),
        "mutable_default_count": float(metrics.mutable_default_count),
        "has_syntax_error": 1.0 if metrics.syntax_valid is False else 0.0,
    }
