"""Unit tests for deterministic static AST & heuristic code analysis."""

from src.static_analysis import (
    analyze_static,
    compute_rubric_quality_score,
    static_metrics_to_ml_features,
)


def test_clean_python_ast_metrics():
    code = (
        'def add(a: int, b: int) -> int:\n'
        '    """Add two numbers."""\n'
        '    return a + b\n'
    )
    m = analyze_static(code, "Python")
    assert m.analysis_depth == "full_ast"
    assert m.syntax_valid is True
    assert m.function_count == 1
    assert m.missing_docstring_count == 0
    assert m.maintainability_index is not None
    assert compute_rubric_quality_score(m) >= 75.0


def test_python_syntax_error_handled_safely():
    bad = "def broken(x)\n    return x\n"
    m = analyze_static(bad, "Python")
    assert m.syntax_valid is False
    assert m.syntax_error is not None
    assert any(i.rule_id == "PY-SYNTAX" for i in m.issues)
    assert compute_rubric_quality_score(m) < 25.0


def test_python_smells_and_recursion_detected():
    smelly = (
        "def rec(n, acc=[]):\n"
        "    if n <= 0:\n"
        "        return acc\n"
        "    try:\n"
        "        if n > 1:\n"
        "            for i in range(n):\n"
        "                if i % 2 == 0:\n"
        "                    acc.append(eval('1+1'))\n"
        "    except:\n"
        "        pass\n"
        "    return rec(n - 1, acc)\n"
    )
    m = analyze_static(smelly, "Python")
    assert m.syntax_valid is True
    assert m.bare_except_count == 1
    assert m.mutable_default_count == 1
    assert m.has_recursion_hint is True
    assert m.max_nesting_depth >= 4
    rule_ids = {i.rule_id for i in m.issues}
    assert {"PY-BARE-EXCEPT", "PY-MUTABLE-DEFAULT", "PY-DYNAMIC-EXEC", "PY-DEEP-NESTING"} <= rule_ids


def test_non_python_heuristic_metrics():
    sql = "SELECT * FROM orders WHERE status = 'open';"
    m = analyze_static(sql, "SQL")
    assert m.analysis_depth == "basic"
    assert m.syntax_valid is None
    assert any(i.rule_id == "SQL-SELECT-STAR" for i in m.issues)

    js = "function greet(name) {\n  if (!name) return 'hi';\n  return `hello ${name}`;\n}\n"
    mj = analyze_static(js, "JavaScript")
    assert mj.analysis_depth == "heuristic"
    assert mj.syntax_valid is None
    assert mj.function_count >= 1

    feats = static_metrics_to_ml_features(mj)
    assert "cyclomatic_complexity" in feats
    assert "has_syntax_error" in feats
