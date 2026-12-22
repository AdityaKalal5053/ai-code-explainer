"""Unit tests for ``src.language_features`` (Stage 2B-4B Checkpoint 1).

Scope notes:
- Static AST/source equivalence compares ``src/language_features.py`` against
  ``scripts/compare_language_models_v2.py`` via ``ast.parse()`` ONLY
  (never imports or executes the historical experiment script).
- Behavioral tests exercise ``src.language_features`` on fresh deterministic
  synthetic probes (zero classifier fitting, zero ``.joblib`` writes, zero
  frozen benchmark access). They are behavioral/contract tests — NOT
  independent dynamic cross-implementation parity proof.
- Dynamic feature-output matrix parity against an executed historical
  Stage 2B-3B reference remains explicitly DEFERRED to a separately approved
  verification stage.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.language_features import (
    E1_PATTERNS,
    E2_EXTRA_PATTERNS,
    E2_PATTERNS,
    E3_FEATURE_PIPELINE_VERSION,
    RegexSyntaxTransformer,
    build_e3_feature_pipeline,
    has_strong_python_structure,
    mask_python_string_literals,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _extract_assigned_literal(tree: ast.Module, name: str) -> Any:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    return ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == name and node.value is not None:
                return ast.literal_eval(node.value)
    raise KeyError(name)


def _extract_frozenset_literal(tree: ast.Module, name: str) -> frozenset[Any]:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    return frozenset(ast.literal_eval(node.value.args[0]))  # type: ignore[attr-defined]
    raise KeyError(name)


def _extract_def_node(tree: ast.Module, name: str) -> ast.FunctionDef | ast.ClassDef:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return node
    raise KeyError(name)


def _kw_map(call: ast.Call) -> dict[str, str]:
    return {kw.arg: ast.dump(kw.value) for kw in call.keywords if kw.arg is not None}


def test_import_has_no_config_dotenv_or_dl_side_effects():
    code = (
        "import sys\n"
        "import src.language_features\n"
        "for mod in ('src.config', 'dotenv', 'torch', 'transformers', 'streamlit'):\n"
        "    assert mod not in sys.modules, f'Unexpected import: {mod}'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_static_ast_equivalence_with_stage2b3b_v2():
    """Pure static AST/source check — never imports or executes compare_language_models_v2.py."""
    src_tree = ast.parse((PROJECT_ROOT / "src" / "language_features.py").read_text(encoding="utf-8"))
    v2_tree = ast.parse(
        (PROJECT_ROOT / "scripts" / "compare_language_models_v2.py").read_text(encoding="utf-8")
    )

    for const_name in ("BASE_TOKEN_PATTERN", "E1_PATTERNS", "E2_EXTRA_PATTERNS"):
        assert _extract_assigned_literal(src_tree, const_name) == _extract_assigned_literal(
            v2_tree, const_name
        ), f"Mismatch in {const_name}"
    assert _extract_frozenset_literal(
        src_tree, "PYTHON_STRUCT_ITER_HELPERS"
    ) == _extract_frozenset_literal(v2_tree, "PYTHON_STRUCT_ITER_HELPERS")

    assert len(E1_PATTERNS) == 59
    assert len(E2_EXTRA_PATTERNS) == 18
    assert len(E2_PATTERNS) == 77
    assert E2_PATTERNS == E1_PATTERNS + E2_EXTRA_PATTERNS
    assert E3_FEATURE_PIPELINE_VERSION == "E3_77pat_py_ast_mask"

    for sym in ("has_strong_python_structure", "mask_python_string_literals", "RegexSyntaxTransformer"):
        assert ast.dump(_extract_def_node(src_tree, sym)) == ast.dump(
            _extract_def_node(v2_tree, sym)
        ), f"AST mismatch in {sym}"

    src_pipe = _extract_def_node(src_tree, "build_e3_feature_pipeline")
    v2_pipe = _extract_def_node(v2_tree, "build_feature_pipeline")

    def _vec_kwargs(fn: ast.AST) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "TfidfVectorizer"
            ):
                out[node.targets[0].id] = _kw_map(node.value)
        return out

    assert _vec_kwargs(src_pipe) == _vec_kwargs(v2_pipe)

    def _fu_branches(fn: ast.AST) -> list[tuple[str, str]]:
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "FeatureUnion"
            ):
                return [
                    (elt.elts[0].value, elt.elts[1].id)  # type: ignore[attr-defined]
                    for elt in node.args[0].elts  # type: ignore[attr-defined]
                ]
        raise AssertionError("FeatureUnion not found")

    rb = _fu_branches(src_pipe)
    vb = _fu_branches(v2_pipe)
    assert [b[0] for b in rb] == ["char_plain", "token_cs", "token_ci", "syntax"]
    assert rb == vb

    def _find_e3_syntax_call(fn: ast.AST) -> ast.Call:
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "RegexSyntaxTransformer"
                and len(node.args) == 1
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "E2_PATTERNS"
            ):
                kw = _kw_map(node)
                if kw.get("mask_py_strings") == ast.dump(ast.Constant(value=True)):
                    return node
        raise AssertionError("E3 RegexSyntaxTransformer(E2_PATTERNS, mask_py_strings=True) not found")

    _ = _find_e3_syntax_call(src_pipe)
    _ = _find_e3_syntax_call(v2_pipe)


@pytest.mark.parametrize(
    ("name", "snippet"),
    [
        ("js_func", 'function toggle() { const el = document.querySelector("#nav"); }'),
        ("js_sql_str", 'const q = "SELECT * FROM users";'),
        ("js_html_tpl", "const tpl = `<div>Hi</div>`;"),
        ("sql_def", "SELECT * FROM users WHERE name = 'def';"),
        ("sql_create", "CREATE TABLE notes (id INT, body TEXT);"),
        ("html_def", '<div class="card"><p>def foo(): pass</p></div>'),
        ("css_style", "<style>.box { color: red; }</style>"),
        ("ambig_str", 'x = "SELECT * FROM users"'),
        ("ambig_triple", 'query = """SELECT 1"""'),
    ],
)
def test_behavioral_masking_negative_controls(name: str, snippet: str):
    """Behavioral test: non-Python and ambiguous snippets must NOT be masked."""
    masked, did_mask = mask_python_string_literals(snippet)
    assert did_mask is False, f"Unexpected masking on {name}"
    assert masked == snippet


@pytest.mark.parametrize(
    ("snippet", "foreign_token"),
    [
        ('def q():\n    sql = """\n    SELECT * FROM users\n    """\n    return sql', "SELECT"),
        ('def page():\n    html = """<div class="box"><p>Hi</p></div>"""\n    return html', "<div"),
        ('def script():\n    js = """function run() { return 1; }"""\n    return js', "function"),
    ],
)
def test_behavioral_masking_positive_python_embedded_strings(snippet: str, foreign_token: str):
    """Behavioral test: valid Python with strong structure masks embedded foreign string tokens."""
    assert has_strong_python_structure(snippet) is True
    masked, did_mask = mask_python_string_literals(snippet)
    assert did_mask is True
    assert foreign_token not in masked
    assert "def " in masked


def test_behavioral_regex_syntax_transformer_contract():
    """Behavioral contract check (regex compilation only — zero ML classifier fitting)."""
    probes = [
        'def q():\n    sql = """SELECT * FROM orders WHERE active = 1"""\n    return sql',
        "SELECT id FROM orders WHERE active = 1;",
        '#include <stdio.h>\nint main() { printf("ok"); return 0; }',
        '<section class="card"><style>.card { color: red; }</style></section>',
        "x = 1",
    ]
    tx = RegexSyntaxTransformer(E2_PATTERNS, mask_py_strings=True).fit(probes)
    mat = tx.transform(probes)

    assert mat.shape == (len(probes), len(E2_PATTERNS))
    assert mat.dtype == np.float32
    assert np.all(np.isfinite(mat))
    assert np.all(mat >= 0.0)

    col_idx = {name: i for i, (name, _) in enumerate(E2_PATTERNS)}
    # Python embedded SQL: py_def fires, sql_select_from is masked out
    assert mat[0, col_idx["py_def"]] == pytest.approx(float(np.log1p(1)))
    assert mat[0, col_idx["sql_select_from"]] == 0.0
    # Real SQL fires sql_select_from
    assert mat[1, col_idx["sql_select_from"]] > 0.0
    # Ambiguous snippet fires zero syntax cues
    assert float(mat[4].sum()) == 0.0


def test_build_e3_feature_pipeline_structure():
    fu = build_e3_feature_pipeline()
    names = [name for name, _ in fu.transformer_list]
    assert names == ["char_plain", "token_cs", "token_ci", "syntax"]
    syntax_tx = dict(fu.transformer_list)["syntax"]
    assert isinstance(syntax_tx, RegexSyntaxTransformer)
    assert syntax_tx.mask_py_strings is True
    assert len(syntax_tx.patterns) == 77
