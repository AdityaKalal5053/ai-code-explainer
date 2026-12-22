"""Importable, zero-side-effect E3 feature pipeline for language classification.

Single source of truth for the Stage 2B-3B / Stage 2B-4A ``E3`` feature extractor:
- Plain char n-grams ``(2, 4)``
- Case-sensitive token n-grams ``(1, 2)``
- Case-insensitive token n-grams ``(1, 2)``
- Grammar-based regex syntax indicators (``77`` patterns) with Python AST-aware
  string-literal masking for foreign-language cues.

Zero external side effects:
- Does NOT import ``src.config``, ``dotenv``, ``torch``, ``transformers``, or ``streamlit``.
- Does NOT read ``.env``, ``os.environ``, datasets, or model files.
- Serializes cleanly as ``src.language_features.RegexSyntaxTransformer`` locally and
  on Streamlit Community Cloud.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.utils.validation import check_is_fitted

E3_FEATURE_PIPELINE_VERSION = "E3_77pat_py_ast_mask"

BASE_TOKEN_PATTERN = (
    r"[A-Za-z_][A-Za-z0-9_]*|==|!=|<=|>=|=>|->|::|:=|//|#include|</[A-Za-z]+"
    r"|<[A-Za-z]+|@keyframes|@media|--[a-z-]+|\bstd::|\bprintf\b|\bmalloc\b"
    r"|\bexport\b|\binterface\b|\breadonly\b"
)

E1_PATTERNS: tuple[tuple[str, str], ...] = (
    ("py_def", r"(?m)^\s*(?:async\s+)?def\s+[A-Za-z_]\w*\s*\("),
    ("py_elif", r"\belif\b"),
    ("py_except", r"\bexcept\b"),
    ("py_from_import", r"(?m)^\s*from\s+[A-Za-z_][\w.]*\s+import\b"),
    ("py_print", r"\bprint\s*\("),
    ("py_input", r"\binput\s*\("),
    ("py_fstring", r"""(?:^|[^A-Za-z0-9_])f['"]"""),
    ("py_triple_quote", r'"""|\'\'\''),
    ("py_lambda", r"\blambda\b"),
    ("py_range_enum", r"\b(?:range|enumerate)\s*\("),
    ("js_function", r"\bfunction\s+[A-Za-z_]\w*\s*\("),
    ("js_arrow", r"=>"),
    ("js_console", r"\bconsole\.(?:log|error|warn)\s*\("),
    ("js_const_let_var", r"(?m)\b(?:const\s+(?!\(|(?:char|int|double|float|void|auto|long|short|unsigned|signed|struct|std::|T\b)\b)[A-Za-z_$]\w*\s*[=:{[]|let\s+[A-Za-z_$]\w*\s*[:=]|var\s+[A-Za-z_$]\w*\s*=)"),
    ("js_async_await", r"\basync\s+(?!def\b)(?:function\b|\(|\w+\s*=>)|\bawait\s+(?:fetch|Promise|[A-Za-z_]\w*\()"),
    ("js_template_lit", r"`[^`]*\$\{"),
    ("js_require_export", r"\b(?:require\s*\(|module\.exports)\b"),
    ("ts_type_annot", r"(?<!:):\s*(?:number|string|boolean|unknown|any|void|never)\b"),
    ("ts_interface", r"(?m)^\s*(?:export\s+)?interface\s+[A-Z]\w*"),
    ("ts_type_alias", r"(?m)^\s*(?:export\s+)?type\s+[A-Z]\w*\s*="),
    ("ts_readonly", r"\breadonly\b"),
    ("ts_generic_arr", r"\b(?:Array|ReadonlyArray|Record|Partial|Pick|Promise)<"),
    ("java_public_class", r"\b(?:public|private|protected)\s+(?:class|interface|record|enum)\b"),
    ("java_sysout", r"System\.out\.print"),
    ("java_import", r"(?m)^\s*import\s+java\."),
    ("java_typed_decl", r"\b(?:Integer|Scanner|StringBuilder|BufferedReader|ArrayList|HashMap|Collectors|Executors|Objects|NumberFormatException)\b|\b(?:List|Map|Optional)<[A-Z]\w*(?:,\s*[A-Z]\w*)*>\s+[a-z_]\w*\s*[=;)]"),
    ("java_override", r"@Override\b"),
    ("java_new", r"\bnew\s+[A-Z]\w*(?:<[^>]*>)?\s*\(\s*\)"),
    ("c_include", r"(?m)^\s*#\s*include\s*<[^>]+>"),
    ("c_define", r"(?m)^\s*#\s*define\b"),
    ("c_printf_scanf", r"\b(?:printf|fprintf|scanf|puts|fgets|malloc|calloc|realloc|free|memset|strlen|strcmp|memcpy|qsort)\s*\("),
    ("c_ptr_arrow", r"->[A-Za-z_]"),
    ("c_typedef", r"\btypedef\b"),
    ("c_int_main", r"\bint\s+main\s*\("),
    ("cpp_std", r"\bstd::"),
    ("cpp_cout_cin", r"\bstd::(?:cout|cin|endl)\b|\b(?:cout|cin)\s*(?:<<|>>)"),
    ("cpp_template", r"\btemplate\s*<"),
    ("cpp_auto_noexcept", r"\b(?:constexpr|nullptr|noexcept|typename|override|namespace)\b"),
    ("cpp_smart_ptr", r"\b(?:make_unique|make_shared|unique_ptr|shared_ptr)\b"),
    ("go_package", r"(?m)^\s*package\s+[a-z_]\w*"),
    ("go_func", r"(?m)^\s*func\s+(?:\([^)]*\)\s*)?[A-Za-z_]\w*\s*\("),
    ("go_walrus", r":="),
    ("go_fmt", r"\bfmt\.(?:Print|Printf|Println|Errorf|Sprintf)\s*\("),
    ("go_err_nil", r"\bif\s+err\s*!=\s*nil\b"),
    ("go_make_chan_defer", r"\b(?:make\s*\(|defer\s+|chan\s+)"),
    ("go_range_slice", r"\[\](?:int|byte|string|float64)\b"),
    ("rs_fn", r"\b(?:pub\s+)?fn\s+[a-z_]\w*\s*(?:<[^>]*>)?\s*\("),
    ("rs_macro", r"\b(?:println|eprintln|format|vec|assert_eq)!\s*\("),
    ("rs_let_mut", r"\blet\s+mut\b"),
    ("rs_impl_trait", r"(?m)^\s*(?:impl|trait|mod)\s+"),
    ("rs_option_result", r"\b(?:Option<|Result<|Some\(|None\b|Ok\(|Err\(|Vec<|HashMap::|BTreeMap::|&str\b|i32\b|u32\b|u16\b|usize\b)"),
    ("rs_derive_attr", r"#\[(?:derive|cfg|test)\b"),
    ("rs_qmark_stmt", r"\?\s*;"),
    ("sql_select_from", r"(?is)\bselect\b.+\bfrom\b"),
    ("sql_dml", r"(?i)\b(?:insert\s+into|update\s+\w+\s+set|delete\s+from|truncate\s+table|drop\s+table|create\s+(?:table|view|index)|alter\s+table)\b"),
    ("sql_clauses", r"(?i)\b(?:where|group\s+by|order\s+by|having|inner\s+join|left\s+join|on\s+conflict|over\s*\()\b"),
    ("web_html_tag", r"</?(?:html|head|body|div|span|section|article|main|aside|header|footer|nav|form|fieldset|legend|input|button|label|select|option|table|thead|tbody|tr|th|td|ul|li|h[1-6]|p|a|img|figure|figcaption|details|summary|style|small|strong|time)\b"),
    ("web_css_prop", r"(?i)(?:display|padding|margin|background|color|font-size|border-radius|grid-template|z-index|position|text-decoration|min-height|max-width|animation|opacity|transform)\s*:"),
    ("web_css_at", r"@(?:media|keyframes)\b|:root\b|:hover\b|:focus\b"),
)

E2_EXTRA_PATTERNS: tuple[tuple[str, str], ...] = (
    ("py_comp", r"\[\s*[^\]\n]+\s+for\s+\w+\s+in\s+|\{\s*[^}\n]+\s+for\s+\w+\s+in\s+"),
    ("py_raise_err", r"\braise\s+[A-Z]\w*Error\b"),
    ("js_constructor", r"\bconstructor\s*\("),
    ("ts_as_const", r"\bas\s+const\b"),
    ("ts_typed_generic_array", r":\s*[A-Z]\w*\[\]|\bkeyof\b|\b[a-z_]\w*\?:\s*(?:string|number|boolean|[A-Z]\w*)"),
    ("ts_new_map_typed", r"\bnew\s+Map<"),
    ("c_stdio_types", r"\b(?:FILE\s*\*|fopen\s*\(|size_t\b|unsigned\s+int\b|const\s+char\s*\*)"),
    ("c_void_ptr_fn", r"(?m)^\s*(?:static\s+)?(?:void|int|double|size_t)\s+\w+\s*\([^)]*\*[^)]*\)"),
    ("c_struct_decl", r"(?m)^\s*struct\s+[A-Z]\w*\s*\{"),
    ("c_enum_decl", r"(?m)^\s*enum\s+[A-Z]\w*\s*\{[^}]*=\s*\d+"),
    ("cpp_std_header", r"(?m)^\s*#\s*include\s*<(?:iostream|vector|string|fstream|mutex|optional|numeric|algorithm|memory|unordered_map)>"),
    ("cpp_access_spec", r"(?m)^\s*(?:public|private|protected)\s*:"),
    ("cpp_enum_class", r"\benum\s+class\b"),
    ("cpp_destructor_lambda", r"~[A-Z]\w*\s*\(\s*\)|\[\s*\]\s*\("),
    ("go_type_struct_iface", r"(?m)^\s*type\s+[A-Z]\w*\s+(?:struct|interface)\b"),
    ("go_struct_tag", r'`[a-z]+:"[^"]+"`'),
    ("go_goroutine_append", r"(?m)^\s*go\s+[a-z_]\w*\s*\(|\bappend\s*\("),
    ("go_switch_no_paren", r"(?m)^\s*switch\s+[a-z_]\w*\s*\{"),
)

E2_PATTERNS: tuple[tuple[str, str], ...] = E1_PATTERNS + E2_EXTRA_PATTERNS

PYTHON_STRUCT_ITER_HELPERS = frozenset({"range", "enumerate", "zip", "reversed", "sorted"})


def has_strong_python_structure(code: str) -> bool:
    """Return True ONLY if ``ast.parse`` succeeds AND non-string Python structure exists."""
    stripped = code.strip()
    if not stripped:
        return False
    try:
        tree = ast.parse(stripped)
    except (SyntaxError, ValueError):
        return False

    lines = stripped.splitlines()
    for node in ast.walk(tree):
        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.ImportFrom,
                ast.ExceptHandler,
                ast.With,
                ast.AsyncWith,
                ast.ListComp,
                ast.DictComp,
                ast.SetComp,
                ast.GeneratorExp,
            ),
        ):
            return True
        if isinstance(node, ast.If) and len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            ln = node.orelse[0].lineno - 1
            if 0 <= ln < len(lines) and lines[ln].lstrip().startswith("elif"):
                return True
        if isinstance(node, ast.For):
            it = node.iter
            if (
                isinstance(it, ast.Call)
                and isinstance(it.func, ast.Name)
                and it.func.id in PYTHON_STRUCT_ITER_HELPERS
            ):
                return True
    return False


def mask_python_string_literals(code: str) -> tuple[str, bool]:
    """Mask Python STRING tokens with spaces ONLY when strong Python AST structure exists."""
    if not has_strong_python_structure(code):
        return code, False
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError):
        return code, False

    lines = code.splitlines(keepends=True)
    # Build mutable char grid per line
    grid = [list(ln) for ln in lines]
    masked_any = False
    for tok in tokens:
        if tok.type == tokenize.STRING:
            masked_any = True
            sr, sc = tok.start
            er, ec = tok.end
            for r in range(sr - 1, er):
                if r >= len(grid):
                    break
                c_start = sc if r == sr - 1 else 0
                c_end = ec if r == er - 1 else len(grid[r])
                for c in range(c_start, min(c_end, len(grid[r]))):
                    if grid[r][c] not in {"\n", "\r"}:
                        grid[r][c] = " "
    if not masked_any:
        return code, False
    return "".join("".join(row) for row in grid), True


class RegexSyntaxTransformer(BaseEstimator, TransformerMixin):
    """Regex syntax feature transformer with optional Python AST string-literal masking."""

    def __init__(self, patterns: tuple[tuple[str, str], ...], mask_py_strings: bool = False) -> None:
        self.patterns = patterns
        self.mask_py_strings = mask_py_strings

    def fit(self, X: Any, y: Any = None) -> RegexSyntaxTransformer:
        self._compiled_ = [(name, re.compile(pat)) for name, pat in self.patterns]
        return self

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "_compiled_")
        mat = np.zeros((len(X), len(self._compiled_)), dtype=np.float32)
        for row_idx, raw in enumerate(X):
            orig = str(raw)
            masked_text = mask_python_string_literals(orig)[0] if self.mask_py_strings else orig
            for col_idx, (name, pat) in enumerate(self._compiled_):
                # Scan foreign cues on masked text; Python cues scan original text
                text = masked_text if (self.mask_py_strings and not name.startswith("py_")) else orig
                hits = len(pat.findall(text))
                if hits:
                    mat[row_idx, col_idx] = float(np.log1p(hits))
        return mat


def build_e3_feature_pipeline() -> FeatureUnion:
    """Build the locked Stage 2B-3B / 2B-4A E3 FeatureUnion."""
    char_plain = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        min_df=2,
        max_features=10000,
        sublinear_tf=True,
    )
    word_cs = TfidfVectorizer(
        analyzer="word",
        token_pattern=BASE_TOKEN_PATTERN,
        ngram_range=(1, 2),
        min_df=2,
        max_features=10000,
        lowercase=False,
        sublinear_tf=True,
    )
    word_ci = TfidfVectorizer(
        analyzer="word",
        token_pattern=BASE_TOKEN_PATTERN,
        ngram_range=(1, 2),
        min_df=2,
        max_features=8000,
        lowercase=True,
        sublinear_tf=True,
    )
    syn = RegexSyntaxTransformer(E2_PATTERNS, mask_py_strings=True)
    return FeatureUnion(
        [
            ("char_plain", char_plain),
            ("token_cs", word_cs),
            ("token_ci", word_ci),
            ("syntax", syn),
        ]
    )
