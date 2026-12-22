"""Stage 2B-3B isolated in-memory experiment (Track A + Track B).

STRICT PRE-REGISTERED GUARANTEES:
- NEVER reads, evaluates, tunes against, or modifies
  ``tests/fixtures/language_eval_benchmark.json``.
- NEVER modifies ``data/code_dataset.csv``, ``data/language_detection_samples.csv``,
  ``models/*.joblib``, ``models/ml_metrics.json``, or any ``src/*`` file.
- Performs strictly in-memory fitting ONLY (ZERO disk artifact writes).
- Uses ``AMBIGUITY_PROBES`` strictly post-hoc as an unlabeled diagnostic
  (never enters fitting, CV metrics, or primary model-selection ranking).
- Track B uses same-language-only union-find clustering with explicit assertions
  preventing mixed-label clusters, and preserves ``new_300`` and
  ``legacy_clean_120`` as separate identifiable evaluation slices.
- Enforces a hard 300-second wall-clock budget and Python-traced memory ceiling,
  stopping cleanly with ``INCOMPLETE`` status if exceeded.
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import difflib
import io
import re
import sys
import time
import tokenize
import tracemalloc
import warnings
from collections import Counter, defaultdict
from ctypes import wintypes
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.validation import check_is_fitted

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_language_dataset import AMBIGUITY_PROBES  # noqa: E402
from src.config import DATA_DIR, SUPPORTED_LANGUAGES  # noqa: E402
from src.language_detection import LOW_CONFIDENCE_THRESHOLD, LOW_MARGIN_THRESHOLD  # noqa: E402

NEW_DATASET_CSV = DATA_DIR / "language_detection_samples.csv"
LEGACY_DATASET_CSV = DATA_DIR / "code_dataset.csv"
SEEDS: tuple[int, ...] = (42, 123, 2026)
N_SPLITS = 5

MAX_RUNTIME_SECONDS = 300.0
MAX_PROCESS_RSS_MB = 2048.0
MAX_TRACEMALLOC_MB = 256.0
CLUSTER_SEQ_THRESHOLD = 0.72
CLUSTER_JACCARD_THRESHOLD = 0.65

BASE_TOKEN_PATTERN = (
    r"[A-Za-z_][A-Za-z0-9_]*|==|!=|<=|>=|=>|->|::|:=|//|#include|</[A-Za-z]+"
    r"|<[A-Za-z]+|@keyframes|@media|--[a-z-]+|\bstd::|\bprintf\b|\bmalloc\b"
    r"|\bexport\b|\binterface\b|\breadonly\b"
)

# E0: exact Stage 2B-2 F6 SYNTAX_PATTERNS baseline (kept verbatim for comparison)
E0_PATTERNS: tuple[tuple[str, str], ...] = (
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
    ("js_const_let_var", r"\b(?:const|let|var)\b"),
    ("js_async_await", r"\b(?:async|await)\b"),
    ("js_template_lit", r"`[^`]*\$\{"),
    ("js_require_export", r"\b(?:require\s*\(|module\.exports)\b"),
    ("ts_type_annot", r":\s*(?:number|string|boolean|unknown|any|void|never)\b"),
    ("ts_interface", r"(?m)^\s*(?:export\s+)?interface\s+[A-Z]\w*"),
    ("ts_type_alias", r"(?m)^\s*(?:export\s+)?type\s+[A-Z]\w*\s*="),
    ("ts_enum", r"(?m)^\s*(?:export\s+)?enum\s+[A-Z]\w*"),
    ("ts_readonly", r"\breadonly\b"),
    ("ts_generic_arr", r"\b(?:Array|ReadonlyArray|Record|Partial|Pick|Promise)<"),
    ("java_public_class", r"\b(?:public|private|protected)\s+(?:class|interface|record|enum)\b"),
    ("java_sysout", r"System\.out\.print"),
    ("java_import", r"(?m)^\s*import\s+java\."),
    ("java_typed_decl", r"\b(?:String|Integer|Boolean|List|Map|Optional|Scanner|StringBuilder)\b"),
    ("java_override", r"@Override\b"),
    ("java_new", r"\bnew\s+[A-Z]\w*(?:<[^>]*>)?\s*\("),
    ("c_include", r"(?m)^\s*#\s*include\s*<[^>]+>"),
    ("c_define", r"(?m)^\s*#\s*define\b"),
    ("c_printf_scanf", r"\b(?:printf|fprintf|scanf|puts|fgets|malloc|calloc|realloc|free|memset|strlen|strcmp|memcpy|qsort)\s*\("),
    ("c_ptr_arrow", r"->[A-Za-z_]"),
    ("c_typedef_struct", r"\btypedef\b|\bstruct\s+[A-Za-z_]\w*"),
    ("c_int_main", r"\bint\s+main\s*\("),
    ("cpp_std", r"\bstd::"),
    ("cpp_cout_cin", r"\b(?:cout|cin|endl)\b|<<|>>"),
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
    ("rs_option_result", r"\b(?:Option|Result|Some|None|Ok|Err|Vec|String|HashMap|BTreeMap)\b"),
    ("rs_derive_attr", r"#\[(?:derive|cfg|test)\b"),
    ("rs_qmark_stmt", r"\?\s*;"),
    ("sql_select_from", r"(?is)\bselect\b.+\bfrom\b"),
    ("sql_dml", r"(?i)\b(?:insert\s+into|update\s+\w+\s+set|delete\s+from|truncate\s+table|drop\s+table|create\s+(?:table|view|index)|alter\s+table)\b"),
    ("sql_clauses", r"(?i)\b(?:where|group\s+by|order\s+by|having|inner\s+join|left\s+join|on\s+conflict|over\s*\()\b"),
    ("web_html_tag", r"</?(?:html|head|body|div|span|section|article|main|aside|header|footer|nav|form|fieldset|legend|input|button|label|select|option|table|thead|tbody|tr|th|td|ul|li|h[1-6]|p|a|img|figure|figcaption|details|summary|style|small|strong|time)\b"),
    ("web_css_prop", r"(?i)(?:display|padding|margin|background|color|font-size|border-radius|grid-template|z-index|position|text-decoration|min-height|max-width|animation|opacity|transform)\s*:"),
    ("web_css_at", r"@(?:media|keyframes)\b|:root\b|:hover\b|:focus\b"),
)

# E1: collision fixes only (Stage 2B-3A verified collisions removed/scoped)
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
    # Scoped: exclude C/C++ `const <ctype>` and Go `var <name> <Type>` / `const (`
    ("js_const_let_var", r"(?m)\b(?:const\s+(?!\(|(?:char|int|double|float|void|auto|long|short|unsigned|signed|struct|std::|T\b)\b)[A-Za-z_$]\w*\s*[=:{[]|let\s+[A-Za-z_$]\w*\s*[:=]|var\s+[A-Za-z_$]\w*\s*=)"),
    # Scoped: exclude Python `async def`
    ("js_async_await", r"\basync\s+(?!def\b)(?:function\b|\(|\w+\s*=>)|\bawait\s+(?:fetch|Promise|[A-Za-z_]\w*\()"),
    ("js_template_lit", r"`[^`]*\$\{"),
    ("js_require_export", r"\b(?:require\s*\(|module\.exports)\b"),
    # Fixed: negative lookbehind prevents `std::string` / `::number` collisions
    ("ts_type_annot", r"(?<!:):\s*(?:number|string|boolean|unknown|any|void|never)\b"),
    ("ts_interface", r"(?m)^\s*(?:export\s+)?interface\s+[A-Z]\w*"),
    ("ts_type_alias", r"(?m)^\s*(?:export\s+)?type\s+[A-Z]\w*\s*="),
    # Removed over-broad `ts_enum` matching C `enum State { ... }` (use TS string/numeric export or class context only if needed)
    ("ts_readonly", r"\breadonly\b"),
    ("ts_generic_arr", r"\b(?:Array|ReadonlyArray|Record|Partial|Pick|Promise)<"),
    ("java_public_class", r"\b(?:public|private|protected)\s+(?:class|interface|record|enum)\b"),
    ("java_sysout", r"System\.out\.print"),
    ("java_import", r"(?m)^\s*import\s+java\."),
    # Scoped: require declaration or Java-style generic/method context (no bare `Boolean` / `String` in JS/TS)
    ("java_typed_decl", r"\b(?:Integer|Scanner|StringBuilder|BufferedReader|ArrayList|HashMap|Collectors|Executors|Objects|NumberFormatException)\b|\b(?:List|Map|Optional)<[A-Z]\w*(?:,\s*[A-Z]\w*)*>\s+[a-z_]\w*\s*[=;)]"),
    ("java_override", r"@Override\b"),
    ("java_new", r"\bnew\s+[A-Z]\w*(?:<[^>]*>)?\s*\(\s*\)"),
    ("c_include", r"(?m)^\s*#\s*include\s*<[^>]+>"),
    ("c_define", r"(?m)^\s*#\s*define\b"),
    ("c_printf_scanf", r"\b(?:printf|fprintf|scanf|puts|fgets|malloc|calloc|realloc|free|memset|strlen|strcmp|memcpy|qsort)\s*\("),
    ("c_ptr_arrow", r"->[A-Za-z_]"),
    # Scoped: `typedef` only (not bare `struct` shared by C++, Go, Rust)
    ("c_typedef", r"\btypedef\b"),
    ("c_int_main", r"\bint\s+main\s*\("),
    ("cpp_std", r"\bstd::"),
    # Fixed: no bare `<<` / `>>` matching C bitwise shifts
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
    # Tightened: require Rust-specific types/variants or generic syntax (no bare `String`)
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

# E2: E1 + grammar-based missing cues for C, C++, Go, JS, TS, Python
E2_EXTRA_PATTERNS: tuple[tuple[str, str], ...] = (
    # Python grammar-based cues
    ("py_comp", r"\[\s*[^\]\n]+\s+for\s+\w+\s+in\s+|\{\s*[^}\n]+\s+for\s+\w+\s+in\s+"),
    ("py_raise_err", r"\braise\s+[A-Z]\w*Error\b"),
    # JavaScript grammar-based cues
    ("js_constructor", r"\bconstructor\s*\("),
    # TypeScript grammar-based cues
    ("ts_as_const", r"\bas\s+const\b"),
    ("ts_typed_generic_array", r":\s*[A-Z]\w*\[\]|\bkeyof\b|\b[a-z_]\w*\?:\s*(?:string|number|boolean|[A-Z]\w*)"),
    ("ts_new_map_typed", r"\bnew\s+Map<"),
    # C grammar-based cues
    ("c_stdio_types", r"\b(?:FILE\s*\*|fopen\s*\(|size_t\b|unsigned\s+int\b|const\s+char\s*\*)"),
    ("c_void_ptr_fn", r"(?m)^\s*(?:static\s+)?(?:void|int|double|size_t)\s+\w+\s*\([^)]*\*[^)]*\)"),
    ("c_struct_decl", r"(?m)^\s*struct\s+[A-Z]\w*\s*\{"),
    ("c_enum_decl", r"(?m)^\s*enum\s+[A-Z]\w*\s*\{[^}]*=\s*\d+"),
    # C++ grammar-based cues
    ("cpp_std_header", r"(?m)^\s*#\s*include\s*<(?:iostream|vector|string|fstream|mutex|optional|numeric|algorithm|memory|unordered_map)>"),
    ("cpp_access_spec", r"(?m)^\s*(?:public|private|protected)\s*:"),
    ("cpp_enum_class", r"\benum\s+class\b"),
    ("cpp_destructor_lambda", r"~[A-Z]\w*\s*\(\s*\)|\[\s*\]\s*\("),
    # Go grammar-based cues
    ("go_type_struct_iface", r"(?m)^\s*type\s+[A-Z]\w*\s+(?:struct|interface)\b"),
    ("go_struct_tag", r'`[a-z]+:"[^"]+"`'),
    ("go_goroutine_append", r"(?m)^\s*go\s+[a-z_]\w*\s*\(|\bappend\s*\("),
    ("go_switch_no_paren", r"(?m)^\s*switch\s+[a-z_]\w*\s*\{"),
)

E2_PATTERNS: tuple[tuple[str, str], ...] = E1_PATTERNS + E2_EXTRA_PATTERNS

PYTHON_STRUCT_ITER_HELPERS = frozenset({"range", "enumerate", "zip", "reversed", "sorted"})


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_memory_mb() -> tuple[float | None, float]:
    """Return ``(current_rss_mb, peak_rss_mb)`` for this OS process.

    On Windows, uses ``psapi.GetProcessMemoryInfo`` to report both current
    ``WorkingSetSize`` and ``PeakWorkingSetSize`` accurately.
    On POSIX, returns ``(None, peak_rss_mb)`` from ``resource.getrusage``
    because current RSS is not exposed by ``getrusage`` — peak RSS is never
    labeled as current RSS.
    """
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        handle = kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if not ok:
            err = ctypes.get_last_error()
            raise RuntimeError(f"GetProcessMemoryInfo failed (WinError {err}); failing closed.")
        mib = 1024.0 * 1024.0
        return counters.WorkingSetSize / mib, counters.PeakWorkingSetSize / mib

    import resource

    peak_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak_raw / (1024.0 * 1024.0) if sys.platform == "darwin" else peak_raw / 1024.0
    return None, peak_mb


def format_rss_summary(current_rss_mb: float | None, peak_rss_mb: float) -> str:
    cur_txt = f"{current_rss_mb:.2f} MB" if current_rss_mb is not None else "N/A (unavailable on POSIX)"
    return f"current Working Set/RSS={cur_txt}, peak Working Set/RSS={peak_rss_mb:.2f} MB"


class BudgetExceeded(RuntimeError):
    """Raised cleanly when the pre-registered execution budget is exceeded."""


def check_budget(start_time: float, label: str) -> tuple[float | None, float]:
    elapsed = time.perf_counter() - start_time
    if elapsed > MAX_RUNTIME_SECONDS:
        raise BudgetExceeded(
            f"Wall-clock budget exceeded ({elapsed:.1f}s > {MAX_RUNTIME_SECONDS:.0f}s) at: {label}"
        )
    current_rss_mb, peak_rss_mb = get_process_memory_mb()
    if peak_rss_mb > MAX_PROCESS_RSS_MB or (
        current_rss_mb is not None and current_rss_mb > MAX_PROCESS_RSS_MB
    ):
        raise BudgetExceeded(
            f"OS RSS ceiling exceeded ({format_rss_summary(current_rss_mb, peak_rss_mb)} "
            f"> {MAX_PROCESS_RSS_MB:.0f} MB) at: {label}"
        )
    if tracemalloc.is_tracing():
        cur_b, peak_b = tracemalloc.get_traced_memory()
        peak_mb = peak_b / (1024 * 1024)
        if peak_mb > MAX_TRACEMALLOC_MB:
            raise BudgetExceeded(
                f"Post-hoc Python-traced memory ceiling exceeded ({peak_mb:.1f} MB > "
                f"{MAX_TRACEMALLOC_MB:.0f} MB) at: {label} (current={cur_b / (1024 * 1024):.1f} MB)"
            )
    return current_rss_mb, peak_rss_mb


def normalize_code(code: str) -> str:
    return "\n".join(
        line.rstrip() for line in code.replace("\r\n", "\n").replace("\r", "\n").strip().splitlines()
    )


def code_tokens(code: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code.lower()))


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


def run_masking_negative_controls() -> list[dict[str, Any]]:
    """Explicit negative controls: non-Python & ambiguous snippets MUST NOT be masked."""
    neg_cases = [
        ("js_func", 'function toggle() { const el = document.querySelector("#nav"); }'),
        ("js_sql_str", 'const q = "SELECT * FROM users";'),
        ("js_html_tpl", "const tpl = `<div>Hi</div>`;"),
        ("sql_def", "SELECT * FROM users WHERE name = 'def';"),
        ("sql_create", "CREATE TABLE notes (id INT, body TEXT);"),
        ("html_def", '<div class="card"><p>def foo(): pass</p></div>'),
        ("css_style", "<style>.box { color: red; }</style>"),
        ("ambig_str", 'x = "SELECT * FROM users"'),
        ("ambig_triple", 'query = """SELECT 1"""'),
    ]
    results = []
    for name, code in neg_cases:
        _, did_mask = mask_python_string_literals(code)
        if did_mask:
            raise AssertionError(f"Negative control FAILED: masking triggered on {name!r}")
        results.append({"name": name, "masked": did_mask})

    # Positive control: valid Python with embedded SQL must mask string literal
    py_sql = 'def q():\n    sql = """\n    SELECT * FROM users\n    """\n    return sql'
    masked, did_mask = mask_python_string_literals(py_sql)
    assert did_mask is True and "SELECT" not in masked and "def q():" in masked
    return results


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


def build_feature_pipeline(variant: str) -> FeatureUnion:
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
    if variant == "E0":
        syn = RegexSyntaxTransformer(E0_PATTERNS, mask_py_strings=False)
    elif variant == "E1":
        syn = RegexSyntaxTransformer(E1_PATTERNS, mask_py_strings=False)
    elif variant == "E2":
        syn = RegexSyntaxTransformer(E2_PATTERNS, mask_py_strings=False)
    elif variant == "E3":
        syn = RegexSyntaxTransformer(E2_PATTERNS, mask_py_strings=True)
    elif variant == "E3_neg":
        syn = RegexSyntaxTransformer(E1_PATTERNS, mask_py_strings=True)
    else:
        raise ValueError(f"Unknown variant: {variant}")

    return FeatureUnion(
        [
            ("char_plain", char_plain),
            ("token_cs", word_cs),
            ("token_ci", word_ci),
            ("syntax", syn),
        ]
    )


def build_classifier(clf_name: str, seed: int) -> BaseEstimator:
    if clf_name == "CalibratedLinearSVC":
        return CalibratedClassifierCV(
            LinearSVC(C=2.0, random_state=seed),
            cv=3,
            method="sigmoid",
        )
    if clf_name == "LogisticRegression_C8":
        return LogisticRegression(max_iter=2500, C=8.0, random_state=seed)
    if clf_name == "LogisticRegression_C3":
        return LogisticRegression(max_iter=2500, C=3.0, random_state=seed)
    raise ValueError(f"Unknown classifier: {clf_name}")


def build_same_language_clusters(
    df: pd.DataFrame,
    start_time: float,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Same-language-only union-find clustering with mixed-label safety assertions."""
    n = len(df)
    langs = df["language"].astype(str).tolist()
    aids = df["archetype_id"].astype(str).tolist()
    slices = df["source_slice"].astype(str).tolist()
    norms = [normalize_code(str(c)) for c in df["code"].tolist()]
    toks = [code_tokens(str(c)) for c in df["code"].tolist()]

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        assert langs[a] == langs[b], f"Refusing cross-language merge: {aids[a]}({langs[a]}) vs {aids[b]}({langs[b]})"
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    same_lang_pairs: list[dict[str, Any]] = []
    cross_lang_hard_negatives: list[dict[str, Any]] = []

    for i in range(n):
        if i % 60 == 0:
            check_budget(start_time, f"Track B similarity audit row {i}/{n}")
        ni, ti, li = norms[i], toks[i], langs[i]
        for j in range(i + 1, n):
            nj, tj, lj = norms[j], toks[j], langs[j]
            # Fast Jaccard first
            union_tok = ti | tj
            jacc = (len(ti & tj) / len(union_tok)) if union_tok else 0.0
            seq = 0.0
            if jacc >= CLUSTER_JACCARD_THRESHOLD or ni == nj:
                seq = 1.0 if ni == nj else difflib.SequenceMatcher(None, ni, nj).ratio()
            else:
                sm = difflib.SequenceMatcher(None, ni, nj)
                if sm.quick_ratio() >= CLUSTER_SEQ_THRESHOLD:
                    seq = sm.ratio()
            if ni == nj or seq >= CLUSTER_SEQ_THRESHOLD or jacc >= CLUSTER_JACCARD_THRESHOLD:
                rec = {
                    "id_a": aids[i],
                    "slice_a": slices[i],
                    "lang_a": li,
                    "id_b": aids[j],
                    "slice_b": slices[j],
                    "lang_b": lj,
                    "seq_ratio": round(seq, 3),
                    "token_jaccard": round(jacc, 3),
                }
                if li == lj:
                    union(i, j)
                    same_lang_pairs.append(rec)
                else:
                    cross_lang_hard_negatives.append(rec)

    roots = [find(i) for i in range(n)]
    out_df = df.copy()
    out_df["cluster_group_id"] = [f"CL_{r:03d}" for r in roots]
    out_df["norm_code"] = norms

    # Mandatory assertion: zero mixed-label clusters
    mixed = out_df.groupby("cluster_group_id")["language"].nunique()
    assert int((mixed > 1).sum()) == 0, f"Mixed-label clusters detected: {mixed[mixed > 1].to_dict()}"

    # Audit summary
    cluster_sizes = Counter(out_df["cluster_group_id"].tolist())
    merged_clusters = {k: v for k, v in cluster_sizes.items() if v > 1}
    audit_stats = {
        "total_rows": n,
        "unique_clusters": len(cluster_sizes),
        "merged_clusters_count": len(merged_clusters),
        "same_lang_pairs_flagged": len(same_lang_pairs),
        "cross_lang_hard_neg_pairs": len(cross_lang_hard_negatives),
    }
    return out_df, same_lang_pairs, cross_lang_hard_negatives, audit_stats


def evaluate_cv(
    df: pd.DataFrame,
    variant: str,
    clf_name: str,
    classes: list[str],
    group_col: str,
    start_time: float,
    track_label: str,
    executed_keys: set[tuple[str, str, str, int, int]] | None = None,
) -> dict[str, Any]:
    X = df["code"].astype(str).values
    y = df["language"].astype(str).values
    aids = df["archetype_id"].astype(str).values
    groups = df[group_col].astype(str).values
    norms = np.array([normalize_code(c) for c in X])
    tiers = df["length_tier"].astype(str).values if "length_tier" in df.columns else np.array(["legacy"] * len(df))
    slices = df["source_slice"].astype(str).values
    class_to_idx = {c: i for i, c in enumerate(classes)}

    fold_macro_f1: list[float] = []
    fold_acc: list[float] = []
    fold_logloss: list[float] = []
    fold_brier: list[float] = []
    fold_short_acc: list[float] = []
    fold_micro_acc: list[float] = []
    corr_confs: list[float] = []
    incorr_confs: list[float] = []
    conv_warns = 0
    invalid_probs = 0

    all_true: list[str] = []
    all_pred: list[str] = []
    slice_true: dict[str, list[str]] = defaultdict(list)
    slice_pred: dict[str, list[str]] = defaultdict(list)

    for seed in SEEDS:
        sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups)):
            check_budget(start_time, f"{track_label} {variant}/{clf_name} seed={seed} fold={fold_idx}")

            # Strict in-fold disjointness assertions
            assert set(groups[train_idx]).isdisjoint(set(groups[val_idx]))
            assert set(aids[train_idx]).isdisjoint(set(aids[val_idx]))
            assert set(norms[train_idx]).isdisjoint(set(norms[val_idx]))

            pipe = Pipeline(
                [("features", build_feature_pipeline(variant)), ("clf", build_classifier(clf_name, seed))]
            )
            # Verify fresh unfitted pipeline before fit()
            try:
                check_is_fitted(pipe.named_steps["clf"])
                raise AssertionError("Pipeline unexpectedly pre-fitted before CV fold!")
            except NotFittedError:
                pass

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                pipe.fit(X[train_idx], y[train_idx])
                conv_warns += sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))

            probs = pipe.predict_proba(X[val_idx])
            row_sums = probs.sum(axis=1)
            if (
                not np.all(np.isfinite(probs))
                or np.any(probs < -1e-6)
                or not np.allclose(row_sums, 1.0, atol=1e-3)
            ):
                invalid_probs += 1
            # Renormalize strictly after tolerance check to avoid float-rounding UserWarning
            probs = np.clip(probs, 0.0, 1.0)
            probs = probs / probs.sum(axis=1, keepdims=True)

            pipe_classes = list(pipe.classes_)
            aligned = np.zeros((len(val_idx), len(classes)), dtype=np.float64)
            for src_col, cls in enumerate(pipe_classes):
                aligned[:, class_to_idx[str(cls)]] = probs[:, src_col]

            pred_idx = np.argmax(aligned, axis=1)
            y_pred = [classes[int(i)] for i in pred_idx]
            y_val = y[val_idx]
            max_p = np.max(aligned, axis=1)
            correct_mask = np.array([p == t for p, t in zip(y_pred, y_val, strict=True)])
            corr_confs.extend(max_p[correct_mask].tolist())
            incorr_confs.extend(max_p[~correct_mask].tolist())

            y_true_idx = np.array([class_to_idx[lbl] for lbl in y_val])
            onehot = np.zeros_like(aligned)
            onehot[np.arange(len(y_true_idx)), y_true_idx] = 1.0

            fold_acc.append(float(accuracy_score(y_val, y_pred)))
            fold_macro_f1.append(
                float(f1_score(y_val, y_pred, labels=classes, average="macro", zero_division=0))
            )
            fold_logloss.append(
                float(log_loss(y_true_idx, aligned, labels=list(range(len(classes)))))
            )
            fold_brier.append(float(np.mean(np.sum((aligned - onehot) ** 2, axis=1))))

            t_val = tiers[val_idx]
            s_val = slices[val_idx]
            short_mask = np.isin(t_val, ["micro", "short"])
            micro_mask = t_val == "micro"
            if short_mask.any():
                fold_short_acc.append(
                    float(accuracy_score(y_val[short_mask], np.array(y_pred)[short_mask]))
                )
            if micro_mask.any():
                fold_micro_acc.append(
                    float(accuracy_score(y_val[micro_mask], np.array(y_pred)[micro_mask]))
                )

            all_true.extend(y_val.tolist())
            all_pred.extend(y_pred)
            for sname, t_lbl, p_lbl in zip(s_val, y_val, y_pred, strict=True):
                slice_true[str(sname)].append(str(t_lbl))
                slice_pred[str(sname)].append(str(p_lbl))

            if executed_keys is not None:
                fit_key = (track_label, variant, clf_name, seed, fold_idx)
                assert fit_key not in executed_keys, f"Duplicate fold execution detected: {fit_key}"
                executed_keys.add(fit_key)

    p_cls, r_cls, f_cls, s_cls = precision_recall_fscore_support(
        all_true, all_pred, labels=classes, zero_division=0
    )
    per_class = {
        cls: {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1": round(float(f_cls[i]), 4),
            "support": int(s_cls[i]),
        }
        for i, cls in enumerate(classes)
    }

    slice_metrics: dict[str, dict[str, float]] = {}
    for sname in sorted(slice_true.keys()):
        st, sp = slice_true[sname], slice_pred[sname]
        ps, rs, _, _ = precision_recall_fscore_support(st, sp, labels=classes, zero_division=0)
        slice_metrics[sname] = {
            "accuracy": round(float(accuracy_score(st, sp)), 4),
            "macro_f1": round(
                float(f1_score(st, sp, labels=classes, average="macro", zero_division=0)), 4
            ),
            "min_precision": round(float(np.min(ps)), 4),
            "min_recall": round(float(np.min(rs)), 4),
            "count": len(st),
        }

    return {
        "track": track_label,
        "variant": variant,
        "classifier": clf_name,
        "cv_macro_f1_mean": round(float(np.mean(fold_macro_f1)), 4),
        "cv_macro_f1_std": round(float(np.std(fold_macro_f1)), 4),
        "cv_acc_mean": round(float(np.mean(fold_acc)), 4),
        "short_acc_mean": round(float(np.mean(fold_short_acc)), 4) if fold_short_acc else 0.0,
        "micro_acc_mean": round(float(np.mean(fold_micro_acc)), 4) if fold_micro_acc else 0.0,
        "cv_logloss_mean": round(float(np.mean(fold_logloss)), 4),
        "cv_brier_mean": round(float(np.mean(fold_brier)), 4),
        "min_precision": round(float(np.min(p_cls)), 4),
        "min_recall": round(float(np.min(r_cls)), 4),
        "mean_conf_correct": round(float(np.mean(corr_confs)), 4) if corr_confs else 0.0,
        "mean_conf_incorrect": round(float(np.mean(incorr_confs)), 4) if incorr_confs else 0.0,
        "convergence_warnings": conv_warns,
        "invalid_probs": invalid_probs,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(all_true, all_pred, labels=classes).tolist(),
        "slices": slice_metrics,
    }


def posthoc_diagnostics(df: pd.DataFrame, variant: str, clf_name: str) -> dict[str, Any]:
    """Post-hoc only: estimate serialized joblib size, latency, traced fit RAM, and ambiguity probes.

    ``tracemalloc`` is scoped strictly to ``pipe.fit()`` and stopped before warmup and
    latency timing so Python allocation tracing never contaminates latency measurements.
    """
    X = df["code"].astype(str).values
    y = df["language"].astype(str).values

    peak_fit_traced_bytes = 0
    tracemalloc.start()
    try:
        t0 = time.perf_counter()
        pipe = Pipeline(
            [("features", build_feature_pipeline(variant)), ("clf", build_classifier(clf_name, 42))]
        )
        pipe.fit(X, y)
        fit_sec = time.perf_counter() - t0
        cur_b, peak_fit_traced_bytes = tracemalloc.get_traced_memory()
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()

    peak_fit_mb = peak_fit_traced_bytes / (1024 * 1024)
    if peak_fit_mb > MAX_TRACEMALLOC_MB:
        raise BudgetExceeded(
            f"Post-hoc Python-traced memory ceiling exceeded ({peak_fit_mb:.1f} MB > "
            f"{MAX_TRACEMALLOC_MB:.0f} MB) during fit of {variant}/{clf_name} "
            f"(current={cur_b / (1024 * 1024):.1f} MB)"
        )

    buf = io.BytesIO()
    joblib.dump(pipe, buf, compress=3)
    est_bytes = buf.tell()
    buf.close()

    assert not tracemalloc.is_tracing(), "tracemalloc must not be active during latency timing!"
    _ = pipe.predict_proba(["def warmup(): return 1"])
    lats: list[float] = []
    for text in AMBIGUITY_PROBES:
        assert not tracemalloc.is_tracing(), "tracemalloc must not be active during latency timing!"
        ts = time.perf_counter()
        _ = pipe.predict_proba([text])
        lats.append((time.perf_counter() - ts) * 1000.0)

    probe_probs = pipe.predict_proba(list(AMBIGUITY_PROBES))
    probe_confs, probe_margins = [], []
    unc_count = 0
    classes = list(pipe.classes_)
    probe_rows = []
    for text, row in zip(AMBIGUITY_PROBES, probe_probs, strict=True):
        order = np.argsort(row)[::-1]
        p1, p2 = float(row[order[0]]), float(row[order[1]])
        margin = max(0.0, p1 - p2)
        unc = (p1 < LOW_CONFIDENCE_THRESHOLD) or (margin < LOW_MARGIN_THRESHOLD)
        probe_confs.append(p1)
        probe_margins.append(margin)
        if unc:
            unc_count += 1
        probe_rows.append(
            {
                "probe": text,
                "pred": str(classes[int(order[0])]),
                "p1": round(p1, 3),
                "margin": round(margin, 3),
                "uncertain": unc,
            }
        )

    return {
        "fit_sec": round(fit_sec, 3),
        "peak_fit_traced_bytes": peak_fit_traced_bytes,
        "est_joblib_bytes": est_bytes,
        "lat_median_ms": round(float(np.median(lats)), 2),
        "lat_p95_ms": round(float(np.percentile(lats, 95)), 2),
        "uncertain_count": unc_count,
        "total_probes": len(AMBIGUITY_PROBES),
        "conf_min": round(float(np.min(probe_confs)), 3),
        "conf_mean": round(float(np.mean(probe_confs)), 3),
        "conf_max": round(float(np.max(probe_confs)), 3),
        "margin_min": round(float(np.min(probe_margins)), 3),
        "margin_mean": round(float(np.mean(probe_margins)), 3),
        "margin_max": round(float(np.max(probe_margins)), 3),
        "probes": probe_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2B-3B isolated in-memory CV runner.")
    parser.add_argument(
        "--track",
        choices=("all", "a", "b"),
        default="all",
        help="Execution track: 'all' (Track A + B), 'a' (Track A only), or 'b' (Track B only).",
    )
    args = parser.parse_args()

    start_time = time.perf_counter()
    try:
        classes = list(SUPPORTED_LANGUAGES)
        run_track_a = args.track in ("all", "a")
        run_track_b = args.track in ("all", "b")
        print(f"=== Stage 2B-3B Run Config: track={args.track} | budget={MAX_RUNTIME_SECONDS:.0f}s | OS_RSS_cap={MAX_PROCESS_RSS_MB:.0f}MB | posthoc_tracemalloc_cap={MAX_TRACEMALLOC_MB:.0f}MB ===")

        # 1. Explicit negative + positive controls for Python AST-aware masking
        neg_ctrl = run_masking_negative_controls()
        print(f"=== AST Masking Negative Controls: {len(neg_ctrl)}/{len(neg_ctrl)} UNMASKED (PASS) ===")

        # 2. Load datasets (frozen OOD benchmark is NEVER read, stat'ed, hashed, or accessed!)
        new_df = pd.read_csv(NEW_DATASET_CSV)
        new_df["source_slice"] = "new_300"
        assert len(new_df) == 300 and new_df["archetype_id"].nunique() == 300

        variants = ["E0", "E1", "E2", "E3", "E3_neg"]
        classifiers = ["CalibratedLinearSVC", "LogisticRegression_C8", "LogisticRegression_C3"]
        expected_per_track = len(variants) * len(classifiers) * len(SEEDS) * N_SPLITS
        executed_keys: set[tuple[str, str, str, int, int]] = set()
        expected_total_fits = 0

        track_a_sorted: list[dict[str, Any]] = []
        track_b_sorted: list[dict[str, Any]] = []
        combined_df: pd.DataFrame | None = None

        # 3. Track A — standalone 300 rows
        if run_track_a:
            expected_total_fits += expected_per_track
            print("\n=== TRACK A (Standalone new_300, 3x5-fold StratifiedGroupKFold) ===")
            track_a_results: list[dict[str, Any]] = []
            for var in variants:
                for clf in classifiers:
                    res = evaluate_cv(
                        new_df,
                        var,
                        clf,
                        classes,
                        "archetype_id",
                        start_time,
                        "TrackA",
                        executed_keys=executed_keys,
                    )
                    track_a_results.append(res)
            track_a_sorted = sorted(
                track_a_results,
                key=lambda r: (r["cv_macro_f1_mean"], -r["cv_logloss_mean"]),
                reverse=True,
            )
            print(f"{'Var':<7} {'Classifier':<22} {'Macro-F1 (std)':<17} {'Short':<6} {'Micro':<6} {'LL':<7} {'Brier':<7} {'MinP/R':<10} {'C/I'}")
            for r in track_a_sorted:
                print(
                    f"{r['variant']:<7} {r['classifier']:<22} "
                    f"{r['cv_macro_f1_mean']:.4f} ({r['cv_macro_f1_std']:.4f})  "
                    f"{r['short_acc_mean']:.3f}  {r['micro_acc_mean']:.3f}  "
                    f"{r['cv_logloss_mean']:.4f}  {r['cv_brier_mean']:.4f}  "
                    f"{r['min_precision']:.2f}/{r['min_recall']:.2f}  "
                    f"{r['convergence_warnings']}/{r['invalid_probs']}"
                )

        # 4. Track B — Cross-dataset same-language union-find clustering & audit
        if run_track_b:
            legacy_full = pd.read_csv(LEGACY_DATASET_CSV)
            legacy_clean = legacy_full[legacy_full["variant"] == "clean"][
                ["sample_id", "archetype_id", "language", "code"]
            ].copy()
            legacy_clean["length_tier"] = "legacy_clean"
            legacy_clean["source_slice"] = "legacy_clean_120"
            assert len(legacy_clean) == 120 and legacy_clean["archetype_id"].nunique() == 120
            legacy_clean["archetype_id"] = "leg_" + legacy_clean["archetype_id"].astype(str)

            combined_raw = pd.concat(
                [
                    new_df[["archetype_id", "language", "length_tier", "source_slice", "code"]],
                    legacy_clean[["archetype_id", "language", "length_tier", "source_slice", "code"]],
                ],
                ignore_index=True,
            )
            combined_df, same_pairs, cross_hard_negs, audit_stats = build_same_language_clusters(
                combined_raw, start_time
            )
            print("\n=== TRACK B CROSS-DATASET INDEPENDENCE AUDIT ===")
            print(f"Stats: {audit_stats}")
            if same_pairs:
                print("Same-language merged pairs (first 20):")
                for p in same_pairs[:20]:
                    print("  ", p)
            if cross_hard_negs:
                print("Cross-language hard negatives (NOT merged, first 15):")
                for p in cross_hard_negs[:15]:
                    print("  ", p)

            # 5. Track B CV (grouped strictly by same-language cluster_group_id)
            expected_total_fits += expected_per_track
            print("\n=== TRACK B (Combined 420, same-language cluster groups, 3x5-fold) ===")
            track_b_results: list[dict[str, Any]] = []
            for var in variants:
                for clf in classifiers:
                    res = evaluate_cv(
                        combined_df,
                        var,
                        clf,
                        classes,
                        "cluster_group_id",
                        start_time,
                        "TrackB",
                        executed_keys=executed_keys,
                    )
                    track_b_results.append(res)
            track_b_sorted = sorted(
                track_b_results,
                key=lambda r: (r["slices"]["new_300"]["macro_f1"], -r["cv_logloss_mean"]),
                reverse=True,
            )
            print(
                f"{'Var':<7} {'Classifier':<22} {'CombF1(std)':<16} {'new300F1':<9} "
                f"{'leg120F1':<9} {'LL':<7} {'Brier':<7} {'MinP/R':<10} {'C/I'}"
            )
            for r in track_b_sorted:
                n3 = r["slices"]["new_300"]["macro_f1"]
                l12 = r["slices"]["legacy_clean_120"]["macro_f1"]
                print(
                    f"{r['variant']:<7} {r['classifier']:<22} "
                    f"{r['cv_macro_f1_mean']:.4f} ({r['cv_macro_f1_std']:.4f}) "
                    f"{n3:.4f}    {l12:.4f}    "
                    f"{r['cv_logloss_mean']:.4f}  {r['cv_brier_mean']:.4f}  "
                    f"{r['min_precision']:.2f}/{r['min_recall']:.2f}  "
                    f"{r['convergence_warnings']}/{r['invalid_probs']}"
                )

        # Completeness assertion: every expected (track, variant, clf, seed, fold) executed once
        assert len(executed_keys) == expected_total_fits, (
            f"Incomplete CV execution: {len(executed_keys)} != {expected_total_fits}"
        )

        # 6. Detailed per-class + confusion matrix for top winner(s)
        winners_detail: list[tuple[str, dict[str, Any]]] = []
        if track_a_sorted:
            winners_detail.append(("TOP TRACK A", track_a_sorted[0]))
        if track_b_sorted:
            winners_detail.append(("TOP TRACK B", track_b_sorted[0]))
        for title, winner in winners_detail:
            print(f"\n=== {title}: {winner['variant']} + {winner['classifier']} ===")
            print(
                f"conf_correct={winner['mean_conf_correct']:.3f} | "
                f"conf_incorrect={winner['mean_conf_incorrect']:.3f}"
            )
            print("Slices:", winner["slices"])
            for cls, st in winner["per_class"].items():
                print(
                    f"  {cls:<11} P={st['precision']:.3f}  R={st['recall']:.3f}  "
                    f"F1={st['f1']:.3f}  n={st['support']}"
                )
            hdr = "           " + " ".join(f"{c[:4]:>5}" for c in classes)
            print(hdr)
            for i, cls in enumerate(classes):
                print(f"  {cls:<9}" + " ".join(f"{v:>5}" for v in winner["confusion_matrix"][i]))

        # 7. Post-hoc diagnostics (NOT used for model selection! tracemalloc strictly inside fit().)
        print(
            "\n=== POST-HOC DIAGNOSTICS "
            "(Diagnostic-Only, Non-Selection; tracemalloc strictly around pipe.fit()) ==="
        )
        posthoc_targets: list[tuple[str, pd.DataFrame, dict[str, Any]]] = []
        if track_a_sorted:
            posthoc_targets.append(("TrackA_Top", new_df, track_a_sorted[0]))
        if track_b_sorted and combined_df is not None:
            posthoc_targets.append(("TrackB_Top", combined_df, track_b_sorted[0]))

        peak_traced_bytes = 0
        for label, frame, w in posthoc_targets:
            check_budget(start_time, f"Post-hoc {label} {w['variant']}/{w['classifier']}")
            d = posthoc_diagnostics(frame, w["variant"], w["classifier"])
            peak_traced_bytes = max(peak_traced_bytes, int(d["peak_fit_traced_bytes"]))
            check_budget(start_time, f"Post-hoc done {label} {w['variant']}/{w['classifier']}")
            print(
                f"  [{label}: {w['variant']} + {w['classifier']}] "
                f"fit={d['fit_sec']:.3f}s | est_joblib={d['est_joblib_bytes']:,} B | "
                f"lat_med={d['lat_median_ms']:.2f}ms (p95={d['lat_p95_ms']:.2f}ms) | "
                f"probes_uncertain={d['uncertain_count']}/{d['total_probes']} | "
                f"conf=[{d['conf_min']:.3f}, {d['conf_mean']:.3f}, {d['conf_max']:.3f}] | "
                f"margin=[{d['margin_min']:.3f}, {d['margin_mean']:.3f}, {d['margin_max']:.3f}]"
            )
            for pr in d["probes"]:
                print(
                    f"    {pr['probe']:<20} -> {pr['pred']:<10} p={pr['p1']:.3f} m={pr['margin']:.3f} unc={pr['uncertain']}"
                )

        current_rss_mb, peak_rss_mb = get_process_memory_mb()
        elapsed = time.perf_counter() - start_time
        print(
            f"\nSTATUS: COMPLETE | track={args.track} | "
            f"Unique executed fits: {len(executed_keys)}/{expected_total_fits} | "
            f"Elapsed: {elapsed:.2f}s / {MAX_RUNTIME_SECONDS:.0f}s"
        )
        print(
            f"OS Process Memory ({format_rss_summary(current_rss_mb, peak_rss_mb)}) / "
            f"ceiling {MAX_PROCESS_RSS_MB:.0f} MB"
        )
        print(
            f"Peak post-hoc Python-traced memory (tracemalloc, NOT total OS process RAM): "
            f"{peak_traced_bytes / (1024 * 1024):.2f} MB / {MAX_TRACEMALLOC_MB:.0f} MB"
        )
        print("Disk model artifacts written: 0")
        return 0
    except BudgetExceeded as exc:
        print(f"\nSTATUS: INCOMPLETE — {exc}")
        return 2
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()


if __name__ == "__main__":
    raise SystemExit(main())
