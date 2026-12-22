"""Stage 2B-4A single one-shot frozen OOD evaluation runner (Option 1: strict zero-.env).

STRICT DESIGN & SAFETY GUARANTEES:
- Does NOT import ``src.config``, ``dotenv``, or any ``scripts.*`` module that
  transitively imports ``src.config`` (zero ``.env`` reads, zero ``os.environ`` access).
- Reuses ONLY confirmed side-effect-free project modules:
  ``src.language_detection`` and ``src.schemas``.
- Defines the exact ``E3 + CalibratedLinearSVC`` pipeline and memory helpers
  independently, matching ``scripts/compare_language_models_v2.py`` verbatim.
- Fits the single locked candidate (``E3 + CalibratedLinearSVC``, ``seed=42``) on
  ``combined_420`` strictly in memory BEFORE opening the frozen benchmark.
- Performs ZERO disk writes of model artifacts (uses ``io.BytesIO`` for size estimation).
- Enforces hard exact-normalized overlap checks against BOTH training CSVs;
  nearest-neighbor similarity checks are strictly diagnostic-only.
- Keeps raw ML probability metrics strictly separate from deterministic Phase 1
  resolution outputs (never treats overrides as calibrated probabilities).
- Scopes ``tracemalloc`` strictly to ``pipe.fit()`` and asserts it is stopped
  before any warmup or latency measurement.
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import difflib
import hashlib
import io
import json
import platform
import re
import sys
import time
import tokenize
import tracemalloc
from collections import Counter
from ctypes import wintypes
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.validation import check_is_fitted

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Confirmed zero-side-effect project modules ONLY
from src.language_detection import (  # noqa: E402
    LOW_CONFIDENCE_THRESHOLD,
    LOW_MARGIN_THRESHOLD,
    resolve_language_prediction,
)
from src.schemas import LanguagePrediction  # noqa: E402

assert "src.config" not in sys.modules, "Forbidden transitive import: src.config"
assert "dotenv" not in sys.modules, "Forbidden transitive import: dotenv"

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
NEW_DATASET_CSV = DATA_DIR / "language_detection_samples.csv"
LEGACY_DATASET_CSV = DATA_DIR / "code_dataset.csv"
LANG_MODEL_PATH = MODELS_DIR / "language_classifier.joblib"
QUAL_MODEL_PATH = MODELS_DIR / "quality_estimator.joblib"
BENCHMARK_PATH = PROJECT_ROOT / "tests" / "fixtures" / "language_eval_benchmark.json"

SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "Python",
    "JavaScript",
    "TypeScript",
    "Java",
    "C++",
    "C",
    "Go",
    "Rust",
    "SQL",
    "HTML/CSS",
)

ALLOWED_CATEGORIES = frozenset(
    {
        "reported_issue",
        "short_idiom",
        "identifier_collision",
        "embedded_string",
        "standard",
        "ambiguous",
    }
)

RANDOM_SEED = 42
MAX_RUNTIME_SECONDS = 300.0
MAX_PROCESS_RSS_MB = 2048.0
MAX_TRACEMALLOC_MB = 256.0
WARMUP_CALLS = 20

# Pre-registered NEW Stage 2B-4A OOD acceptance gates (unchanged; NOT historical 2B-3B CV gates)
GATE_RAW_ACCURACY_MIN = 0.85
GATE_RAW_MACRO_F1_MIN = 0.85
GATE_RAW_LOGLOSS_MAX_EXCL = 0.60
GATE_RAW_BRIER_MAX_EXCL = 0.28
GATE_REFINED_ACCURACY_MIN = 0.90
GATE_AMBIGUOUS_UNCERTAIN_COUNT = 4
GATE_LATENCY_P95_MS_MAX = 20.0
GATE_EST_JOBLIB_BYTES_MAX = 5 * 1024 * 1024

EXPECTED_TOTAL_CASES = 49
EXPECTED_LABELED_CASES = 45
EXPECTED_AMBIGUOUS_CASES = 4

# Exact E3 definitions matching scripts/compare_language_models_v2.py verbatim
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


def check_runtime_and_rss(start_time: float, label: str) -> tuple[float | None, float]:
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
    return current_rss_mb, peak_rss_mb


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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
    """Exact E3 FeatureUnion matching ``scripts/compare_language_models_v2.py``."""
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


def build_locked_classifier() -> BaseEstimator:
    """Exact locked classifier matching ``build_classifier('CalibratedLinearSVC', 42)``."""
    return CalibratedClassifierCV(
        LinearSVC(C=2.0, random_state=RANDOM_SEED),
        cv=3,
        method="sigmoid",
    )


def _extract_assigned_literal(tree: ast.Module, name: str) -> Any:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    return ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == name and node.value is not None:
                return ast.literal_eval(node.value)
    raise KeyError(f"Constant assignment not found: {name}")


def _extract_frozenset_literal(tree: ast.Module, name: str) -> frozenset[Any]:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    if (
                        isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Name)
                        and node.value.func.id == "frozenset"
                        and len(node.value.args) == 1
                    ):
                        return frozenset(ast.literal_eval(node.value.args[0]))
    raise KeyError(f"frozenset assignment not found: {name}")


def _extract_def_node(tree: ast.Module, name: str) -> ast.FunctionDef | ast.ClassDef:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return node
    raise KeyError(f"Definition not found: {name}")


def _call_kwargs_map(call: ast.Call) -> dict[str, str]:
    return {kw.arg: ast.dump(kw.value) for kw in call.keywords if kw.arg is not None}


def verify_source_equivalence(
    runner_path: Path = Path(__file__),
    v2_path: Path = PROJECT_ROOT / "scripts" / "compare_language_models_v2.py",
    config_path: Path = PROJECT_ROOT / "src" / "config.py",
) -> dict[str, Any]:
    """Static AST-only source equivalence check (ZERO imports of restricted modules)."""
    runner_tree = ast.parse(runner_path.read_text(encoding="utf-8"))
    v2_tree = ast.parse(v2_path.read_text(encoding="utf-8"))
    cfg_tree = ast.parse(config_path.read_text(encoding="utf-8"))

    # 1. Exact literal constants
    assert _extract_assigned_literal(runner_tree, "SUPPORTED_LANGUAGES") == _extract_assigned_literal(
        cfg_tree, "SUPPORTED_LANGUAGES"
    ), "SUPPORTED_LANGUAGES mismatch vs src/config.py"
    for const_name in ("BASE_TOKEN_PATTERN", "E1_PATTERNS", "E2_EXTRA_PATTERNS"):
        assert _extract_assigned_literal(runner_tree, const_name) == _extract_assigned_literal(
            v2_tree, const_name
        ), f"{const_name} mismatch vs compare_language_models_v2.py"
    assert _extract_frozenset_literal(
        runner_tree, "PYTHON_STRUCT_ITER_HELPERS"
    ) == _extract_frozenset_literal(v2_tree, "PYTHON_STRUCT_ITER_HELPERS")

    e1_val = _extract_assigned_literal(runner_tree, "E1_PATTERNS")
    e2_extra_val = _extract_assigned_literal(runner_tree, "E2_EXTRA_PATTERNS")
    assert len(e1_val) == 59, f"Expected 59 E1 patterns, got {len(e1_val)}"
    assert len(e2_extra_val) == 18, f"Expected 18 E2_EXTRA patterns, got {len(e2_extra_val)}"

    # 2. Exact AST equality for pure helper functions and transformer class
    for sym in ("has_strong_python_structure", "mask_python_string_literals", "RegexSyntaxTransformer"):
        r_node = _extract_def_node(runner_tree, sym)
        v_node = _extract_def_node(v2_tree, sym)
        assert ast.dump(r_node) == ast.dump(v_node), f"AST mismatch for {sym}"

    # 3. Exact FeatureUnion branch hyperparameters for E3
    r_pipe_fn = _extract_def_node(runner_tree, "build_e3_feature_pipeline")
    v_pipe_fn = _extract_def_node(v2_tree, "build_feature_pipeline")

    def _collect_vectorizer_kwargs(fn_node: ast.AST) -> dict[str, dict[str, str]]:
        found: dict[str, dict[str, str]] = {}
        for node in ast.walk(fn_node):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
                    if node.value.func.id == "TfidfVectorizer":
                        found[node.targets[0].id] = _call_kwargs_map(node.value)
        return found

    r_vecs = _collect_vectorizer_kwargs(r_pipe_fn)
    v_vecs = _collect_vectorizer_kwargs(v_pipe_fn)
    assert set(r_vecs.keys()) == {"char_plain", "word_cs", "word_ci"}
    assert r_vecs == v_vecs, f"TfidfVectorizer kwargs mismatch: {r_vecs} vs {v_vecs}"

    def _find_e3_syntax_call(fn_node: ast.AST) -> ast.Call:
        for node in ast.walk(fn_node):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "RegexSyntaxTransformer"
                and len(node.args) == 1
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "E2_PATTERNS"
            ):
                kw = _call_kwargs_map(node)
                if kw.get("mask_py_strings") == ast.dump(ast.Constant(value=True)):
                    return node
        raise AssertionError("E3 RegexSyntaxTransformer(E2_PATTERNS, mask_py_strings=True) call not found")

    _ = _find_e3_syntax_call(r_pipe_fn)
    _ = _find_e3_syntax_call(v_pipe_fn)

    def _extract_feature_union_branches(fn_node: ast.AST) -> list[tuple[str, str]]:
        for node in ast.walk(fn_node):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "FeatureUnion"
                and len(node.args) == 1
                and isinstance(node.args[0], ast.List)
            ):
                branches: list[tuple[str, str]] = []
                for elt in node.args[0].elts:
                    if (
                        isinstance(elt, ast.Tuple)
                        and len(elt.elts) == 2
                        and isinstance(elt.elts[0], ast.Constant)
                        and isinstance(elt.elts[0].value, str)
                        and isinstance(elt.elts[1], ast.Name)
                    ):
                        branches.append((elt.elts[0].value, elt.elts[1].id))
                    else:
                        raise AssertionError("Unexpected FeatureUnion branch tuple structure")
                return branches
        raise AssertionError("FeatureUnion([...]) call not found")

    expected_branch_names = ["char_plain", "token_cs", "token_ci", "syntax"]
    r_branches = _extract_feature_union_branches(r_pipe_fn)
    v_branches = _extract_feature_union_branches(v_pipe_fn)
    assert [b[0] for b in r_branches] == expected_branch_names, (
        f"Unexpected runner FeatureUnion branch order: {r_branches}"
    )
    assert r_branches == v_branches, f"FeatureUnion branch mismatch: {r_branches} vs {v_branches}"

    # 4. Exact classifier parameters & random seed (seed=42)
    r_clf_fn = _extract_def_node(runner_tree, "build_locked_classifier")
    v_clf_fn = _extract_def_node(v2_tree, "build_classifier")

    def _find_calibrated_svc_spec(fn_node: ast.AST) -> tuple[dict[str, str], dict[str, str]]:
        for node in ast.walk(fn_node):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "CalibratedClassifierCV"
                and node.args
                and isinstance(node.args[0], ast.Call)
                and isinstance(node.args[0].func, ast.Name)
                and node.args[0].func.id == "LinearSVC"
            ):
                return _call_kwargs_map(node), _call_kwargs_map(node.args[0])
        raise AssertionError("CalibratedClassifierCV(LinearSVC(...)) not found")

    r_cal_kw, r_svc_kw = _find_calibrated_svc_spec(r_clf_fn)
    v_cal_kw, v_svc_kw = _find_calibrated_svc_spec(v_clf_fn)
    assert r_cal_kw == v_cal_kw, f"CalibratedClassifierCV kwargs mismatch: {r_cal_kw} vs {v_cal_kw}"
    assert r_svc_kw.get("C") == v_svc_kw.get("C"), f"LinearSVC C mismatch: {r_svc_kw} vs {v_svc_kw}"
    assert r_svc_kw.get("random_state") == ast.dump(ast.Name(id="RANDOM_SEED", ctx=ast.Load()))
    assert _extract_assigned_literal(runner_tree, "RANDOM_SEED") == RANDOM_SEED
    assert v_svc_kw.get("random_state") == ast.dump(ast.Name(id="seed", ctx=ast.Load()))

    # 5. Forbidden imports & calls audit on the runner itself
    forbidden_modules = {
        "src.config",
        "dotenv",
        "scripts.build_language_dataset",
        "scripts.compare_language_models_v2",
        "scripts.eval_language_baseline",
    }
    for node in ast.walk(runner_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in forbidden_modules, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module not in forbidden_modules, f"Forbidden import from: {node.module}"
        elif isinstance(node, ast.Attribute) and node.attr in {"environ", "getenv"}:
            raise AssertionError(f"Forbidden environment access: .{node.attr}")
        elif isinstance(node, ast.Name) and node.id == "load_dotenv":
            raise AssertionError("Forbidden load_dotenv reference")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr == "dump"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "joblib"
            ):
                assert (
                    len(node.args) >= 2
                    and isinstance(node.args[1], ast.Name)
                    and node.args[1].id == "buf"
                ), "joblib.dump allowed ONLY with in-memory BytesIO buffer 'buf'"

    return {
        "status": "PASS",
        "e1_patterns": len(e1_val),
        "e2_extra_patterns": len(e2_extra_val),
        "e2_total_patterns": len(e1_val) + len(e2_extra_val),
        "random_seed": RANDOM_SEED,
    }


def load_training_combined_420() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load exact ``combined_420`` training set plus full legacy CSV for overlap checking."""
    new_df = pd.read_csv(NEW_DATASET_CSV)
    new_df["source_slice"] = "new_300"
    assert len(new_df) == 300 and new_df["archetype_id"].nunique() == 300

    legacy_full = pd.read_csv(LEGACY_DATASET_CSV)
    legacy_clean = legacy_full[legacy_full["variant"] == "clean"][
        ["sample_id", "archetype_id", "language", "code"]
    ].copy()
    legacy_clean["length_tier"] = "legacy_clean"
    legacy_clean["source_slice"] = "legacy_clean_120"
    assert len(legacy_clean) == 120 and legacy_clean["archetype_id"].nunique() == 120
    legacy_clean["archetype_id"] = "leg_" + legacy_clean["archetype_id"].astype(str)

    combined = pd.concat(
        [
            new_df[["archetype_id", "language", "length_tier", "source_slice", "code"]],
            legacy_clean[["archetype_id", "language", "length_tier", "source_slice", "code"]],
        ],
        ignore_index=True,
    )
    assert len(combined) == 420
    return combined, new_df, legacy_full


def load_and_validate_frozen_benchmark(
    benchmark_path: Path,
    new_df: pd.DataFrame,
    legacy_full: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]], str]:
    """Load frozen benchmark once (bytes -> SHA-256 + JSON), validate schema/counts & overlap."""
    raw_bytes = benchmark_path.read_bytes()
    bench_sha = hashlib.sha256(raw_bytes).hexdigest()
    cases = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Benchmark fixture must be a non-empty JSON list.")

    seen_ids: set[str] = set()
    canonical = set(SUPPORTED_LANGUAGES)
    required_keys = {"id", "category", "expected_language", "expect_uncertain", "code", "rationale"}
    labeled_count = 0
    ambiguous_count = 0

    for item in cases:
        missing = required_keys - set(item.keys())
        if missing:
            raise ValueError(f"Case {item.get('id', '?')} missing keys: {sorted(missing)}")
        cid = str(item["id"]).strip()
        if not cid or cid in seen_ids:
            raise ValueError(f"Invalid or duplicate benchmark id: {cid!r}")
        seen_ids.add(cid)

        if item["category"] not in ALLOWED_CATEGORIES:
            raise ValueError(f"Case {cid} has invalid category: {item['category']!r}")
        if not isinstance(item["expect_uncertain"], bool):
            raise ValueError(f"Case {cid} expect_uncertain must be bool.")
        if item["expect_uncertain"]:
            if item["expected_language"] is not None:
                raise ValueError(f"Ambiguous case {cid} must have expected_language=null.")
            ambiguous_count += 1
        else:
            if item["expected_language"] not in canonical:
                raise ValueError(
                    f"Case {cid} expected_language {item['expected_language']!r} not canonical."
                )
            labeled_count += 1
        if not str(item["code"]).strip():
            raise ValueError(f"Case {cid} code must be non-empty.")
        if not str(item["rationale"]).strip():
            raise ValueError(f"Case {cid} rationale must be non-empty.")

    assert len(cases) == EXPECTED_TOTAL_CASES, f"Expected {EXPECTED_TOTAL_CASES} cases, got {len(cases)}"
    assert labeled_count == EXPECTED_LABELED_CASES, f"Expected {EXPECTED_LABELED_CASES} labeled, got {labeled_count}"
    assert ambiguous_count == EXPECTED_AMBIGUOUS_CASES, (
        f"Expected {EXPECTED_AMBIGUOUS_CASES} ambiguous, got {ambiguous_count}"
    )

    # Hard exact-normalized overlap check against ALL rows of BOTH training CSVs
    new_norms = {normalize_code(str(c)) for c in new_df["code"].tolist()}
    leg_norms = {normalize_code(str(c)) for c in legacy_full["code"].tolist()}
    overlaps = [
        str(item["id"])
        for item in cases
        if normalize_code(str(item["code"])) in new_norms
        or normalize_code(str(item["code"])) in leg_norms
    ]

    # Diagnostic-only nearest-neighbor similarity vs. training rows (NEVER used for tuning/selection)
    train_records: list[tuple[str, str, str, str, set[str]]] = []
    for _, row in new_df.iterrows():
        c = normalize_code(str(row["code"]))
        train_records.append(("new_300", str(row["archetype_id"]), str(row["language"]), c, code_tokens(c)))
    for _, row in legacy_full[legacy_full["variant"] == "clean"].iterrows():
        c = normalize_code(str(row["code"]))
        train_records.append(
            ("legacy_clean_120", f"leg_{row['archetype_id']}", str(row["language"]), c, code_tokens(c))
        )

    nearest_diag: list[dict[str, Any]] = []
    for item in cases:
        b_norm = normalize_code(str(item["code"]))
        b_toks = code_tokens(b_norm)
        best_seq = -1.0
        best_rec: dict[str, Any] = {}
        for s_name, aid, lang, t_norm, t_toks in train_records:
            seq = difflib.SequenceMatcher(None, b_norm, t_norm).ratio()
            union = b_toks | t_toks
            jacc = (len(b_toks & t_toks) / len(union)) if union else 0.0
            if seq > best_seq:
                best_seq = seq
                best_rec = {
                    "benchmark_id": str(item["id"]),
                    "nearest_slice": s_name,
                    "nearest_id": aid,
                    "nearest_lang": lang,
                    "seq_ratio": round(seq, 3),
                    "token_jaccard": round(jacc, 3),
                }
        if best_rec:
            nearest_diag.append(best_rec)
    nearest_diag.sort(key=lambda r: r["seq_ratio"], reverse=True)
    return cases, overlaps, nearest_diag[:10], bench_sha


def _latency_summary(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 3),
        "median": round(float(np.median(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def evaluate_frozen_ood() -> dict[str, Any]:
    """Run the locked one-shot Stage 2B-4A frozen OOD evaluation strictly in memory."""
    start_time = time.perf_counter()
    equiv = verify_source_equivalence()

    # Pre-run environment & artifact hashes (recorded BEFORE touching frozen benchmark)
    pre_lang_sha = sha256_file(LANG_MODEL_PATH)
    pre_qual_sha = sha256_file(QUAL_MODEL_PATH)
    new_csv_sha = sha256_file(NEW_DATASET_CSV)
    leg_csv_sha = sha256_file(LEGACY_DATASET_CSV)

    # Fit locked candidate strictly in memory BEFORE opening frozen benchmark
    combined_df, new_df, legacy_full = load_training_combined_420()
    X_train = combined_df["code"].astype(str).values
    y_train = combined_df["language"].astype(str).values

    peak_fit_traced_bytes = 0
    tracemalloc.start()
    try:
        t_fit = time.perf_counter()
        pipe = Pipeline(
            [
                ("features", build_e3_feature_pipeline()),
                ("clf", build_locked_classifier()),
            ]
        )
        pipe.fit(X_train, y_train)
        fit_sec = time.perf_counter() - t_fit
        cur_b, peak_fit_traced_bytes = tracemalloc.get_traced_memory()
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()

    peak_fit_traced_mb = peak_fit_traced_bytes / (1024.0 * 1024.0)
    if peak_fit_traced_mb > MAX_TRACEMALLOC_MB:
        raise BudgetExceeded(
            f"Fit-time Python-traced memory ceiling exceeded ({peak_fit_traced_mb:.2f} MB > "
            f"{MAX_TRACEMALLOC_MB:.0f} MB; current={cur_b / (1024.0 * 1024.0):.2f} MB)"
        )
    check_runtime_and_rss(start_time, "after in-memory candidate fit")

    # Estimate serialized artifact size strictly in memory (zero disk writes)
    buf = io.BytesIO()
    joblib.dump(pipe, buf, compress=3)
    est_joblib_bytes = buf.tell()
    buf.close()

    # Load frozen benchmark ONCE after candidate is fitted & locked (SHA-256 from same raw bytes)
    cases, overlaps, nearest_diag, bench_sha = load_and_validate_frozen_benchmark(
        BENCHMARK_PATH, new_df, legacy_full
    )
    if overlaps:
        raise AssertionError(f"Frozen benchmark overlaps with training CSVs: {overlaps}")

    classes = list(SUPPORTED_LANGUAGES)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    pipe_classes = [str(c) for c in pipe.classes_]
    assert set(pipe_classes) == set(classes), f"Unexpected pipeline classes: {pipe_classes}"

    # Clean un-traced warmup & inference timing
    assert not tracemalloc.is_tracing(), "tracemalloc must not be active during warmup/timing!"
    warmup_code = "def warmup(): return 1\n"
    for _ in range(WARMUP_CALLS):
        wp = pipe.predict_proba([warmup_code])[0]
        w_pred = LanguagePrediction(
            predicted_language=pipe_classes[int(np.argmax(wp))],
            confidence=round(float(np.max(wp)), 4),
            low_confidence=True,
            model_name="E3+CalibratedLinearSVC",
        )
        _ = resolve_language_prediction(warmup_code, w_pred)

    invalid_probs = 0
    raw_lats_ms: list[float] = []
    e2e_lats_ms: list[float] = []
    case_rows: list[dict[str, Any]] = []

    y_true: list[str] = []
    y_raw: list[str] = []
    y_refined: list[str] = []
    y_prob_rows: list[np.ndarray] = []
    raw_corr_confs: list[float] = []
    raw_incorr_confs: list[float] = []
    high_conf_errors = 0
    raw_correct_refined_changed = 0
    method_counts: Counter[str] = Counter()

    for item in cases:
        check_runtime_and_rss(start_time, f"benchmark case {item['id']}")
        assert not tracemalloc.is_tracing(), "tracemalloc must not be active during latency timing!"

        code = str(item["code"])
        t0 = time.perf_counter()
        probs_raw = pipe.predict_proba([code])[0]
        raw_lat_ms = (time.perf_counter() - t0) * 1000.0

        all_finite = bool(np.all(np.isfinite(probs_raw)))
        row_sum = float(np.sum(probs_raw)) if all_finite else float("nan")
        if (
            not all_finite
            or bool(np.any(probs_raw < -1e-6))
            or not np.isfinite(row_sum)
            or row_sum <= 0.0
            or not np.isclose(row_sum, 1.0, atol=1e-3)
        ):
            invalid_probs += 1
            raise AssertionError(
                f"Invalid raw probability vector for case {item['id']}: "
                f"all_finite={all_finite}, row_sum={row_sum!r}, invalid_probs={invalid_probs}"
            )
        probs_clean = np.clip(probs_raw, 0.0, 1.0)
        clean_sum = float(np.sum(probs_clean))
        if not np.isfinite(clean_sum) or clean_sum <= 0.0:
            invalid_probs += 1
            raise AssertionError(
                f"Invalid post-clip probability sum for case {item['id']}: clean_sum={clean_sum!r}"
            )
        probs_clean = probs_clean / clean_sum

        aligned = np.zeros(len(classes), dtype=np.float64)
        for src_idx, cls_name in enumerate(pipe_classes):
            aligned[class_to_idx[cls_name]] = float(probs_clean[src_idx])

        order = np.argsort(aligned)[::-1]
        raw_best = float(aligned[order[0]])
        raw_second = float(aligned[order[1]]) if len(order) > 1 else 0.0
        raw_margin = max(0.0, raw_best - raw_second)
        is_low_conf = (raw_best < LOW_CONFIDENCE_THRESHOLD) or (raw_margin < LOW_MARGIN_THRESHOLD)

        top_preds = [(classes[int(idx)], round(float(aligned[idx]), 4)) for idx in order[:3]]
        raw_lang = classes[int(order[0])]
        raw_pred = LanguagePrediction(
            predicted_language=raw_lang,
            confidence=round(raw_best, 4),
            confidence_margin=round(raw_margin, 4),
            top_predictions=top_preds,
            low_confidence=is_low_conf,
            resolved_language=raw_lang,
            resolution_method="uncertain" if is_low_conf else "ml",
            model_name="E3+CalibratedLinearSVC",
            latency_ms=round(raw_lat_ms, 2),
        )
        resolution = resolve_language_prediction(code, raw_pred)
        e2e_lat_ms = (time.perf_counter() - t0) * 1000.0

        raw_lats_ms.append(raw_lat_ms)
        e2e_lats_ms.append(e2e_lat_ms)

        expected = item["expected_language"]
        expect_uncertain = bool(item["expect_uncertain"])
        is_short = len(code.strip()) <= 120
        raw_correct = (raw_lang == expected) if not expect_uncertain else None
        refined_correct = (resolution.resolved_language == expected) if not expect_uncertain else None
        uncertain_ok = (resolution.is_uncertain is True) if expect_uncertain else None

        if not expect_uncertain:
            y_true.append(str(expected))
            y_raw.append(raw_lang)
            y_refined.append(resolution.resolved_language)
            y_prob_rows.append(aligned)
            method_counts[resolution.method] += 1
            if raw_correct:
                raw_corr_confs.append(raw_best)
                if resolution.resolved_language != raw_lang:
                    raw_correct_refined_changed += 1
            else:
                raw_incorr_confs.append(raw_best)
                if not is_low_conf:
                    high_conf_errors += 1

        case_rows.append(
            {
                "id": str(item["id"]),
                "category": str(item["category"]),
                "chars": len(code.strip()),
                "is_short": is_short,
                "expected": expected,
                "expect_uncertain": expect_uncertain,
                "raw_pred": raw_lang,
                "raw_conf": round(raw_best, 4),
                "raw_margin": round(raw_margin, 4),
                "raw_low_conf": is_low_conf,
                "refined_pred": resolution.resolved_language,
                "resolution_method": resolution.method,
                "refined_uncertain": resolution.is_uncertain,
                "evidence": list(resolution.evidence),
                "raw_correct": raw_correct,
                "refined_correct": refined_correct,
                "uncertain_ok": uncertain_ok,
                "raw_latency_ms": round(raw_lat_ms, 3),
                "e2e_latency_ms": round(e2e_lat_ms, 3),
            }
        )

    assert invalid_probs == 0, f"Invalid probabilities detected: {invalid_probs}"

    # Raw ML probability & classification metrics (45 labeled cases ONLY)
    prob_mat = np.vstack(y_prob_rows)
    y_true_idx = np.array([class_to_idx[lbl] for lbl in y_true])
    onehot = np.zeros_like(prob_mat)
    onehot[np.arange(len(y_true_idx)), y_true_idx] = 1.0

    raw_logloss = float(log_loss(y_true_idx, prob_mat, labels=list(range(len(classes)))))
    raw_brier = float(np.mean(np.sum((prob_mat - onehot) ** 2, axis=1)))
    raw_acc = float(accuracy_score(y_true, y_raw))
    raw_macro_f1 = float(f1_score(y_true, y_raw, labels=classes, average="macro", zero_division=0))
    raw_p, raw_r, raw_f1, raw_s = precision_recall_fscore_support(
        y_true, y_raw, labels=classes, zero_division=0
    )
    raw_cm = confusion_matrix(y_true, y_raw, labels=classes).tolist()

    # Phase 1 deterministic refined metrics (probability calibration metrics strictly N/A)
    ref_acc = float(accuracy_score(y_true, y_refined))
    ref_macro_f1 = float(f1_score(y_true, y_refined, labels=classes, average="macro", zero_division=0))
    ref_p, ref_r, ref_f1, ref_s = precision_recall_fscore_support(
        y_true, y_refined, labels=classes, zero_division=0
    )
    ref_cm = confusion_matrix(y_true, y_refined, labels=classes).tolist()

    short_rows = [r for r in case_rows if (not r["expect_uncertain"]) and r["is_short"]]
    amb_rows = [r for r in case_rows if r["expect_uncertain"]]
    raw_short_ok = sum(1 for r in short_rows if r["raw_correct"] is True)
    ref_short_ok = sum(1 for r in short_rows if r["refined_correct"] is True)
    amb_raw_unc_ok = sum(1 for r in amb_rows if r["raw_low_conf"] is True)
    amb_ref_unc_ok = sum(1 for r in amb_rows if r["uncertain_ok"] is True)

    raw_lat_stats = _latency_summary(raw_lats_ms)
    e2e_lat_stats = _latency_summary(e2e_lats_ms)

    # Post-run integrity checks on existing production model artifacts
    post_lang_sha = sha256_file(LANG_MODEL_PATH)
    post_qual_sha = sha256_file(QUAL_MODEL_PATH)
    artifacts_unchanged = (pre_lang_sha == post_lang_sha) and (pre_qual_sha == post_qual_sha)
    assert artifacts_unchanged, "Production model SHA-256 changed during evaluation!"

    current_rss_mb, peak_rss_mb = get_process_memory_mb()
    elapsed = time.perf_counter() - start_time

    gates = {
        "raw_ml_accuracy_ge_0_85": raw_acc >= GATE_RAW_ACCURACY_MIN,
        "raw_ml_macro_f1_ge_0_85": raw_macro_f1 >= GATE_RAW_MACRO_F1_MIN,
        "raw_ml_logloss_lt_0_60": raw_logloss < GATE_RAW_LOGLOSS_MAX_EXCL,
        "raw_ml_brier_lt_0_28": raw_brier < GATE_RAW_BRIER_MAX_EXCL,
        "phase1_refined_accuracy_ge_0_90": ref_acc >= GATE_REFINED_ACCURACY_MIN,
        "ambiguous_uncertain_4_of_4": amb_ref_unc_ok == GATE_AMBIGUOUS_UNCERTAIN_COUNT,
        "exact_normalized_overlap_0": len(overlaps) == 0,
        "clean_raw_latency_p95_le_20ms": raw_lat_stats["p95"] <= GATE_LATENCY_P95_MS_MAX,
        "clean_e2e_latency_p95_le_20ms": e2e_lat_stats["p95"] <= GATE_LATENCY_P95_MS_MAX,
        "est_joblib_bytes_le_5mb": est_joblib_bytes <= GATE_EST_JOBLIB_BYTES_MAX,
        "invalid_probs_0": invalid_probs == 0,
        "production_artifacts_unchanged": artifacts_unchanged,
    }

    return {
        "status": "COMPLETE",
        "overall_new_ood_gates_pass": all(gates.values()),
        "source_equivalence": equiv,
        "environment": {
            "platform": platform.platform(),
            "python": sys.version,
            "processor": platform.processor(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
            "random_seed": RANDOM_SEED,
        },
        "hashes": {
            "language_classifier_joblib_pre": pre_lang_sha,
            "language_classifier_joblib_post": post_lang_sha,
            "quality_estimator_joblib_pre": pre_qual_sha,
            "quality_estimator_joblib_post": post_qual_sha,
            "language_detection_samples_csv": new_csv_sha,
            "code_dataset_csv": leg_csv_sha,
            "frozen_benchmark_json": bench_sha,
        },
        "fit_and_resources": {
            "fit_sec": round(fit_sec, 3),
            "fit_peak_tracemalloc_mb": round(peak_fit_traced_mb, 2),
            "est_joblib_bytes": est_joblib_bytes,
            "elapsed_sec": round(elapsed, 2),
            "os_current_rss_mb": round(current_rss_mb, 2) if current_rss_mb is not None else None,
            "os_peak_rss_mb": round(peak_rss_mb, 2),
            "raw_latency_ms": raw_lat_stats,
            "e2e_latency_ms": e2e_lat_stats,
            "disk_model_artifacts_written": 0,
        },
        "leakage_audit": {
            "exact_normalized_overlaps": overlaps,
            "diagnostic_top10_nearest_neighbors": nearest_diag,
        },
        "raw_ml_metrics": {
            "labeled_cases": len(y_true),
            "correct": sum(1 for r in case_rows if r["raw_correct"] is True),
            "accuracy": round(raw_acc, 4),
            "macro_f1": round(raw_macro_f1, 4),
            "short_labeled_cases": len(short_rows),
            "short_correct": raw_short_ok,
            "short_accuracy": round(raw_short_ok / len(short_rows), 4) if short_rows else 0.0,
            "logloss_unrounded": round(raw_logloss, 4),
            "brier_unrounded": round(raw_brier, 4),
            "mean_conf_correct": round(float(np.mean(raw_corr_confs)), 4) if raw_corr_confs else None,
            "mean_conf_incorrect": round(float(np.mean(raw_incorr_confs)), 4) if raw_incorr_confs else None,
            "high_conf_errors": high_conf_errors,
            "invalid_probs": invalid_probs,
            "per_class": {
                cls: {
                    "accuracy_recall": round(float(raw_r[i]), 4),
                    "precision": round(float(raw_p[i]), 4),
                    "recall": round(float(raw_r[i]), 4),
                    "f1": round(float(raw_f1[i]), 4),
                    "support": int(raw_s[i]),
                }
                for i, cls in enumerate(classes)
            },
            "confusion_matrix": raw_cm,
        },
        "phase1_refined_metrics": {
            "labeled_cases": len(y_true),
            "correct": sum(1 for r in case_rows if r["refined_correct"] is True),
            "accuracy": round(ref_acc, 4),
            "macro_f1": round(ref_macro_f1, 4),
            "short_labeled_cases": len(short_rows),
            "short_correct": ref_short_ok,
            "short_accuracy": round(ref_short_ok / len(short_rows), 4) if short_rows else 0.0,
            "logloss": "N/A (deterministic override — not calibrated probabilities)",
            "brier": "N/A (deterministic override — not calibrated probabilities)",
            "resolution_method_counts": dict(method_counts),
            "raw_correct_refined_changed": raw_correct_refined_changed,
            "per_class": {
                cls: {
                    "accuracy_recall": round(float(ref_r[i]), 4),
                    "precision": round(float(ref_p[i]), 4),
                    "recall": round(float(ref_r[i]), 4),
                    "f1": round(float(ref_f1[i]), 4),
                    "support": int(ref_s[i]),
                }
                for i, cls in enumerate(classes)
            },
            "confusion_matrix": ref_cm,
        },
        "ambiguous_metrics": {
            "total": len(amb_rows),
            "raw_ml_marked_low_conf": amb_raw_unc_ok,
            "phase1_marked_uncertain": amb_ref_unc_ok,
            "phase1_false_certain": len(amb_rows) - amb_ref_unc_ok,
            "cases": [
                {
                    "id": r["id"],
                    "raw_pred": r["raw_pred"],
                    "raw_conf": r["raw_conf"],
                    "raw_margin": r["raw_margin"],
                    "raw_low_conf": r["raw_low_conf"],
                    "refined_pred": r["refined_pred"],
                    "resolution_method": r["resolution_method"],
                    "refined_uncertain": r["refined_uncertain"],
                }
                for r in amb_rows
            ],
        },
        "new_pre_registered_ood_gates": gates,
        "cases": case_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2B-4A frozen OOD evaluation (Option 1).")
    parser.add_argument(
        "--check-equivalence",
        action="store_true",
        help="Run static AST-only equivalence check only (does NOT load data, fit, or read benchmark).",
    )
    parser.add_argument("--json", action="store_true", help="Emit full JSON output to stdout.")
    args = parser.parse_args()

    if args.check_equivalence:
        res = verify_source_equivalence()
        print(json.dumps(res, indent=2))
        return 0

    try:
        report = evaluate_frozen_ood()
    except BudgetExceeded as exc:
        print(f"STATUS: INCOMPLETE — {exc}")
        return 2

    exit_code = 0 if report["overall_new_ood_gates_pass"] else 1
    if args.json:
        print(json.dumps(report, indent=2))
        return exit_code

    rm = report["raw_ml_metrics"]
    pm = report["phase1_refined_metrics"]
    am = report["ambiguous_metrics"]
    fr = report["fit_and_resources"]
    print("=== Phase 2 Stage 2B-4A — Frozen OOD Evaluation (Option 1) ===")
    print(f"Overall NEW OOD gates: {'PASS' if report['overall_new_ood_gates_pass'] else 'FAIL'}")
    print(f"Raw ML (45 labeled)  : acc={rm['correct']}/{rm['labeled_cases']} ({rm['accuracy']:.1%}) | macro-F1={rm['macro_f1']:.4f} | LL={rm['logloss_unrounded']:.4f} | Brier={rm['brier_unrounded']:.4f}")
    print(f"Phase 1 Refined (45) : acc={pm['correct']}/{pm['labeled_cases']} ({pm['accuracy']:.1%}) | macro-F1={pm['macro_f1']:.4f} | LL/Brier=N/A (deterministic override)")
    print(f"Ambiguous (4 cases)  : raw_low_conf={am['raw_ml_marked_low_conf']}/{am['total']} | phase1_uncertain={am['phase1_marked_uncertain']}/{am['total']}")
    print(f"Latency (clean, ms)  : raw p95={fr['raw_latency_ms']['p95']:.3f} | e2e p95={fr['e2e_latency_ms']['p95']:.3f}")
    print(f"Resources            : est_joblib={fr['est_joblib_bytes']:,} B | fit_tracemalloc={fr['fit_peak_tracemalloc_mb']:.2f} MB | os_peak_rss={fr['os_peak_rss_mb']:.2f} MB")
    print(f"Disk model artifacts written: {fr['disk_model_artifacts_written']}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
