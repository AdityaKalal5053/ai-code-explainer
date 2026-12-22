"""Stage 2B-2 in-memory CV ablation for the standalone language-detection dataset.

STRICT INTEGRITY GUARANTEES:
- Loads ONLY ``data/language_detection_samples.csv`` (300 archetypes).
- NEVER reads, merges, or evaluates ``data/code_dataset.csv``.
- NEVER reads, evaluates, tunes against, or modifies
  ``tests/fixtures/language_eval_benchmark.json``.
- Performs in-memory fitting ONLY — writes ZERO files, models, or pickles to disk.
- Uses ``AMBIGUITY_PROBES`` strictly as an unlabeled uncertainty diagnostic
  (never assigned a label or trained on).
"""

from __future__ import annotations

import io
import re
import sys
import time
import tracemalloc
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_language_dataset import AMBIGUITY_PROBES  # noqa: E402
from src.config import DATA_DIR, SUPPORTED_LANGUAGES  # noqa: E402
from src.language_detection import LOW_CONFIDENCE_THRESHOLD, LOW_MARGIN_THRESHOLD  # noqa: E402

DATASET_CSV = DATA_DIR / "language_detection_samples.csv"
SEEDS: tuple[int, ...] = (42, 123, 2026)
N_SPLITS = 5

# Exact existing token pattern from scripts/train_ml_models.py (kept inline so
# train_ml_models.py is never imported or touched).
BASE_TOKEN_PATTERN = (
    r"[A-Za-z_][A-Za-z0-9_]*|==|!=|<=|>=|=>|->|::|:=|//|#include|</[A-Za-z]+"
    r"|<[A-Za-z]+|@keyframes|@media|--[a-z-]+|\bstd::|\bprintf\b|\bmalloc\b"
    r"|\bexport\b|\binterface\b|\breadonly\b"
)

# Compact regex syntax indicators (structural/keyword cues only — no arbitrary identifiers)
SYNTAX_PATTERNS: tuple[tuple[str, str], ...] = (
    # Python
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
    # JavaScript / TypeScript shared
    ("js_function", r"\bfunction\s+[A-Za-z_]\w*\s*\("),
    ("js_arrow", r"=>"),
    ("js_console", r"\bconsole\.(?:log|error|warn)\s*\("),
    ("js_const_let_var", r"\b(?:const|let|var)\b"),
    ("js_async_await", r"\b(?:async|await)\b"),
    ("js_template_lit", r"`[^`]*\$\{"),
    ("js_require_export", r"\b(?:require\s*\(|module\.exports)\b"),
    # TypeScript-specific
    ("ts_type_annot", r":\s*(?:number|string|boolean|unknown|any|void|never)\b"),
    ("ts_interface", r"(?m)^\s*(?:export\s+)?interface\s+[A-Z]\w*"),
    ("ts_type_alias", r"(?m)^\s*(?:export\s+)?type\s+[A-Z]\w*\s*="),
    ("ts_enum", r"(?m)^\s*(?:export\s+)?enum\s+[A-Z]\w*"),
    ("ts_readonly", r"\breadonly\b"),
    ("ts_generic_arr", r"\b(?:Array|ReadonlyArray|Record|Partial|Pick|Promise)<"),
    # Java
    ("java_public_class", r"\b(?:public|private|protected)\s+(?:class|interface|record|enum)\b"),
    ("java_sysout", r"System\.out\.print"),
    ("java_import", r"(?m)^\s*import\s+java\."),
    ("java_typed_decl", r"\b(?:String|Integer|Boolean|List|Map|Optional|Scanner|StringBuilder)\b"),
    ("java_override", r"@Override\b"),
    ("java_new", r"\bnew\s+[A-Z]\w*(?:<[^>]*>)?\s*\("),
    # C / C++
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
    # Go
    ("go_package", r"(?m)^\s*package\s+[a-z_]\w*"),
    ("go_func", r"(?m)^\s*func\s+(?:\([^)]*\)\s*)?[A-Za-z_]\w*\s*\("),
    ("go_walrus", r":="),
    ("go_fmt", r"\bfmt\.(?:Print|Printf|Println|Errorf|Sprintf)\s*\("),
    ("go_err_nil", r"\bif\s+err\s*!=\s*nil\b"),
    ("go_make_chan_defer", r"\b(?:make\s*\(|defer\s+|chan\s+)"),
    ("go_range_slice", r"\[\](?:int|byte|string|float64)\b"),
    # Rust
    ("rs_fn", r"\b(?:pub\s+)?fn\s+[a-z_]\w*\s*(?:<[^>]*>)?\s*\("),
    ("rs_macro", r"\b(?:println|eprintln|format|vec|assert_eq)!\s*\("),
    ("rs_let_mut", r"\blet\s+mut\b"),
    ("rs_impl_trait", r"(?m)^\s*(?:impl|trait|mod)\s+"),
    ("rs_option_result", r"\b(?:Option|Result|Some|None|Ok|Err|Vec|String|HashMap|BTreeMap)\b"),
    ("rs_derive_attr", r"#\[(?:derive|cfg|test)\b"),
    ("rs_qmark_stmt", r"\?\s*;"),
    # SQL (case-insensitive)
    ("sql_select_from", r"(?is)\bselect\b.+\bfrom\b"),
    ("sql_dml", r"(?i)\b(?:insert\s+into|update\s+\w+\s+set|delete\s+from|truncate\s+table|drop\s+table|create\s+(?:table|view|index)|alter\s+table)\b"),
    ("sql_clauses", r"(?i)\b(?:where|group\s+by|order\s+by|having|inner\s+join|left\s+join|on\s+conflict|over\s*\()\b"),
    # HTML / CSS
    ("web_html_tag", r"</?(?:html|head|body|div|span|section|article|main|aside|header|footer|nav|form|fieldset|legend|input|button|label|select|option|table|thead|tbody|tr|th|td|ul|li|h[1-6]|p|a|img|figure|figcaption|details|summary|style|small|strong|time)\b"),
    ("web_css_prop", r"(?i)(?:display|padding|margin|background|color|font-size|border-radius|grid-template|z-index|position|text-decoration|min-height|max-width|animation|opacity|transform)\s*:"),
    ("web_css_at", r"@(?:media|keyframes)\b|:root\b|:hover\b|:focus\b"),
)


class RegexSyntaxFeatures(BaseEstimator, TransformerMixin):
    """Lightweight binary/log-count regex syntax indicator transformer."""

    def __init__(self) -> None:
        self._compiled: list[tuple[str, re.Pattern[str]]] = [
            (name, re.compile(pat)) for name, pat in SYNTAX_PATTERNS
        ]

    def fit(self, X: Any, y: Any = None) -> RegexSyntaxFeatures:
        return self

    def transform(self, X: Any) -> np.ndarray:
        mat = np.zeros((len(X), len(self._compiled)), dtype=np.float32)
        for row_idx, raw in enumerate(X):
            text = str(raw)
            for col_idx, (_, pat) in enumerate(self._compiled):
                hits = len(pat.findall(text))
                if hits:
                    mat[row_idx, col_idx] = float(np.log1p(hits))
        return mat

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array([name for name, _ in self._compiled])


def build_features(name: str) -> BaseEstimator:
    char_wb = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=2,
        max_features=12000,
        sublinear_tf=True,
    )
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
    syntax = RegexSyntaxFeatures()

    if name == "F0_baseline_tfidf":
        return FeatureUnion([("char_ngrams", char_wb), ("token_ngrams", word_cs)])
    if name == "F1_char_only":
        return char_wb
    if name == "F2_word_only":
        return word_cs
    if name == "F3_tfidf_plus_word_ci":
        return FeatureUnion(
            [("char_ngrams", char_wb), ("token_cs", word_cs), ("token_ci", word_ci)]
        )
    if name == "F4_syntax_only":
        return syntax
    if name == "F5_tfidf_plus_syntax":
        return FeatureUnion(
            [
                ("char_ngrams", char_wb),
                ("token_cs", word_cs),
                ("token_ci", word_ci),
                ("syntax", syntax),
            ]
        )
    if name == "F6_charplain_wordci_syntax":
        return FeatureUnion(
            [
                ("char_plain", char_plain),
                ("token_cs", word_cs),
                ("token_ci", word_ci),
                ("syntax", syntax),
            ]
        )
    raise ValueError(f"Unknown feature set: {name}")


def build_classifier(name: str, seed: int) -> BaseEstimator:
    if name == "CalibratedLinearSVC":
        return CalibratedClassifierCV(
            LinearSVC(C=2.0, random_state=seed),
            cv=3,
            method="sigmoid",
        )
    if name == "LogisticRegression_C8":
        return LogisticRegression(max_iter=2500, C=8.0, random_state=seed)
    if name == "LogisticRegression_C3":
        return LogisticRegression(max_iter=2500, C=3.0, random_state=seed)
    raise ValueError(f"Unknown classifier: {name}")


def evaluate_config(
    df: pd.DataFrame,
    feat_name: str,
    clf_name: str,
    classes: list[str],
) -> dict[str, Any]:
    X = df["code"].astype(str).values
    y = df["language"].astype(str).values
    groups = df["archetype_id"].astype(str).values
    tiers = df["length_tier"].astype(str).values
    class_to_idx = {c: i for i, c in enumerate(classes)}

    fold_macro_f1: list[float] = []
    fold_acc: list[float] = []
    fold_logloss: list[float] = []
    fold_brier: list[float] = []
    fold_short_acc: list[float] = []
    fold_micro_acc: list[float] = []
    latencies_ms: list[float] = []
    convergence_warnings = 0
    invalid_probs = 0

    all_true: list[str] = []
    all_pred: list[str] = []

    for seed in SEEDS:
        sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for train_idx, val_idx in sgkf.split(X, y, groups):
            # Strict leak-free check: no archetype overlap between train and val
            assert set(groups[train_idx]).isdisjoint(set(groups[val_idx]))

            pipe = Pipeline(
                [("features", build_features(feat_name)), ("clf", build_classifier(clf_name, seed))]
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                pipe.fit(X[train_idx], y[train_idx])
                convergence_warnings += sum(
                    1 for w in caught if issubclass(w.category, ConvergenceWarning)
                )

            t0 = time.perf_counter()
            probs = pipe.predict_proba(X[val_idx])
            latencies_ms.append(((time.perf_counter() - t0) * 1000.0) / max(1, len(val_idx)))

            if (
                not np.all(np.isfinite(probs))
                or np.any(probs < -1e-6)
                or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3)
            ):
                invalid_probs += 1

            pipe_classes = list(pipe.classes_)
            aligned = np.zeros((len(val_idx), len(classes)), dtype=np.float64)
            for src_col, cls in enumerate(pipe_classes):
                aligned[:, class_to_idx[str(cls)]] = probs[:, src_col]

            pred_idx = np.argmax(aligned, axis=1)
            y_pred = [classes[int(i)] for i in pred_idx]
            y_val = y[val_idx]
            t_val = tiers[val_idx]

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

    p_cls, r_cls, f_cls, s_cls = precision_recall_fscore_support(
        all_true, all_pred, labels=classes, zero_division=0
    )
    per_class = {
        cls: {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1": round(float(f_cls[i]), 4),
            "support_3seeds": int(s_cls[i]),
        }
        for i, cls in enumerate(classes)
    }
    cm = confusion_matrix(all_true, all_pred, labels=classes).tolist()

    return {
        "features": feat_name,
        "classifier": clf_name,
        "folds": len(fold_macro_f1),
        "cv_macro_f1_mean": round(float(np.mean(fold_macro_f1)), 4),
        "cv_macro_f1_std": round(float(np.std(fold_macro_f1)), 4),
        "cv_acc_mean": round(float(np.mean(fold_acc)), 4),
        "cv_acc_std": round(float(np.std(fold_acc)), 4),
        "micro_short_acc_mean": round(float(np.mean(fold_short_acc)), 4),
        "micro_only_acc_mean": round(float(np.mean(fold_micro_acc)), 4),
        "cv_logloss_mean": round(float(np.mean(fold_logloss)), 4),
        "cv_logloss_std": round(float(np.std(fold_logloss)), 4),
        "cv_brier_mean": round(float(np.mean(fold_brier)), 4),
        "cv_brier_std": round(float(np.std(fold_brier)), 4),
        "per_class_min_precision": round(float(np.min(p_cls)), 4),
        "per_class_min_recall": round(float(np.min(r_cls)), 4),
        "latency_per_item_ms_mean": round(float(np.mean(latencies_ms)), 3),
        "convergence_warnings": convergence_warnings,
        "invalid_probs": invalid_probs,
        "per_class": per_class,
        "confusion_matrix_3seeds": cm,
    }


def diagnose_in_memory_fit(
    df: pd.DataFrame,
    feat_name: str,
    clf_name: str,
) -> dict[str, Any]:
    """Fit transiently in memory (NO disk writes) to measure size estimate, latency, RAM, and ambiguity probes."""
    X = df["code"].astype(str).values
    y = df["language"].astype(str).values

    tracemalloc.start()
    t_fit = time.perf_counter()
    pipe = Pipeline([("features", build_features(feat_name)), ("clf", build_classifier(clf_name, 42))])
    pipe.fit(X, y)
    fit_sec = time.perf_counter() - t_fit
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # In-memory size estimate (BytesIO only — nothing written to disk)
    buf = io.BytesIO()
    joblib.dump(pipe, buf, compress=3)
    size_bytes = buf.tell()
    buf.close()

    # Warm single-snippet CPU latency
    _ = pipe.predict_proba(["def warmup(): return 1"])
    lats: list[float] = []
    for text in AMBIGUITY_PROBES:
        t0 = time.perf_counter()
        _ = pipe.predict_proba([text])
        lats.append((time.perf_counter() - t0) * 1000.0)

    # Unlabeled ambiguity probe uncertainty diagnostic
    probe_probs = pipe.predict_proba(list(AMBIGUITY_PROBES))
    probe_confs: list[float] = []
    probe_margins: list[float] = []
    uncertain_count = 0
    probe_rows: list[dict[str, Any]] = []
    classes = list(pipe.classes_)
    for text, row in zip(AMBIGUITY_PROBES, probe_probs, strict=True):
        order = np.argsort(row)[::-1]
        top1 = float(row[order[0]])
        top2 = float(row[order[1]])
        margin = max(0.0, top1 - top2)
        is_unc = (top1 < LOW_CONFIDENCE_THRESHOLD) or (margin < LOW_MARGIN_THRESHOLD)
        probe_confs.append(top1)
        probe_margins.append(margin)
        if is_unc:
            uncertain_count += 1
        probe_rows.append(
            {
                "probe": text,
                "top_pred": str(classes[int(order[0])]),
                "top1_prob": round(top1, 4),
                "margin": round(margin, 4),
                "uncertain": is_unc,
            }
        )

    return {
        "features": feat_name,
        "classifier": clf_name,
        "fit_seconds": round(fit_sec, 3),
        "peak_python_ram_mb": round(peak_bytes / (1024 * 1024), 2),
        "in_memory_joblib_bytes": size_bytes,
        "single_latency_ms_median": round(float(np.median(lats)), 2),
        "single_latency_ms_p95": round(float(np.percentile(lats, 95)), 2),
        "ambiguity_uncertain_count": uncertain_count,
        "ambiguity_total": len(AMBIGUITY_PROBES),
        "ambiguity_conf_min": round(float(np.min(probe_confs)), 4),
        "ambiguity_conf_mean": round(float(np.mean(probe_confs)), 4),
        "ambiguity_conf_max": round(float(np.max(probe_confs)), 4),
        "ambiguity_margin_min": round(float(np.min(probe_margins)), 4),
        "ambiguity_margin_mean": round(float(np.mean(probe_margins)), 4),
        "ambiguity_margin_max": round(float(np.max(probe_margins)), 4),
        "probes": probe_rows,
    }


def main() -> int:
    df = pd.read_csv(DATASET_CSV)
    classes = list(SUPPORTED_LANGUAGES)
    assert set(df["language"].unique()) == set(classes)
    assert len(df) == 300
    assert df["archetype_id"].nunique() == 300

    feature_sets = [
        "F0_baseline_tfidf",
        "F1_char_only",
        "F2_word_only",
        "F3_tfidf_plus_word_ci",
        "F4_syntax_only",
        "F5_tfidf_plus_syntax",
        "F6_charplain_wordci_syntax",
    ]
    classifiers = [
        "CalibratedLinearSVC",
        "LogisticRegression_C8",
        "LogisticRegression_C3",
    ]

    t_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    for feat in feature_sets:
        for clf in classifiers:
            res = evaluate_config(df, feat, clf, classes)
            results.append(res)

    results_sorted = sorted(
        results,
        key=lambda r: (r["cv_macro_f1_mean"], -r["cv_logloss_mean"]),
        reverse=True,
    )

    print("=== Stage 2B-2 In-Memory 3x5-Fold StratifiedGroupKFold Ablation ===")
    print(f"Dataset: {DATASET_CSV.name} ({len(df)} rows, {df['archetype_id'].nunique()} archetypes, 10 classes)")
    print(f"Seeds: {SEEDS} | Folds per seed: {N_SPLITS} | Total folds per config: {len(SEEDS) * N_SPLITS}")
    print(f"Elapsed: {time.perf_counter() - t_start:.2f}s | Disk artifacts written: 0")
    print()
    print(
        f"{'Features':<27} {'Classifier':<22} {'Macro-F1 (std)':<17} "
        f"{'Short':<7} {'Micro':<7} {'LogLoss':<8} {'Brier':<7} {'MinP/MinR':<12} {'Conv/Inv'}"
    )
    for r in results_sorted:
        print(
            f"{r['features']:<27} {r['classifier']:<22} "
            f"{r['cv_macro_f1_mean']:.4f} ({r['cv_macro_f1_std']:.4f})  "
            f"{r['micro_short_acc_mean']:.3f}   {r['micro_only_acc_mean']:.3f}   "
            f"{r['cv_logloss_mean']:.4f}   {r['cv_brier_mean']:.4f}  "
            f"{r['per_class_min_precision']:.2f}/{r['per_class_min_recall']:.2f}    "
            f"{r['convergence_warnings']}/{r['invalid_probs']}"
        )

    # Pick top overall and top of each model family for deep diagnostics
    best_svc = next(r for r in results_sorted if r["classifier"] == "CalibratedLinearSVC")
    best_lr = next(r for r in results_sorted if r["classifier"].startswith("LogisticRegression"))
    top_pick = results_sorted[0]

    print("\n=== Detailed Diagnostics (In-Memory Only, Zero Disk Writes) ===")
    diag_targets = [
        ("F0_baseline_tfidf", "CalibratedLinearSVC"),
        (best_svc["features"], best_svc["classifier"]),
        (best_lr["features"], best_lr["classifier"]),
    ]
    seen_targets: set[tuple[str, str]] = set()
    for feat, clf in diag_targets:
        if (feat, clf) in seen_targets:
            continue
        seen_targets.add((feat, clf))
        d = diagnose_in_memory_fit(df, feat, clf)
        print(
            f"\n[{feat} + {clf}] fit={d['fit_seconds']:.3f}s | "
            f"peak_ram={d['peak_python_ram_mb']:.2f} MB | "
            f"est_joblib={d['in_memory_joblib_bytes']:,} B | "
            f"lat_med={d['single_latency_ms_median']:.2f} ms (p95={d['single_latency_ms_p95']:.2f} ms)"
        )
        print(
            f"  Ambiguity probes uncertain: {d['ambiguity_uncertain_count']}/{d['ambiguity_total']} | "
            f"conf=[{d['ambiguity_conf_min']:.3f}, mean {d['ambiguity_conf_mean']:.3f}, {d['ambiguity_conf_max']:.3f}] | "
            f"margin=[{d['ambiguity_margin_min']:.3f}, mean {d['ambiguity_margin_mean']:.3f}, {d['ambiguity_margin_max']:.3f}]"
        )
        for p in d["probes"]:
            print(
                f"    {p['probe']:<20} -> {p['top_pred']:<10} p={p['top1_prob']:.3f} m={p['margin']:.3f} unc={p['uncertain']}"
            )

    print(f"\n=== Top Candidate Per-Class Metrics (3 seeds aggregated = 90/class): {top_pick['features']} + {top_pick['classifier']} ===")
    for cls, st in top_pick["per_class"].items():
        print(f"  {cls:<11} P={st['precision']:.3f}  R={st['recall']:.3f}  F1={st['f1']:.3f}  n={st['support_3seeds']}")

    print("\n=== Top Candidate Confusion Matrix (rows=actual, cols=predicted) ===")
    short_hdr = [c[:4] for c in classes]
    print("           " + " ".join(f"{h:>5}" for h in short_hdr))
    for i, cls in enumerate(classes):
        row = top_pick["confusion_matrix_3seeds"][i]
        print(f"  {cls:<9}" + " ".join(f"{v:>5}" for v in row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
