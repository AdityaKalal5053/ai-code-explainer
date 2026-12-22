# Phase 2 — Stage 2A Baseline Evaluation Report

> **Mode:** Option B (strictly read-only — zero model fitting or retraining, even in memory).  
> **Git baseline commit:** `303f997`  
> **Date:** 2026-12-21  
> **Benchmark file:** [`tests/fixtures/language_eval_benchmark.json`](../tests/fixtures/language_eval_benchmark.json) (49 cases; **0** overlaps with `data/code_dataset.csv`)  
> **Evaluation script:** [`scripts/eval_language_baseline.py`](../scripts/eval_language_baseline.py)

---

## 1. Existing Model Artifacts (Untouched)

| Artifact | Size (bytes) | SHA-256 Checksum |
| :--- | ---: | :--- |
| `models/language_classifier.joblib` | `1,863,360` | `9a1a97730a57a4b118b64b3fd4c893b88ba5d979b89c426c44a16bc8de0412d1` |
| `models/quality_estimator.joblib` | `137,097` | `468d3004f3e85fe19b4fe1ad1570d02a7f7b1383b0f28fdaf80fb83d9f0dfcc9` |
| `models/ml_metrics.json` | `5,894` | *(existing committed metadata)* |

- **Warm single-snippet CPU inference latency (49 benchmark runs):** median **`6.54 ms`**, mean **`6.78 ms`**, p95 **`8.36 ms`**.

---

## 2. Existing `models/ml_metrics.json` Baseline

- **Selected model:** `CalibratedLinearSVC` (dual `char_wb` + word TF-IDF, `sigmoid` Platt scaling `cv=3`)
- **Dataset:** `data/code_dataset.csv` (`1,200` rows, `120` unique `archetype_id`s, `12` archetypes/language, **`157` exact duplicate code strings**)
- **5-fold `StratifiedGroupKFold` CV macro-F1:** **`0.8808 ± 0.0882`** *(conservative baseline estimate)*
- **Single 4-fold hold-out (300 rows / 30 archetypes):** Accuracy **`1.0000`**, Macro-F1 **`1.0000`** *(do NOT treat as real-world generalization — only 3 archetypes per language)*

### Metrics Unavailable Under Option B (No In-Memory CV Fitting)
The existing `models/ml_metrics.json` does **not** store these out-of-fold CV values, so they are intentionally marked **unavailable** rather than fabricated or recomputed via fitting:
- Out-of-fold 5-fold CV accuracy
- Out-of-fold 5-fold CV per-language precision / recall / F1
- Out-of-fold 5-fold CV 10×10 confusion matrix
- Out-of-fold CV log-loss
- Out-of-fold CV multiclass Brier score

*(Note: `models/ml_metrics.json` only stores the single 4-fold hold-out confusion matrix and per-class report, where all 300 rows were 1.0000.)*

---

## 3. Strictly Held-Out OOD Benchmark Results (49 Cases)

- **Composition:** `45` labeled cases across all 10 canonical languages (`Python`, `JavaScript`, `TypeScript`, `Java`, `C++`, `C`, `Go`, `Rust`, `SQL`, `HTML/CSS`) + `4` genuinely ambiguous cases (`x = 1`, `result = a + b`, `a + b`, `foo()`). All 45 labeled cases are **short (`≤ 120` chars)**.
- **Exact overlap with `data/code_dataset.csv`:** **`0`**

| Metric | Raw ML (`language_classifier.joblib`) | Phase 1 Refined (`+ src/language_detection.py`) |
| :--- | :---: | :---: |
| **Accuracy (45 labeled)** | `31/45` (**`68.9%`**) | `35/45` (**`77.8%`**) |
| **Macro-F1 (45 labeled)** | **`0.7085`** | **`0.7657`** |
| **Short-snippet accuracy (`≤ 120` chars)** | `31/45` (**`68.9%`**) | `35/45` (**`77.8%`**) |
| **Log-loss (OOD, labeled)** | **`0.8117`** | *(not applicable — deterministic override)* |
| **Multiclass Brier score (OOD, labeled)** | **`0.4089`** | *(not applicable — deterministic override)* |
| **Ambiguous marked uncertain (`4` cases)** | `4/4` (`100%` `< 0.60`) | **`4/4` (`100%`)** |

### Per-Class Raw ML Metrics (OOD Benchmark)

| Language | Precision | Recall | F1 | Support |
| :--- | ---: | ---: | ---: | ---: |
| `C` | 0.500 | 1.000 | 0.667 | 4 |
| `C++` | 1.000 | 0.667 | 0.800 | 3 |
| `Go` | 1.000 | 0.667 | 0.800 | 3 |
| `HTML/CSS` | 0.375 | 1.000 | 0.545 | 3 |
| `Java` | 0.500 | 0.333 | 0.400 | 3 |
| `JavaScript` | 0.667 | 0.800 | 0.727 | 5 |
| `Python` | 1.000 | 0.429 | 0.600 | 14 |
| `Rust` | 1.000 | 0.667 | 0.800 | 3 |
| `SQL` | 0.750 | 1.000 | 0.857 | 3 |
| `TypeScript` | 0.800 | 1.000 | 0.889 | 4 |

### Key Raw ML Failure Cases Exposing Phase 2 Targets
- **Fixed by Phase 1 refinement (`raw=MISS, ref=OK`):**
  - `REP-001` (`add_numbers` + `print()`): raw `TypeScript (49.4%)` → refined `Python`
  - `PY-SHORT-003` (`print("Hello, world!")`): raw `HTML/CSS (36.9%)` → refined `Python`
  - `PY-SHORT-005` (`if/elif/else`): raw `Java (59.2%)` → refined `Python`
  - `PY-EMB-001` (`"""function foo() {}"""`): raw `JavaScript (44.0%)` → refined `Python`
- **Still missed after Phase 1 (`raw=MISS, ref=MISS` — Phase 2 ML targets):**
  - `PY-SHORT-004` (`input()` + `print(f"...")`): raw `HTML/CSS (63.8%)`
  - `PY-EMB-002` (`"""SELECT * FROM users"""`): raw `SQL (65.7%)`
  - `PY-EMB-003` (`"""<div class="card">Hi</div>"""`): raw `HTML/CSS (63.9%)`
  - `PY-STD-001` (`async def fetch_text`): raw `JavaScript (73.4%)`
  - `JS-SHORT-003` (`const double = (n) => n * 2;`): raw `C (65.8%)`
  - `JAVA-SHORT-001` (`System.out.println(...)`): raw `HTML/CSS (53.0%)`
  - `JAVA-SHORT-002` (`int square(int n) { return n * n; }`): raw `C (87.1%)`
  - `CPP-STD-001` (`template<typename T>`): raw `C (66.7%)`
  - `GO-SHORT-002` (`func add(a int, b int) int { ... }`): raw `C (61.2%)`
  - `RS-SHORT-001` (`println!("Hello, Rust!");`): raw `HTML/CSS (44.0%)`

---

## 4. Evaluation Limitations
1. **Small archetype count in existing dataset:** Only `12` distinct programs per language (`120` total) expanded into `10` variants (`157` exact duplicates), causing high 5-fold Group CV variance (`±0.0882`) and an overly optimistic single hold-out (`1.0000`).
2. **Small curated OOD benchmark:** `n = 3–5` for non-Python languages (`n = 14` for Python), so per-class OOD percentages carry high sampling uncertainty — use this benchmark as a regression/diagnostic suite alongside grouped CV in Phase 2, **never** as training data.
3. **Cross-language ambiguity outside the 10 classes:** Standalone `print("Hello, world!")` (`PY-SHORT-003`) is also valid in Swift, Ruby, Kotlin, Lua, and R.
4. **Canonical label `HTML/CSS`:** Combines HTML-only, CSS-only, and mixed snippets under one label; preserve this exact label for schema/history compatibility.
5. **Option B restriction:** Out-of-fold CV accuracy, per-class P/R/F1, confusion matrix, log-loss, and Brier score are unavailable until CV evaluation is approved in a later stage.
