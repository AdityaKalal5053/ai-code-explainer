# Phase 2 — Stage 2B-2 In-Memory CV Ablation Report

> **Mode:** Strictly in-memory CV ablation (`scripts/compare_language_models.py`).  
> **Disk model artifacts written:** **`0`** (no `.joblib`/`.pkl` saved; existing `models/language_classifier.joblib`, `models/quality_estimator.joblib`, and `models/ml_metrics.json` untouched).  
> **Frozen OOD benchmark (`tests/fixtures/language_eval_benchmark.json`):** **NEVER** read, evaluated, tuned against, or modified.  
> **Legacy dataset (`data/code_dataset.csv`):** **NEVER** read or merged.  
> **Git baseline commit:** `303f997`

---

## 1. Dataset & Methodology

- **Dataset:** `data/language_detection_samples.csv` — `300` standalone, deduplicated archetypes (`30` per canonical label across all 10 classes: `10 micro`, `12 short`, `8 intermediate`; `0` exact duplicates; `158/300` rows with cross-language collision identifiers).
- **Splitting:** **3×5-fold `StratifiedGroupKFold`** (`seeds = 42, 123, 2026`, `15` folds per configuration), grouped strictly by `archetype_id` (asserted disjoint train/val sets inside every fold).
- **Leakage prevention:** All TF-IDF vectorizers, regex transformers, and classifiers are fit strictly inside each fold's training split via `sklearn.pipeline.Pipeline`.
- **Feature sets compared:**
  - `F0_baseline_tfidf`: existing `char_wb (2,5)` + case-sensitive `token_ngrams (1,2)`
  - `F1_char_only`: `char_wb (2,5)` only
  - `F2_word_only`: case-sensitive `token_ngrams (1,2)` only
  - `F3_tfidf_plus_word_ci`: `F0` + case-insensitive `token_ngrams (1,2)`
  - `F4_syntax_only`: compact regex syntax-indicator features (`~58` structural/keyword/operator patterns, zero arbitrary identifiers)
  - `F5_tfidf_plus_syntax`: `F3` + `F4`
  - `F6_charplain_wordci_syntax`: plain `char (2,4)` (no `char_wb` boundary-space padding) + case-sensitive `token_ngrams` + case-insensitive `token_ngrams` + `F4`
- **Classifiers compared:** `CalibratedLinearSVC(C=2.0, cv=3, method="sigmoid")`, `LogisticRegression(C=8.0, max_iter=2500)`, `LogisticRegression(C=3.0, max_iter=2500)`.
- **Total elapsed runtime:** **`78.45 s`** on CPU-only laptop (Intel Core i5-10210U, 16 GB RAM).
- **Minor stderr warning note:** `sklearn.metrics.log_loss` emitted `UserWarning: The y_prob values do not sum to one` on folds where floating-point rounding left row sums marginally off exact `1.0`; every single config passed our explicit `isfinite`, non-negative, and `allclose(sum=1.0, atol=1e-3)` check (**`0` convergence warnings, `0` invalid probabilities** across all 21 configs).

---

## 2. Full 3×5-Fold CV Ablation Results (21 Configurations, Sorted by Macro-F1)

| Features | Classifier | Macro-F1 (std) | Short (`micro+short`) | Micro (`≤40ch`) | Log-Loss | Brier | MinP / MinR | Conv / Inv |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`F6_charplain_wordci_syntax`** | **`CalibratedLinearSVC`** | **`0.8621 (0.0510)`** | `0.831` | `0.767` | `0.5986` | `0.2461` | **`0.68 / 0.77`** | `0 / 0` |
| `F4_syntax_only` | `LogisticRegression_C3` | `0.8609 (0.0410)` | `0.835` | `0.802` | `0.6245` | `0.2552` | `0.65 / 0.71` | `0 / 0` |
| `F5_tfidf_plus_syntax` | `CalibratedLinearSVC` | `0.8605 (0.0532)` | `0.829` | `0.767` | `0.5996` | `0.2466` | `0.68 / 0.77` | `0 / 0` |
| `F4_syntax_only` | `CalibratedLinearSVC` | `0.8583 (0.0450)` | `0.831` | `0.800` | `0.6544` | `0.2556` | `0.61 / 0.71` | `0 / 0` |
| `F6_charplain_wordci_syntax` | `LogisticRegression_C8` | `0.8565 (0.0486)` | `0.823` | `0.771` | **`0.5379`** | **`0.2307`** | `0.65 / 0.77` | `0 / 0` |
| `F6_charplain_wordci_syntax` | `LogisticRegression_C3` | `0.8559 (0.0471)` | `0.821` | `0.768` | `0.6115` | `0.2570` | `0.64 / 0.77` | `0 / 0` |
| `F4_syntax_only` | `LogisticRegression_C8` | `0.8554 (0.0455)` | `0.826` | `0.790` | `0.5241` | `0.2150` | `0.63 / 0.71` | `0 / 0` |
| `F5_tfidf_plus_syntax` | `LogisticRegression_C8` | `0.8540 (0.0477)` | `0.820` | `0.768` | `0.5338` | `0.2295` | `0.64 / 0.76` | `0 / 0` |
| `F5_tfidf_plus_syntax` | `LogisticRegression_C3` | `0.8516 (0.0494)` | `0.817` | `0.768` | `0.6059` | `0.2549` | `0.64 / 0.76` | `0 / 0` |
| `F1_char_only` | `CalibratedLinearSVC` | `0.8097 (0.0501)` | `0.772` | `0.716` | `0.7464` | `0.3207` | `0.68 / 0.68` | `0 / 0` |
| `F1_char_only` | `LogisticRegression_C8` | `0.8069 (0.0539)` | `0.772` | `0.715` | `0.9797` | `0.4171` | `0.69 / 0.64` | `0 / 0` |
| `F0_baseline_tfidf` | `CalibratedLinearSVC` | `0.8030 (0.0446)` | `0.758` | `0.693` | `0.7634` | `0.3236` | `0.68 / 0.71` | `0 / 0` |
| `F1_char_only` | `LogisticRegression_C3` | `0.8012 (0.0547)` | `0.768` | `0.715` | `1.2034` | `0.5178` | `0.68 / 0.62` | `0 / 0` |
| `F0_baseline_tfidf` | `LogisticRegression_C3` | `0.8008 (0.0503)` | `0.753` | `0.690` | `0.9835` | `0.4143` | `0.67 / 0.69` | `0 / 0` |
| `F0_baseline_tfidf` | `LogisticRegression_C8` | `0.8001 (0.0489)` | `0.752` | `0.685` | `0.8385` | `0.3531` | `0.67 / 0.69` | `0 / 0` |
| `F3_tfidf_plus_word_ci` | `CalibratedLinearSVC` | `0.7986 (0.0385)` | `0.754` | `0.669` | `0.8041` | `0.3410` | `0.67 / 0.70` | `0 / 0` |
| `F3_tfidf_plus_word_ci` | `LogisticRegression_C8` | `0.7897 (0.0499)` | `0.739` | `0.657` | `0.8142` | `0.3443` | `0.62 / 0.68` | `0 / 0` |
| `F3_tfidf_plus_word_ci` | `LogisticRegression_C3` | `0.7836 (0.0523)` | `0.736` | `0.660` | `0.9251` | `0.3889` | `0.62 / 0.64` | `0 / 0` |
| `F2_word_only` | `LogisticRegression_C3` | `0.7584 (0.0401)` | `0.704` | `0.610` | `1.1471` | `0.4804` | `0.59 / 0.63` | `0 / 0` |
| `F2_word_only` | `CalibratedLinearSVC` | `0.7500 (0.0459)` | `0.692` | `0.593` | `0.9537` | `0.3995` | `0.56 / 0.63` | `0 / 0` |
| `F2_word_only` | `LogisticRegression_C8` | `0.7419 (0.0435)` | `0.685` | `0.584` | `0.9842` | `0.4098` | `0.56 / 0.60` | `0 / 0` |

### Key Ablation Takeaways
- **Syntax features drive the biggest gain:** Adding `F4` regex syntax indicators lifts `CalibratedLinearSVC` macro-F1 from **`0.8030` (`F0`) → `0.8605` (`F5`) → `0.8621` (`F6`)** (+`0.0591`), short-tier accuracy **`0.758 → 0.831`** (+`7.3` pts), micro accuracy **`0.693 → 0.767`** (+`7.4` pts), log-loss **`0.7634 → 0.5986`** (−`0.1648`), and Brier **`0.3236 → 0.2461`** (−`0.0775`).
- **Word-only (`F2`) is weakest (`0.74–0.76`)** because micro/short snippets often lack repeated keywords across small 240-row training folds.
- **Case-insensitive TF-IDF alone (`F3`) slightly hurt** vs. `F0` (`0.7986` vs. `0.8030`) without syntax indicators, because lowercasing conflated identifiers/types (`String` vs `string`).
- **Calibration trade-off (`LogisticRegression_C8` vs. `CalibratedLinearSVC`):** On `F6`, `LogisticRegression_C8` achieved substantially better **log-loss (`0.5379` vs. `0.5986`)** and **Brier (`0.2307` vs. `0.2461`)** with nearly identical macro-F1 (`0.8565` vs. `0.8621`).
- **`F4_syntax_only` caveat:** Strong macro-F1 (`0.8609`) and tiny size (`5.2 KB`), **but** has zero lexical fallback when no regex matches (all 10 ambiguity probes collapsed to an identical `Python` prior of `p=0.161`).

---

## 3. Top Candidate Per-Class Metrics & Confusion Matrix (`F6_charplain_wordci_syntax + CalibratedLinearSVC`, 3 seeds = 90/class)

| Language | Precision | Recall | F1 | Support (3 seeds) |
| :--- | ---: | ---: | ---: | ---: |
| `Python` | 0.821 | 0.767 | 0.793 | 90 |
| `JavaScript` | 0.752 | 0.878 | 0.810 | 90 |
| `TypeScript` | 0.962 | 0.844 | 0.899 | 90 |
| `Java` | 0.900 | 0.900 | 0.900 | 90 |
| `C++` | 0.923 | 0.800 | 0.857 | 90 |
| `C` | **0.682** | 0.833 | 0.750 | 90 |
| `Go` | 0.889 | 0.800 | 0.842 | 90 |
| `Rust` | 0.869 | 0.811 | 0.839 | 90 |
| `SQL` | 0.938 | 1.000 | 0.968 | 90 |
| `HTML/CSS` | 0.957 | 0.989 | 0.973 | 90 |

```text
Rows = actual, Cols = predicted:
            Pyth  Java  Type  Java   C++     C    Go  Rust   SQL  HTML
  Python      69     3     0     0     2     3     4     1     5     3
  JavaScript    0    79     0     4     0     3     0     3     0     1
  TypeScript    0     8    76     2     0     3     0     1     0     0
  Java         0     4     0    81     0     2     1     2     0     0
  C++          5     1     0     0    72    10     1     1     0     0
  C            2     3     3     0     1    75     3     3     0     0
  Go           5     1     0     0     0    11    72     0     1     0
  Rust         3     5     0     3     3     3     0    73     0     0
  SQL          0     0     0     0     0     0     0     0    90     0
  HTML/CSS     0     1     0     0     0     0     0     0     0    89
```

**Primary error patterns:**
1. `C++` (`10`) and `Go` (`11`) micro/short snippets without `std::` / `package` fall into `C`, depressing `C` precision (`0.682`).
2. `TypeScript` (`8`) micro snippets without strong type cues fall into `JavaScript`.
3. `Python` (`5` SQL, `4` Go, `3` JS, `3` C, `3` HTML/CSS) — embedded-string Python snippets and terse micro idioms (`def`/`print` absent in a few short cases) remain the hardest recall slice (`0.767`).

---

## 4. Ambiguity Probe Diagnostic (Unlabeled, 10 Probes, Threshold `<0.60` or margin `<0.15`)

| Configuration | Uncertain | Top-1 Prob Range (mean) | Margin Range (mean) |
| :--- | :---: | :---: | :---: |
| `F0_baseline_tfidf + CalibratedLinearSVC` | **`10/10`** | `[0.245, 0.521]` (mean `0.345`) | `[0.019, 0.393]` (mean `0.155`) |
| `F6_charplain_wordci_syntax + CalibratedLinearSVC` | **`10/10`** | `[0.223, 0.496]` (mean `0.299`) | `[0.026, 0.372]` (mean `0.112`) |
| `F4_syntax_only + LogisticRegression_C3` | **`10/10`** | `[0.161, 0.161]` (mean `0.161`) | `[0.012, 0.012]` (mean `0.012`) |

---

## 5. Runtime, Peak Memory & Estimated Artifact Size (In-Memory `BytesIO` Only)

| Configuration | Fit Time | Peak Python RAM | Est. `joblib` (`compress=3`) | Latency Median / p95 |
| :--- | ---: | ---: | ---: | ---: |
| `F0_baseline_tfidf + CalibratedLinearSVC` | `0.741 s` | `5.38 MB` | `1,131,575 B` (`1.08 MB`) | `7.57 ms` / `9.72 ms` |
| `F6_charplain_wordci_syntax + CalibratedLinearSVC` | `0.877 s` | `4.73 MB` | `1,220,364 B` (`1.16 MB`) | `8.88 ms` / `9.76 ms` |
| `F4_syntax_only + LogisticRegression_C3` | `0.198 s` | `0.30 MB` | `5,177 B` (`5 KB`) | `0.28 ms` / `0.32 ms` |

---

## 6. Acceptance-Gate Comparison & Status

| Gate | Target | Stage 2B-2 Result (`F6 + CalibratedLinearSVC`) | Status |
| :--- | :---: | :---: | :---: |
| 5-fold Group CV macro-F1 (mean) | `≥ 0.92` | **`0.8621`** *(on harder 300-row micro/short set)* | **NOT MET** |
| 5-fold Group CV macro-F1 (std) | `≤ 0.05` | **`0.0510`** *(marginally above `0.05`)* | **NOT MET** |
| Per-language CV precision & recall | `≥ 0.85` all classes | Min P **`0.682`** (`C`), Min R **`0.767`** (`Python`) | **NOT MET** |
| CV log-loss / Brier vs `F0` | Lower than `F0` | `0.5986` vs `0.7634` / `0.2461` vs `0.3236` (`LR_C8`: `0.5379` / `0.2307`) | **MET** |
| Unlabeled ambiguity uncertainty | High rate | **`10/10` (`100%`)** | **MET** |
| Est. artifact size (`compress=3`) | `≤ 5 MB` | **`1.16 MB`** (in-memory estimate) | **MET** |
| Warm CPU latency (p95) | `≤ 20 ms` | **`9.76 ms`** | **MET** |
| Frozen OOD raw ML acc / macro-F1 / log-loss / Brier | `≥85%` / `≥0.85` / `<0.60` / `<0.28` | *Not evaluated (frozen benchmark untouched)* | **PENDING** |
| Frozen OOD Phase 1 refined acc & ambiguous `4/4` | `≥90%` & `4/4` | *Not evaluated (frozen benchmark untouched)* | **PENDING** |
| `quality_estimator.joblib` SHA-256 unchanged | Identical | Untouched | **PENDING** *(final check at 2B-3)* |

---

## 7. Best Candidate & Recommendation

- **Best feature direction from Stage 2B-2:** **`F6_charplain_wordci_syntax`** (plain `char (2,4)` + case-sensitive & case-insensitive tokens + compact regex syntax features), paired with either `CalibratedLinearSVC` (top macro-F1 **`0.8621`**) or `LogisticRegression_C8` (superior probability calibration: log-loss **`0.5379`**, Brier **`0.2307`**).
- **Do NOT promote directly to `models/language_classifier.joblib` yet.** Because the standalone 300-row dataset alone (`240` train rows per fold = only `24` archetypes/class) did **not** meet the `≥ 0.92` CV macro-F1 and `≥ 0.85` per-class gates (particularly `C` precision `0.682` and `Python` recall `0.767`), a separately approved next step should evaluate:
  1. Combining `data/language_detection_samples.csv` with the **deduplicated, non-boilerplate base archetypes** from `data/code_dataset.csv` (`+120` clean archetypes, **zero** `legacy_wrapper` / `staging_events` boilerplate — still keeping `code_dataset.csv` and `quality_estimator.joblib` untouched!).
  2. Tightening syntax patterns for `C` vs. `C++`/`Go` micro snippets and adding `LogisticRegression` vs. `CalibratedLinearSVC` calibration comparison on that combined corpus.
  3. Only after CV gates pass, running the **single final evaluation** against the frozen `tests/fixtures/language_eval_benchmark.json` prior to any artifact promotion.

---

## 8. Limitations
- Small curated dataset (`30` archetypes per class, `24` per training fold) — do **not** claim broad production generalization beyond these styles.
- Only `data/language_detection_samples.csv` was used in Stage 2B-2 (per scope); adding longer realistic snippets from the 120 clean legacy archetypes was intentionally deferred.
- `RegexSyntaxFeatures` is a custom scikit-learn transformer (`scripts/compare_language_models.py`); if promoted in Stage 2B-3, that class must live in an importable `src/` module so `joblib.load()` works cleanly on Streamlit Community Cloud!
- No dedicated unit test file was created for `compare_language_models.py` (only 2 new files were approved in Stage 2B-2).
