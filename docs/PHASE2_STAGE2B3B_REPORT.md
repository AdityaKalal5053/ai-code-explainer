# Phase 2 — Stage 2B-3B In-Memory Experiment Report

> **EXECUTION STATUS: `COMPLETE` (both tracks executed in separate invocations; zero skipped folds or configs).**  
> **PROMOTION STATUS: `NOT PROMOTED` — All Track B CV, calibration, slice, ambiguity, size, memory, and clean un-traced latency gates `PASS`; Track A standalone `new_300` missed `≥ 0.90` F1 / `≥ 0.80` MinP; frozen 49-case OOD benchmark remains `PENDING`.**  
> **Script:** [`scripts/compare_language_models_v2.py`](../scripts/compare_language_models_v2.py)  
> **Disk model artifacts written:** **`0`**  
> **Frozen 49-case OOD benchmark (`tests/fixtures/language_eval_benchmark.json`):** **NEVER** opened, read, hashed, `stat`'ed, evaluated, tuned against, or modified.  
> **Git baseline commit:** `303f997`

---

## 1. Execution Provenance (Separate Invocations)

| Phase | Invocation & Provenance | Status | Runtime / Budget | Memory |
| :--- | :--- | :---: | :---: | :--- |
| AST masking negative & positive controls | Run inside both invocations | **PASS** | — | **`9/9`** non-Python / ambiguous snippets **unmasked**; positive Python embedded-SQL control masked `SELECT` while keeping `def q():`. |
| **Track A** (`new_300`, `15` configs × `15` folds = `225` fits) | **Earlier invocation** (before `--track b` flag; global `tracemalloc` active) | **COMPLETE** | Prior combined run hit `301.3 s` *after* completing Track A | Global `tracemalloc` never exceeded `256 MB` ceiling during Track A. |
| **Track B** clustering audit (`420` rows) | Verified identically in both invocations; rerun in Option A | **PASS** | Inside Option A run | `420` rows → `415` unique same-language clusters (`5` merged, `0` mixed-label asserted); `2` cross-language hard negatives kept separate. |
| **Track B CV** (`combined_420`, `15` configs × `15` folds = `225` unique fits) | **Option A invocation:** `python scripts/compare_language_models_v2.py --track b` | **COMPLETE** | **`133.14 s / 300 s`** (`166.86 s` headroom) | OS Process Memory (Windows `GetProcessMemoryInfo`): **current Working Set/RSS = `177.57 MB`**, **peak Working Set/RSS = `219.07 MB` / `2048 MB`**. |
| **Track B** post-hoc diagnostics (`est_joblib`, latency, `AMBIGUITY_PROBES`) | Option A invocation (`tracemalloc` scoped strictly here) | **COMPLETE** | Inside **`133.14 s / 300 s`** | Peak post-hoc Python-traced memory (`tracemalloc`, **NOT** total OS process RAM): **`20.78 MB / 256 MB`**. |

*(Note: Track A and Track B completed in separate invocations. No configuration or fold was skipped; Option A asserted **`225/225`** unique `(track, variant, classifier, seed, fold)` executions.)*

---

## 2. Track A Results — Retained From Earlier Invocation (`new_300`, 3×5-Fold `StratifiedGroupKFold`, `15` Folds)

| Variant | Classifier | Macro-F1 (std) | Short | Micro | Log-Loss | Brier | MinP / MinR | Conv / Inv |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E3`** | **`CalibratedLinearSVC`** | **`0.8975 (0.0430)`** | **`0.865`** | **`0.813`** | `0.5636` | `0.2230` | `0.77 / 0.83` | `0 / 0` |
| `E2` | `CalibratedLinearSVC` | `0.8908 (0.0415)` | `0.863` | `0.810` | `0.5727` | `0.2291` | `0.78 / 0.77` | `0 / 0` |
| `E3` | `LogisticRegression_C3` | `0.8900 (0.0485)` | `0.857` | `0.812` | `0.5806` | `0.2360` | `0.73 / 0.82` | `0 / 0` |
| `E3` | `LogisticRegression_C8` | `0.8844 (0.0472)` | `0.853` | `0.803` | **`0.5053`** | **`0.2084`** | `0.71 / 0.82` | `0 / 0` |
| `E2` | `LogisticRegression_C3` | `0.8819 (0.0420)` | `0.854` | `0.807` | `0.5926` | `0.2447` | `0.73 / 0.77` | `0 / 0` |
| `E2` | `LogisticRegression_C8` | `0.8775 (0.0422)` | `0.851` | `0.800` | `0.5187` | `0.2176` | `0.71 / 0.77` | `0 / 0` |
| `E3_neg` | `CalibratedLinearSVC` | `0.8738 (0.0507)` | `0.841` | `0.781` | `0.5918` | `0.2366` | `0.68 / 0.78` | `0 / 0` |
| `E3_neg` | `LogisticRegression_C3` | `0.8713 (0.0512)` | `0.840` | `0.776` | `0.6031` | `0.2456` | `0.63 / 0.76` | `0 / 0` |
| `E3_neg` | `LogisticRegression_C8` | `0.8677 (0.0556)` | `0.835` | `0.768` | `0.5283` | `0.2184` | `0.63 / 0.76` | `0 / 0` |
| `E1` | `CalibratedLinearSVC` | `0.8656 (0.0499)` | `0.839` | `0.778` | `0.6010` | `0.2428` | `0.69 / 0.76` | `0 / 0` |
| `E1` | `LogisticRegression_C3` | `0.8645 (0.0483)` | `0.838` | `0.776` | `0.6151` | `0.2542` | `0.63 / 0.76` | `0 / 0` |
| `E1` | `LogisticRegression_C8` | `0.8630 (0.0531)` | `0.837` | `0.772` | `0.5412` | `0.2274` | `0.63 / 0.76` | `0 / 0` |
| `E0` | `CalibratedLinearSVC` | `0.8621 (0.0510)` | `0.831` | `0.767` | `0.5986` | `0.2461` | `0.68 / 0.77` | `0 / 0` |
| `E0` | `LogisticRegression_C8` | `0.8565 (0.0486)` | `0.823` | `0.771` | `0.5379` | `0.2307` | `0.65 / 0.77` | `0 / 0` |
| `E0` | `LogisticRegression_C3` | `0.8559 (0.0471)` | `0.821` | `0.768` | `0.6115` | `0.2570` | `0.64 / 0.77` | `0 / 0` |

**Track A Marginal Gains (`CalibratedLinearSVC`):** `E0 → E1`: `+0.0035` | `E1 → E3_neg`: `+0.0082` | `E1 → E2`: `+0.0252` | `E2 → E3`: `+0.0067` (total **`+0.0354`** over `E0`).

---

## 3. Track B Cross-Dataset Archetype Independence Audit (`420` Rows)

- **Input:** `300` `new_300` rows + `120` `legacy_clean_120` rows (`variant == "clean"` only, zero `smelly` boilerplate).
- **Clusters:** `415` unique same-language clusters (**`5` merged clusters**, **`0` mixed-label clusters** asserted).

| Same-Language Merged Pair | Language | `SequenceMatcher` | Token Jaccard |
| :--- | :--- | ---: | ---: |
| `c_i01` (`new_300`) ↔ `leg_c_file` (`legacy_clean_120`) | `C` | **`0.984`** | **`0.909`** |
| `c_i02` (`new_300`) ↔ `leg_c_reverse` (`legacy_clean_120`) | `C` | `0.764` | `0.727` |
| `rs_i05` (`new_300`) ↔ `leg_rs_generic` (`legacy_clean_120`) | `Rust` | `0.758` | `0.737` |
| `js_i03` (`new_300`) ↔ `leg_js_group` (`legacy_clean_120`) | `JavaScript` | `0.754` | `0.312` |
| `go_i03` (`new_300`) ↔ `leg_go_slice` (`legacy_clean_120`) | `Go` | `0.731` | `0.333` |

**Cross-language hard negatives (NOT merged — kept separate):**
- `py_m01` (`Python`) ↔ `rs_m01` (`Rust`): `seq_ratio=0.867`, `token_jaccard=0.333`
- `java_m01` (`Java`) ↔ `rs_m01` (`Rust`): `seq_ratio=0.727`, `token_jaccard=0.500`

---

## 4. Track B Results — Option A Complete (`combined_420`, Same-Language Clusters, 3×5-Fold, `225/225` Unique Fits)

| Variant | Classifier | Comb F1 (std) | `new_300` F1 | `legacy_120` F1 | Log-Loss | Brier | MinP / MinR | Conv / Inv |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E3`** | **`CalibratedLinearSVC`** | **`0.9415 (0.0280)`** | **`0.9216`** | `0.9917` | `0.3909` | `0.1467` | **`0.86 / 0.89`** | `0 / 0` |
| `E2` | `CalibratedLinearSVC` | `0.9382 (0.0273)` | `0.9169` | `0.9917` | `0.3976` | `0.1508` | `0.86 / 0.87` | `0 / 0` |
| `E3` | `LogisticRegression_C8` | `0.9331 (0.0247)` | `0.9106` | `0.9917` | **`0.3487`** | **`0.1429`** | `0.84 / 0.90` | `0 / 0` |
| `E3` | `LogisticRegression_C3` | `0.9312 (0.0278)` | `0.9084` | `0.9917` | `0.4138` | `0.1657` | `0.85 / 0.89` | `0 / 0` |
| `E3_neg` | `CalibratedLinearSVC` | `0.9304 (0.0289)` | `0.9075` | `0.9889` | `0.4110` | `0.1565` | `0.82 / 0.85` | `0 / 0` |
| `E2` | `LogisticRegression_C3` | `0.9284 (0.0280)` | `0.9046` | `0.9917` | `0.4212` | `0.1713` | `0.85 / 0.86` | `0 / 0` |
| `E2` | `LogisticRegression_C8` | `0.9288 (0.0259)` | `0.9045` | `0.9917` | `0.3562` | `0.1484` | `0.84 / 0.85` | `0 / 0` |
| `E1` | `CalibratedLinearSVC` | `0.9279 (0.0270)` | `0.9038` | `0.9889` | `0.4176` | `0.1606` | `0.82 / 0.86` | `0 / 0` |
| `E3_neg` | `LogisticRegression_C8` | `0.9231 (0.0253)` | `0.8967` | `0.9917` | `0.3687` | `0.1517` | `0.77 / 0.83` | `0 / 0` |
| `E0` | `CalibratedLinearSVC` | `0.9234 (0.0269)` | `0.8957` | `0.9944` | `0.4207` | `0.1635` | `0.84 / 0.87` | `0 / 0` |
| `E3_neg` | `LogisticRegression_C3` | `0.9210 (0.0273)` | `0.8937` | `0.9917` | `0.4344` | `0.1747` | `0.76 / 0.83` | `0 / 0` |
| `E0` | `LogisticRegression_C3` | `0.9190 (0.0296)` | `0.8912` | `0.9917` | `0.4429` | `0.1825` | `0.76 / 0.86` | `0 / 0` |
| `E1` | `LogisticRegression_C8` | `0.9179 (0.0266)` | `0.8897` | `0.9917` | `0.3762` | `0.1572` | `0.77 / 0.83` | `0 / 0` |
| `E0` | `LogisticRegression_C8` | `0.9175 (0.0285)` | `0.8887` | `0.9917` | `0.3763` | `0.1584` | `0.77 / 0.86` | `0 / 0` |
| `E1` | `LogisticRegression_C3` | `0.9148 (0.0275)` | `0.8853` | `0.9917` | `0.4420` | `0.1803` | `0.76 / 0.83` | `0 / 0` |

**Track B Marginal Gains (`CalibratedLinearSVC`):**
- `E0 → E1`: Comb `+0.0045` | `new_300` `+0.0081`
- `E1 → E3_neg`: Comb `+0.0025` | `new_300` `+0.0037`
- `E1 → E2`: Comb `+0.0103` | `new_300` `+0.0131`
- `E2 → E3`: Comb `+0.0033` | `new_300` `+0.0047` (total **`+0.0181`** combined / **`+0.0259`** on `new_300` over `E0`)

### Top Track B Winner: `E3 + CalibratedLinearSVC`
- **Confidence separation:** `mean_conf_correct = 0.780` vs. `mean_conf_incorrect = 0.425`.
- **Slices (`3` seeds pooled):**
  - `new_300` (`n=900`): accuracy `0.9211`, macro-F1 **`0.9216`**, min P **`0.8173`**, min R **`0.8667`**
  - `legacy_clean_120` (`n=360`): accuracy `0.9917`, macro-F1 `0.9917`, min P `0.9231`, min R `0.9167`

| Language | Precision | Recall | F1 | Support (`3` seeds) |
| :--- | ---: | ---: | ---: | ---: |
| `Python` | `0.966` | `0.905` | `0.934` | `126` |
| `JavaScript` | `0.864` | `0.960` | `0.910` | `126` |
| `TypeScript` | `0.966` | `0.889` | `0.926` | `126` |
| `Java` | `0.944` | `0.944` | `0.944` | `126` |
| `C++` | `0.968` | `0.944` | `0.956` | `126` |
| `C` | `0.878` | `0.913` | `0.895` | `126` |
| `Go` | `0.960` | `0.952` | `0.956` | `126` |
| `Rust` | `0.884` | `0.905` | `0.894` | `126` |
| `SQL` | `1.000` | `1.000` | `1.000` | `126` |
| `HTML/CSS` | `1.000` | `1.000` | `1.000` | `126` |

**Confusion Matrix (rows = true, cols = predicted; `3` seeds pooled):**
```text
           Pyth  Java  Type  Java   C++     C    Go  Rust   SQL  HTML
  Python     114     3     0     2     1     3     0     3     0     0
  JavaScript    0   121     0     0     0     1     1     3     0     0
  TypeScript    0     8   112     0     0     3     0     3     0     0
  Java         0     3     0   119     0     1     2     1     0     0
  C++          0     0     1     2   119     4     0     0     0     0
  C            1     0     3     0     0   115     2     5     0     0
  Go           2     1     0     0     0     3   120     0     0     0
  Rust         1     4     0     3     3     1     0   114     0     0
  SQL          0     0     0     0     0     0     0     0   126     0
  HTML/CSS     0     0     0     0     0     0     0     0     0   126
```

---

## 5. Track B Post-Hoc Diagnostics (Diagnostic-Only, Non-Selection)

- **Fit time (full `420` rows):** `1.455 s`
- **Est. `joblib` size (`BytesIO`, `compress=3`):** **`1,840,834 B`** (`~1.84 MB` / `~1.76 MiB`)
- **Single-sample CPU latency — earlier Option A post-hoc run (`n=10`, **CONTAMINATED** by active `tracemalloc`):** median `30.48 ms`, p95 `31.99 ms` *(superseded — `tracemalloc.start()` remained active across warmup and timing in the earlier runner version).*
- **`AMBIGUITY_PROBES` uncertainty:** **`10/10` uncertain** (`conf = [0.171, 0.264, 0.432]`, `margin = [0.004, 0.099, 0.311]`)

| Unlabeled Probe | Top Pred | `p1` | `margin` | Uncertain? |
| :--- | :--- | ---: | ---: | :---: |
| `y = 2` | `C` | `0.249` | `0.042` | `True` |
| `total = count + 1` | `JavaScript` | `0.303` | `0.156` | `True` |
| `value = data` | `C` | `0.360` | `0.211` | `True` |
| `bar(x, y)` | `Go` | `0.249` | `0.067` | `True` |
| `a * b + c` | `C` | `0.432` | `0.311` | `True` |
| `flag = false` | `C++` | `0.171` | `0.019` | `True` |
| `items[0]` | `JavaScript` | `0.219` | `0.064` | `True` |
| `x == y` | `Python` | `0.199` | `0.019` | `True` |
| `name = "ada"` | `Go` | `0.260` | `0.097` | `True` |
| `return value` | `C++` | `0.200` | `0.004` | `True` |

### Clean Un-Traced In-Memory Latency Profiling (Separate Profiling Run; `tracemalloc` OFF)

**Why the earlier `31.99 ms` measurement failed:** In the original Option A run of `scripts/compare_language_models_v2.py`, `tracemalloc.start()` wrapped the entire `posthoc_diagnostics()` call, hooking every Python allocation inside `TfidfVectorizer`, `RegexSyntaxTransformer`, `ast.parse()`, `FeatureUnion`, and `CalibratedClassifierCV.predict_proba()` during the timed loop. The runner has since been corrected to scope `tracemalloc` strictly to `pipe.fit()` and explicitly assert `not tracemalloc.is_tracing()` before warmup and timing. *(Note: the clean profiling numbers below came from a dedicated read-only in-memory profiling run — `combined_420`, `20` warmup calls, `≥ 100` timed iterations, zero file writes, zero frozen OOD benchmark access; no CV rerun was performed.)*

| Configuration | Snippet Group | Median (ms) | p95 (ms) | Min / Max (ms) | `≤ 20 ms` Gate |
| :--- | :--- | ---: | ---: | :---: | :---: |
| **`E3 + CalibratedLinearSVC`** | **`AMBIGUITY_PROBES` (clean, `n=100`)** | **`8.949`** | **`13.645`** | `7.557 / 17.448` | **PASS** |
| `E3 + CalibratedLinearSVC` | `AMBIGUITY_PROBES` (**`tracemalloc` ON**, `n=100`) | `32.141` | `49.721` | `29.990 / 68.346` | **FAIL** *(3.59× med)* |
| **`E3 + CalibratedLinearSVC`** | **`realistic_6` (clean, `n=120`)** | **`9.133`** | **`12.510`** | `7.902 / 15.772` | **PASS** |
| **`E3 + CalibratedLinearSVC`** | **`py_embedded_sql` (clean, `n=100`, masking ON)** | **`9.810`** | **`10.752`** | `9.119 / 11.113` | **PASS** |
| `E0 + CalibratedLinearSVC` | `AMBIGUITY_PROBES` (clean, `n=100`) | `7.517` | `8.218` | `7.130 / 8.877` | **PASS** |
| `E0 + CalibratedLinearSVC` | `AMBIGUITY_PROBES` (**`tracemalloc` ON**, `n=100`) | `30.189` | `33.773` | `27.571 / 38.033` | **FAIL** *(4.02× med)* |
| `E0 + CalibratedLinearSVC` | `realistic_6` (clean, `n=120`) | `9.101` | `12.081` | `8.099 / 14.946` | **PASS** |
| `E0 + CalibratedLinearSVC` | `py_embedded_sql` (clean, `n=100`, masking ON) | `8.577` | `10.074` | `7.930 / 11.280` | **PASS** |
| `E3 + LogisticRegression_C8` | `AMBIGUITY_PROBES` (clean, `n=100`) | `3.210` | `3.948` | `3.008 / 4.446` | **PASS** |
| `E3 + LogisticRegression_C8` | `AMBIGUITY_PROBES` (**`tracemalloc` ON**, `n=100`) | `12.433` | `13.931` | `11.713 / 17.538` | **PASS** *(3.87× med)* |
| `E3 + LogisticRegression_C8` | `realistic_6` (clean, `n=120`) | `4.381` | `5.471` | `3.745 / 6.400` | **PASS** |
| `E3 + LogisticRegression_C8` | `py_embedded_sql` (clean, `n=100`, masking ON) | `4.671` | `6.361` | `4.116 / 9.167` | **PASS** |

- **Clean profiling memory:** Windows OS Process Memory — current Working Set/RSS `169.52 MB`, peak Working Set/RSS `217.67 MB`. Fit-time peak Python-traced memory (`tracemalloc`, NOT OS RAM): `E3 + CalibratedLinearSVC = 8.17 MB`, `E0 + CalibratedLinearSVC = 8.02 MB`, `E3 + LogisticRegression_C8 = 44.57 MB`.
- **Stage-by-stage breakdown (`E3 + CalibratedLinearSVC`, clean, `n=100`):** `has_strong_python_structure` (`0.022–0.036 ms` med), `mask_python_string_literals` on `py_embedded_sql` (`0.142 ms` med / `0.157 ms` p95), `regex syntax transformer` on `py_embedded_sql` (`0.573 ms` med / `0.665 ms` p95), `FeatureUnion.transform` (`3.102–4.434 ms` med / `4.665–7.060 ms` p95), and `clf.predict_proba` (`4.415–4.614 ms` med / `4.958–5.573 ms` p95 vs. `LogisticRegression_C8` at `0.239–0.241 ms` med / `0.265–0.272 ms` p95).
- **`E3 + LogisticRegression_C8` trade-off vs. `E3 + CalibratedLinearSVC`:** Substantially faster (`p95 = 3.948–6.361 ms`, ~`18–19×` faster classifier scoring) and better Track B calibration (`LL = 0.3487`, `Brier = 0.1429` vs. `0.3909`, `0.1467`), but lower Track B F1 (`Comb 0.9331` vs. `0.9415`; `new_300 0.9106` vs. `0.9216`) and higher fit-time `tracemalloc` (`44.57 MB` vs. `8.17 MB`).

---

## 6. Fixed Pre-Registered Acceptance Gates (`E3 + CalibratedLinearSVC`, NOT Weakened)

Status legend: `PASS` | `FAIL` | `PENDING` (no vague `PARTIAL` or mixed `MET` labels).

| Gate | Fixed Pre-Registered Threshold | Track A (`new_300` only) | Track A Status | Track B (`combined_420` / `new_300` slice) | Track B Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CV macro-F1 mean | `≥ 0.90` | `0.8975` (`0.0025` short) | **FAIL** | Comb **`0.9415`** / `new_300` **`0.9216`** | **PASS** |
| CV macro-F1 std (`15` folds) | `≤ 0.045` | `0.0430` | **PASS** | **`0.0280`** | **PASS** |
| Per-language min precision & recall | `≥ 0.80` all `10` classes | MinP `0.77`, MinR `0.83` | **FAIL** | Comb **`0.86 / 0.89`** / `new_300` **`0.8173 / 0.8667`** | **PASS** |
| CV log-loss / Brier (`E3 + SVC`) | `≤ 0.50` / `≤ 0.21` (and `< E0`) | `0.5636 / 0.2230` | **FAIL** | **`0.3909 / 0.1467`** (vs `E0`: `0.4207 / 0.1635`) | **PASS** |
| AST string-masking negative controls | `100%` unmasked | `9/9` unmasked | **PASS** | `9/9` unmasked | **PASS** |
| Same-language clustering & fold disjointness | `0` mixed labels, `100%` disjoint | `100%` disjoint (`225` fits) | **PASS** | `0` mixed labels, `100%` disjoint (`225/225` unique) | **PASS** |
| Convergence warnings / invalid probs | `0 / 0` | `0 / 0` | **PASS** | **`0 / 0`** | **PASS** |
| `AMBIGUITY_PROBES` diagnostic (non-selection) | `10/10` uncertain | Not reached in prior run | **PENDING** | **`10/10` uncertain** | **PASS** |
| Est. `joblib` size (`BytesIO`) | `≤ 5 MB` | Not reached in prior run | **PENDING** | **`1,840,834 B` (`~1.84 MB`)** | **PASS** |
| Single-sample CPU latency `p95` (clean, `tracemalloc` OFF) | `≤ 20 ms` | Not reached in prior run | **PENDING** | **`13.645 ms`** probes / **`12.510 ms`** `realistic_6` / **`10.752 ms`** `py_embedded_sql` *(earlier `31.99 ms` was contaminated by active `tracemalloc`)* | **PASS** |
| Peak OS process RSS (Windows `GetProcessMemoryInfo`) | `≤ 2048 MB` | Not measured in prior run | **PENDING** | **current `177.57 MB` / peak `219.07 MB`** | **PASS** |
| Peak post-hoc Python-traced memory (`tracemalloc`) | `≤ 256 MB` | Never exceeded during partial run | **PASS** | **`20.78 MB`** (post-hoc only; NOT total OS RAM) | **PASS** |
| Frozen 49-case OOD benchmark | Deferred (zero access) | Never accessed | **PENDING** | Never accessed | **PENDING** |

*(Additional reference: `E3 + LogisticRegression_C8` on Track A had Brier `0.2084` (`PASS`) and Log-Loss `0.5053` (`FAIL`); on Track B it had Log-Loss `0.3487` and Brier `0.1429` (`PASS` on both) with `CombF1=0.9331` / `new_300=0.9106`.)*

---

## 7. Key Takeaways & Next Steps (Awaiting Separate Approval)

- **Every Track B CV, calibration, slice, ambiguity, size, memory, and clean un-traced latency gate passed** for `E3 + CalibratedLinearSVC`, including the tough **`new_300`** slice (**`0.9216` F1**, **`minP 0.8173`**, **`minR 0.8667`**).
- **Earlier `31.99 ms` latency failure resolved as a measurement artifact:** Direct A/B profiling confirmed active `tracemalloc` inflated `E3 + CalibratedLinearSVC` latency by **`3.59×`** (`8.949 ms` → `32.141 ms` median). Under clean un-traced measurement, `E3 + CalibratedLinearSVC` passes `≤ 20 ms` across all tested groups (`p95 = 10.752–13.645 ms`), while `E3 + LogisticRegression_C8` provides a faster (`p95 = 3.948–6.361 ms`) and slightly better-calibrated alternative with `-0.0084` lower combined F1 (`-0.0110` on `new_300`).
- **Runner measurement fix applied:** [`scripts/compare_language_models_v2.py`](../scripts/compare_language_models_v2.py) now scopes `tracemalloc` strictly to `pipe.fit()` inside `posthoc_diagnostics()` and asserts `not tracemalloc.is_tracing()` before warmup and latency timing.
- **No model promoted yet — frozen 49-case OOD benchmark remains `PENDING`:** Any candidate selection (`E3 + CalibratedLinearSVC` vs. `E3 + LogisticRegression_C8`) and the single final evaluation against the frozen 49-case OOD benchmark require separate explicit approval.
