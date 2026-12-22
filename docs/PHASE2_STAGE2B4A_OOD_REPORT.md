# Phase 2 — Stage 2B-4A Frozen OOD Evaluation Report

> **EXECUTION STATUS: `COMPLETE` — Overall NEW Pre-Registered OOD Gates: `PASS` (`12/12`, exit code `0`).**  
> **Runner script:** [`scripts/eval_language_candidate_ood.py`](../scripts/eval_language_candidate_ood.py) *(single one-shot normal evaluation mode; `SOURCE EQUIVALENCE: PASS`).*  
> **Frozen 49-case OOD benchmark (`tests/fixtures/language_eval_benchmark.json`):** read **once** after candidate fitting (`49` cases = `45` labeled + `4` ambiguous; `0` exact normalized overlaps).  
> **Candidate promotion status:** **`NOT PROMOTED`** *(no model artifacts written; promotion requires separate approval).*  
> **Git baseline commit:** `303f997`

---

## 1. Locked Candidate & Option 1 Isolation Verification

- **Locked single candidate:** **`E3 + CalibratedLinearSVC`** (`LinearSVC(C=2.0, random_state=42)`, `CalibratedClassifierCV(cv=3, method="sigmoid")`).
- **Training input:** `combined_420` (`300` rows from `data/language_detection_samples.csv` + `120` `variant == "clean"` rows from `data/code_dataset.csv`).
- **Static AST equivalence check (inside runner):** **`PASS`** (`E1=59`, `E2_EXTRA=18`, `E2_TOTAL=77`, `random_state=42`, exact `FeatureUnion` branch order `["char_plain", "token_cs", "token_ci", "syntax"]`).
- **Zero `.env` / restricted imports:** runtime assertions confirmed `src.config` and `dotenv` were never imported.
- **One-way ordering:** candidate fitted strictly in memory **before** opening `tests/fixtures/language_eval_benchmark.json`; `tracemalloc` stopped before warmup (`20` calls) and latency timing; **`0` disk model artifacts written**.

---

## 2. Environment Metadata & Integrity Hashes

| Field | Value |
| :--- | :--- |
| Platform | `Windows-10-10.0.26300-SP0` |
| Processor | `Intel64 Family 6 Model 142 Stepping 12, GenuineIntel` |
| Python | `3.11.18` (conda-forge, 64-bit) |
| `scikit-learn` / `numpy` / `pandas` / `joblib` | `1.9.1` / `2.4.6` / `2.3.3` / `1.6.0` |
| `random_seed` | `42` |
| `models/language_classifier.joblib` SHA-256 (pre) | `9a1a97730a57a4b118b64b3fd4c893b88ba5d979b89c426c44a16bc8de0412d1` |
| `models/language_classifier.joblib` SHA-256 (post) | `9a1a97730a57a4b118b64b3fd4c893b88ba5d979b89c426c44a16bc8de0412d1` (**identical**) |
| `models/quality_estimator.joblib` SHA-256 (pre) | `468d3004f3e85fe19b4fe1ad1570d02a7f7b1383b0f28fdaf80fb83d9f0dfcc9` |
| `models/quality_estimator.joblib` SHA-256 (post) | `468d3004f3e85fe19b4fe1ad1570d02a7f7b1383b0f28fdaf80fb83d9f0dfcc9` (**identical**) |
| `data/language_detection_samples.csv` SHA-256 | `1a339858cc424be4a95007f9c45173dee8859f4ad96e10c632365dd69699395f` |
| `data/code_dataset.csv` SHA-256 | `a4c307f91d9fa121eaba3ba9c0b166a80409a99f87fc958b4f29c2babe95362c` |
| `tests/fixtures/language_eval_benchmark.json` SHA-256 | `9c089cd8de7677280365b59464b00a1cd019d900421d8d42add753b52b78e33d` *(single read)* |

---

## 3. Evaluation Results (`49` Cases = `45` Labeled + `4` Ambiguous)

### A. Raw ML Candidate (`45` Labeled Cases — Unrounded Probabilities)

- **Overall accuracy:** **`43/45` (`95.56%`)**
- **Short-snippet accuracy (`≤ 120` chars):** **`43/45` (`95.56%`)** *(all 45 labeled cases are `≤ 120` chars)*
- **Macro-F1:** **`0.9519`**
- **Log-loss (unrounded):** **`0.2837`**
- **Multiclass Brier score (unrounded):** **`0.0919`**
- **Confidence separation:** mean correct **`0.8225`** vs. mean incorrect **`0.2879`**
- **High-confidence errors:** **`0`** | **Invalid probabilities:** **`0`**

| Language | Accuracy (Recall) | Precision | Recall | F1 | Support |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Python` | `0.9286` | `1.0000` | `0.9286` | `0.9630` | `14` |
| `JavaScript` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `5` |
| `TypeScript` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `4` |
| `Java` | `0.6667` | `0.6667` | `0.6667` | `0.6667` | `3` |
| `C++` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `3` |
| `C` | `1.0000` | `0.8000` | `1.0000` | `0.8889` | `4` |
| `Go` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `3` |
| `Rust` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `3` |
| `SQL` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `3` |
| `HTML/CSS` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `3` |

**Raw ML 10×10 Confusion Matrix (rows = true, cols = predicted):**
```text
              Pyth  Java  Type  Java   C++     C    Go  Rust   SQL  HTML
  Python        13     0     0     1     0     0     0     0     0     0
  JavaScript     0     5     0     0     0     0     0     0     0     0
  TypeScript     0     0     4     0     0     0     0     0     0     0
  Java           0     0     0     2     0     1     0     0     0     0
  C++            0     0     0     0     3     0     0     0     0     0
  C              0     0     0     0     0     4     0     0     0     0
  Go             0     0     0     0     0     0     3     0     0     0
  Rust           0     0     0     0     0     0     0     3     0     0
  SQL            0     0     0     0     0     0     0     0     3     0
  HTML/CSS       0     0     0     0     0     0     0     0     0     3
```

**Only `2` raw ML misses (both properly flagged `low_confidence=True`):**
- `PY-SHORT-005` (`Python`, `87` chars): raw `Java` (`p=0.1844`, `margin=0.0083`, `low_conf=True`) → **fixed by Phase 1** (`elif branch` → `Python`).
- `JAVA-SHORT-002` (`Java`, `39` chars): raw `C` (`p=0.3914`, `margin=0.2617`, `low_conf=True`) → stayed `uncertain` (C-identical syntax).

---

### B. Phase 1 Deterministic Refinement (`45` Labeled Cases)

- **Overall accuracy:** **`44/45` (`97.78%`)**
- **Short-snippet accuracy (`≤ 120` chars):** **`44/45` (`97.78%`)**
- **Macro-F1:** **`0.9689`**
- **Log-loss / Brier score / calibration metrics:** **`N/A (deterministic override — not calibrated probabilities)`**
- **`resolution_method` counts (`45` labeled):** `ml`: **`42`**, `deterministic_refinement`: **`1`** (`PY-SHORT-005`), `uncertain`: **`2`** (`JS-SHORT-003` raw-correct at `0.3107` / `margin=0.0197`; `JAVA-SHORT-002` raw-wrong at `0.3914`).
- **Phase 1 regressions (`raw_correct_refined_changed`):** **`0`**

| Language | Accuracy (Recall) | Precision | Recall | F1 | Support |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Python` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `14` |
| `JavaScript` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `5` |
| `TypeScript` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `4` |
| `Java` | `0.6667` | `1.0000` | `0.6667` | `0.8000` | `3` |
| `C++` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `3` |
| `C` | `1.0000` | `0.8000` | `1.0000` | `0.8889` | `4` |
| `Go` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `3` |
| `Rust` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `3` |
| `SQL` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `3` |
| `HTML/CSS` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `3` |

**Phase 1 Refined 10×10 Confusion Matrix (rows = true, cols = predicted):**
```text
              Pyth  Java  Type  Java   C++     C    Go  Rust   SQL  HTML
  Python        14     0     0     0     0     0     0     0     0     0
  JavaScript     0     5     0     0     0     0     0     0     0     0
  TypeScript     0     0     4     0     0     0     0     0     0     0
  Java           0     0     0     2     0     1     0     0     0     0
  C++            0     0     0     0     3     0     0     0     0     0
  C              0     0     0     0     0     4     0     0     0     0
  Go             0     0     0     0     0     0     3     0     0     0
  Rust           0     0     0     0     0     0     0     3     0     0
  SQL            0     0     0     0     0     0     0     0     3     0
  HTML/CSS       0     0     0     0     0     0     0     0     0     3
```

---

### C. Ambiguous Cases (`4` Cases, `expect_uncertain=True`)

- **Raw ML marked `low_confidence`:** **`4/4` (`100%`)**
- **Phase 1 marked `uncertain`:** **`4/4` (`100%`)** | **False-certain:** **`0`**

| Case ID | Raw Pred | `raw_conf` | `raw_margin` | `raw_low_conf` | Phase 1 Pred | Method | `refined_uncertain` |
| :--- | :--- | ---: | ---: | :---: | :--- | :--- | :---: |
| `AMB-001` | `Python` | `0.2154` | `0.0640` | `True` | `Python` | `uncertain` | `True` |
| `AMB-002` | `C` | `0.4903` | `0.3443` | `True` | `C` | `uncertain` | `True` |
| `AMB-003` | `C` | `0.5086` | `0.4026` | `True` | `C` | `uncertain` | `True` |
| `AMB-004` | `Java` | `0.1747` | `0.0247` | `True` | `Java` | `uncertain` | `True` |

---

### D. Clean Latency, Memory, Size & Leakage Audit

| Metric | Measured Value |
| :--- | :--- |
| Candidate fit time (`combined_420`, in-memory) | `1.590 s` |
| Fit-time peak Python-traced memory (`tracemalloc`, NOT OS RAM) | `8.16 MB` / `256 MB` |
| Total run elapsed time | `5.72 s` / `300 s` |
| OS Process Memory (Windows `GetProcessMemoryInfo`) | current Working Set/RSS **`184.12 MB`**, peak Working Set/RSS **`190.43 MB`** / `2048 MB` |
| Est. `joblib` size (`io.BytesIO`, `compress=3`) | **`1,840,835 B` (`~1.84 MB`)** / `5 MB` |
| Clean raw ML latency (`49` cases, `tracemalloc` OFF) | min `7.051` / med `7.689` / mean `7.827` / **p95 `8.690 ms`** / max `9.469 ms` |
| Clean end-to-end latency (`49` cases, `tracemalloc` OFF) | min `7.161` / med `7.846` / mean `7.982` / **p95 `8.820 ms`** / max `9.682 ms` |
| Disk model artifacts written | **`0`** |
| Exact normalized overlap with **both** training CSVs | **`0`** (`[]`) |

**Diagnostic-only top-10 nearest neighbors vs. `combined_420` (never used for tuning/selection):**

| Benchmark ID | Nearest Slice | Nearest ID | Lang | `SequenceMatcher` | Token Jaccard |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `PY-COLL-004` | `new_300` | `py_s01` | `Python` | `0.900` | `0.455` |
| `JS-SHORT-002` | `new_300` | `js_s01` | `JavaScript` | `0.824` | `0.667` |
| `CPP-SHORT-002` | `new_300` | `cpp_s02` | `C++` | `0.817` | `0.778` |
| `TS-SHORT-001` | `new_300` | `js_m03` | `JavaScript` | `0.778` | `0.667` |
| `JAVA-SHORT-001` | `new_300` | `java_m01` | `Java` | `0.774` | `0.500` |
| `GO-SHORT-002` | `new_300` | `go_s02` | `Go` | `0.766` | `0.714` |
| `JS-SHORT-003` | `new_300` | `js_m02` | `JavaScript` | `0.750` | `0.200` |
| `TS-STD-001` | `new_300` | `go_s01` | `Go` | `0.730` | `0.500` |
| `JS-SHORT-001` | `new_300` | `js_m01` | `JavaScript` | `0.720` | `0.400` |
| `CPP-STD-001` | `new_300` | `cpp_s01` | `C++` | `0.702` | `0.400` |

*(Honest note: while exact normalized overlap is `0`, `3` benchmark snippets share high idiomatic similarity — `SequenceMatcher > 0.80` — with `new_300` short idioms, expected for tiny canonical examples like `function add(a, b) { return a + b; }`. Interpret this small `n=45` OOD suite alongside Stage 2B-3B's 15-fold grouped CV `0.9415` combined / `0.9216` `new_300`.)*

---

### E. Aggregate Comparison vs. Stage 2A Baseline

| Metric | Stage 2A Baseline | Stage 2B-4A (`E3 + SVC`) | Delta |
| :--- | :---: | :---: | :---: |
| Raw ML accuracy (`45` labeled) | `31/45` (`68.9%`) | **`43/45` (`95.56%`)** | **`+26.67` pts (`+12` cases)** |
| Raw ML macro-F1 (`45` labeled) | `0.7085` | **`0.9519`** | **`+0.2434`** |
| Raw ML log-loss (unrounded) | `0.8117` | **`0.2837`** | **`-0.5280`** |
| Raw ML multiclass Brier (unrounded) | `0.4089` | **`0.0919`** | **`-0.3170`** |
| Phase 1 refined accuracy (`45` labeled) | `35/45` (`77.8%`) | **`44/45` (`97.78%`)** | **`+20.00` pts (`+9` cases)** |
| Phase 1 refined macro-F1 (`45` labeled) | `0.7657` | **`0.9689`** | **`+0.2032`** |
| Ambiguous marked uncertain (`4` cases) | `4/4` (`100%`) | **`4/4` (`100%`)** | `0` |

- **Full 49-case per-case fixed / regressed / missed comparison vs. Stage 2A:** **`UNAVAILABLE`** *(Stage 2A did not persist all 49 per-case predictions; only 14 notable IDs were recorded in §3 of `PHASE2_STAGE2A_BASELINE.md`).*

---

## 4. NEW Pre-Registered Stage 2B-4A OOD Acceptance Gates (`12/12 PASS`)

*(Kept strictly separate from historical Stage 2B-3B CV gates. Thresholds unchanged.)*

| New Pre-Registered OOD Gate | Fixed Threshold | Result | Status |
| :--- | :---: | :---: | :---: |
| Raw ML OOD accuracy (`45` labeled) | `≥ 85%` (`≥ 39/45`) | **`43/45` (`95.56%`)** | **`PASS`** |
| Raw ML OOD macro-F1 (`45` labeled) | `≥ 0.85` | **`0.9519`** | **`PASS`** |
| Raw ML OOD log-loss (`45` labeled, unrounded) | `< 0.60` | **`0.2837`** | **`PASS`** |
| Raw ML OOD multiclass Brier (`45` labeled, unrounded) | `< 0.28` | **`0.0919`** | **`PASS`** |
| Phase 1 refined OOD accuracy (`45` labeled) | `≥ 90%` (`≥ 41/45`) | **`44/45` (`97.78%`)** | **`PASS`** |
| Ambiguous cases marked uncertain (`4` cases) | `4/4` (`100%`) | **`4/4` (`100%`)** | **`PASS`** |
| Exact normalized overlap with both training CSVs | `0` | **`0`** | **`PASS`** |
| Clean un-traced raw ML CPU latency (`p95`) | `≤ 20 ms` | **`8.690 ms`** | **`PASS`** |
| Clean un-traced e2e CPU latency (`p95`) | `≤ 20 ms` | **`8.820 ms`** | **`PASS`** |
| Est. `joblib` size (`BytesIO`, `compress=3`) | `≤ 5 MB` | **`1,840,835 B` (`~1.84 MB`)** | **`PASS`** |
| Invalid probabilities | `0` | **`0`** | **`PASS`** |
| Existing `.joblib` SHA-256 unchanged | Byte-identical | **Identical** | **`PASS`** |

---

## 5. Pre-Run Read-Only Audit Status (`5` Findings: `3` Low, `2` Minor)

The pre-run read-only safety audit identified **`5` non-blocking findings** (`3` low, `2` minor — correcting an earlier summary count of `4`):

- **Low findings (`3`):**
  1. `e2e_latency_ms` includes probability validation and Pydantic instantiation overhead alongside `resolve_language_prediction()` *(retained honestly as a slightly conservative end-to-end bound; `raw_latency_ms` remains strictly isolated — observed overhead was only `0.13 ms` at p95: `8.690` → `8.820 ms`).*
  2. Double read of `tests/fixtures/language_eval_benchmark.json` (validation + SHA-256) — **FIXED:** read once as raw bytes, hashed in memory, and JSON-decoded from those same bytes.
  3. `main()` returned exit code `0` even when OOD gates reported `FAIL` — **FIXED:** returns exit code `1` on gate `FAIL`, `2` on `BudgetExceeded` / `INCOMPLETE`, and `0` only when all NEW OOD gates pass.
- **Minor findings (`2`):**
  4. `verify_source_equivalence()` did not explicitly assert `FeatureUnion` branch order — **FIXED:** asserts exact branch order `["char_plain", "token_cs", "token_ci", "syntax"]` and exact tuple equality vs. `scripts/compare_language_models_v2.py`.
  5. Probability clipping/division occurred before `assert invalid_probs == 0` — **FIXED:** explicitly rejects non-finite, negative (`< -1e-6`), zero/non-finite sum, and `sum != 1.0 (atol=1e-3)` probability vectors immediately with `AssertionError` before clipping or normalization.

---

## 6. Historical Stage 2B-3B Gates (Reference Only — Unchanged)
Preserved separately in [`PHASE2_STAGE2B3B_REPORT.md`](PHASE2_STAGE2B3B_REPORT.md) §6:
- **Track B (`combined_420` / `new_300` slice, `E3 + CalibratedLinearSVC`, `225/225` unique fits):** Comb F1 `0.9415` (`PASS`), `new_300` F1 `0.9216` (`PASS`), MinP/R `0.86/0.89` & `0.8173/0.8667` (`PASS`), LL/Brier `0.3909/0.1467` (`PASS`), probes `10/10` (`PASS`), clean latency `p95 = 13.645 ms` probes / `12.510 ms` `realistic_6` / `10.752 ms` `py_embedded_sql` (`PASS`).
- **Track A (`new_300` standalone):** F1 `0.8975` (`FAIL`), MinP `0.77` (`FAIL`), LL/Brier `0.5636/0.2230` (`FAIL`).

---

## 7. Next Step (Awaiting Separate Approval)
- **No model promoted yet.** Before any future promotion to `models/language_classifier.joblib` (Stage 2B-4B), `RegexSyntaxTransformer`, `mask_python_string_literals`, `has_strong_python_structure`, and the exact `E3` pattern constants must be placed into an importable `src/` module so `joblib.load()` works cleanly locally and on Streamlit Community Cloud.
