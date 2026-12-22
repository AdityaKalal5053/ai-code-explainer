# Dataset Card — `code_dataset.csv`, `language_detection_samples.csv` & `code_patterns.csv`

## 1. Overview
- **Promoted E3 language-classifier training set (`combined_420`):** `data/language_detection_samples.csv` (**300 distinct snippets**, 30 per language) + the **120 `variant == 'clean'` rows** from `data/code_dataset.csv` (`420` total, `42` per language).
- **Quality estimator & legacy baseline dataset:** `data/code_dataset.csv` (**1,200 labeled snippets**, 120 per language across 10 languages; includes 157 exact duplicate code strings across variants).
- **DL retrieval corpus:** `data/code_patterns.csv` (curated algorithms, design patterns, data structures, and anti-patterns embedded with `microsoft/unixcoder-base-nine`).
- **Demo samples:** `data/sample_snippets.json` (8 curated snippets for quick interactive testing).

## 2. Provenance & Construction
All code snippets in `code_dataset.csv` are original, permissively authored educational snippets generated reproducibly by `scripts/build_dataset.py` (fixed seed `42`). No proprietary or copyrighted third-party source repositories were scraped.

Each of the 10 target languages has **12 distinct base archetypes** (algorithms, data structures, utilities, API handlers, classes/structs, queries, UI components), expanded into **10 realistic style/quality variants** per archetype (`clean`, `documented`, `annotated`, `compact`, `spaced`, `long_line`, `duplicated`, `smelly`/`nested_dup`, `renamed`, `reviewed`/`syntax_broken`).

## 3. Target Languages (10 Classes)
`Python`, `JavaScript`, `TypeScript`, `Java`, `C++`, `C`, `Go`, `Rust`, `SQL`, `HTML/CSS` (120 rows each — perfectly balanced).

## 4. Leak-Free Evaluation Split
Every row in `data/code_dataset.csv` includes an `archetype_id`.
- **Promoted E3 language classifier (`scripts/train_language_classifier_e3.py`):** Trained on `combined_420` (`420` rows, `0` exact normalized duplicates), evaluated in Stage 2B-3B via **`3×5-fold StratifiedGroupKFold`** over `415` same-language clusters and in Stage 2B-4A on a separate frozen 45-case OOD benchmark (+ 4 ambiguous cases).
- **Quality estimator & legacy baseline (`scripts/train_ml_models.py`):** Uses **`StratifiedGroupKFold` / `GroupKFold`** grouped by `archetype_id` so variants of the same program never appear in both train and test sets. **Warning:** running `scripts/train_ml_models.py` directly can overwrite the promoted E3 `models/language_classifier.joblib` and `models/ml_metrics.json`.

## 5. Quality Score Target Transparency
The numeric target `quality_score` (0–100) is produced by a **documented deterministic engineering rubric** (`compute_rubric_quality_score` in `src/static_analysis.py`) combining:
- Python Maintainability Index (via `radon`) or complexity proxy for non-Python languages
- Comment/documentation ratio adjustment
- Penalties for deep nesting, high cyclomatic complexity, long lines (>100 chars), duplicated lines, bare `except:`, mutable default arguments, syntax errors, and static smell counts

> **Important Limitation:** `quality_score` approximates a transparent static-quality rubric rather than proprietary production defect counts. Treat the ML quality regressor as an interpretable maintainability estimator, not a formal bug predictor.

## 6. Known Limitations
- Generated snippets are shorter on average than multi-file enterprise applications.
- Non-Python structural metrics rely on regex/brace heuristics rather than full language ASTs.
- Deep learning retrieval covers `Python`, `JavaScript`, `Java`, `Go`, `C`, and `C++` natively (`unixcoder-base-nine` pretraining), while `TypeScript`, `Rust`, `SQL`, and `HTML/CSS` are zero-shot.
