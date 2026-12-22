"""Page 6: Model Insights, Language Support Matrix & Gemini/Supabase Setup Guide."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import DATA_DIR
from src.schemas import LANGUAGE_SUPPORT_MATRIX
from src.ui_helpers import get_dl_engine, inject_css, load_json_artifact, render_sidebar_status

st.set_page_config(page_title="Model Insights & Setup | AI Code Explainer", page_icon="🧪", layout="wide")
inject_css()
settings = render_sidebar_status()

st.title("Model Insights, Support Matrix & Setup")

tab_ml, tab_dl, tab_matrix, tab_setup = st.tabs([
    "ML Evaluation (scikit-learn)",
    "DL Specs & Benchmarks",
    "Language Support Matrix",
    "Setup Guide (Gemini & Supabase)",
])

# --- Tab 1: ML ---
with tab_ml:
    metrics = load_json_artifact("ml_metrics.json")
    if not metrics:
        st.warning(
            "`models/ml_metrics.json` not found. Run `python scripts/train_language_classifier_e3.py "
            "--backup-dir <new_external_backup_dir>` for the promoted E3 language classifier "
            "(legacy `scripts/train_ml_models.py` trains the quality estimator and legacy baseline and can overwrite E3 artifacts)."
        )
    else:
        lc = metrics["language_classifier"]
        qe = metrics["quality_estimator"]

        st.markdown("### Model 1 — Programming Language Classifier (10 Languages)")
        m1, m2, m3, m4, m5 = st.columns(5)
        best_cv = lc["cv_comparison"][lc["selected_model"]]
        is_e3_metrics = bool(lc.get("stage2b3b_track_b_summary") or lc.get("stage2b4a_ood_summary"))
        cv_label = "3×5-Fold CV Macro-F1" if is_e3_metrics else "5-Fold CV Macro-F1"
        acc_label = "OOD Hold-out Accuracy" if is_e3_metrics else "Hold-out Accuracy"
        f1_label = "OOD Hold-out Macro-F1" if is_e3_metrics else "Hold-out Macro-F1"
        rows_label = "OOD Test / Train" if is_e3_metrics else "Test / Train Rows"
        m1.metric("Selected Model", lc["selected_model"])
        m2.metric(cv_label, f"{best_cv['cv_macro_f1_mean']:.4f}", f"±{best_cv['cv_macro_f1_std']:.4f}")
        m3.metric(acc_label, f"{lc['holdout_accuracy']:.2%}")
        m4.metric(f1_label, f"{lc['holdout_macro_f1']:.4f}")
        m5.metric(rows_label, f"{lc['test_samples']} / {lc['train_samples']}")
        if is_e3_metrics:
            st.caption(
                f"Split strategy: **{lc['split_method']}** (prevents template/archetype leakage). "
                "CV reports **3×5-fold `StratifiedGroupKFold`** across 415 same-language clusters; "
                "the hold-out confusion matrix and accuracy reflect the **45-case frozen OOD benchmark** "
                "(3–5 cases per non-Python language; 1 case = 2.22%; 4 ambiguous cases excluded from labeled accuracy)."
            )
        else:
            st.caption(
                f"Split strategy: **{lc['split_method']}** (prevents template/archetype leakage). "
                "Treat the **5-fold Group CV score** as the conservative generalization estimate."
            )

        c_left, c_right = st.columns([1.2, 1])
        with c_left:
            cm_fig = go.Figure(
                data=go.Heatmap(
                    z=lc["confusion_matrix"],
                    x=lc["classes"],
                    y=lc["classes"],
                    colorscale="Blues",
                    text=lc["confusion_matrix"],
                    texttemplate="%{text}",
                )
            )
            cm_fig.update_layout(
                title="Hold-Out Confusion Matrix",
                xaxis_title="Predicted",
                yaxis_title="Actual",
                height=390,
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(cm_fig, use_container_width=True)

        with c_right:
            cv_rows = [
                {"Model": name, "CV Macro-F1": v["cv_macro_f1_mean"], "Std": v["cv_macro_f1_std"]}
                for name, v in lc["cv_comparison"].items()
            ]
            cv_heading = (
                "##### 3×5-Fold Stratified Group CV Comparison"
                if is_e3_metrics
                else "##### 5-Fold Stratified Group CV Comparison"
            )
            st.markdown(cv_heading)
            st.dataframe(pd.DataFrame(cv_rows), use_container_width=True, hide_index=True)

            rep = lc.get("classification_report", {})
            per_class = [
                {
                    "Language": cls,
                    "Precision": round(rep[cls]["precision"], 3),
                    "Recall": round(rep[cls]["recall"], 3),
                    "F1": round(rep[cls]["f1-score"], 3),
                    "Support": int(rep[cls]["support"]),
                }
                for cls in lc["classes"]
                if cls in rep
            ]
            st.markdown("##### Per-Class Hold-Out Metrics")
            st.dataframe(pd.DataFrame(per_class), use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("### Model 2 — Code Quality & Risk Estimator")
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Selected Model", qe["selected_model"])
        q2.metric("Hold-out R²", f"{qe['holdout_r2']:.4f}")
        q3.metric("Hold-out MAE", f"{qe['holdout_mae']:.2f} pts")
        q4.metric("Hold-out RMSE", f"{qe['holdout_rmse']:.2f} pts")
        st.info(qe["target_note"])

        ql, qr = st.columns([1.2, 1])
        with ql:
            imp = qe.get("feature_importances", {})
            if imp:
                idf = pd.DataFrame(
                    sorted(imp.items(), key=lambda kv: kv[1], reverse=True),
                    columns=["Feature", "Importance"],
                )
                fig_imp = px.bar(
                    idf,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    color="Importance",
                    color_continuous_scale="Viridis",
                    title="Feature Importances (Quality Estimator)",
                )
                fig_imp.update_layout(height=360, yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
                st.plotly_chart(fig_imp, use_container_width=True)
        with qr:
            qcv = [
                {"Model": name, "CV MAE": v["cv_mae"], "CV R²": v["cv_r2"]}
                for name, v in qe["cv_comparison"].items()
            ]
            st.markdown("##### 5-Fold Group CV Comparison")
            st.dataframe(pd.DataFrame(qcv), use_container_width=True, hide_index=True)

        card_path = DATA_DIR / "DATASET_CARD.md"
        if card_path.exists():
            with st.expander("Dataset Card & Limitations (`data/DATASET_CARD.md`)"):
                st.markdown(card_path.read_text(encoding="utf-8"))

# --- Tab 2: DL ---
with tab_dl:
    dl_meta = load_json_artifact("dl_metrics.json")
    dl_engine = get_dl_engine(settings.unixcoder_model, settings.hf_home, settings.enable_runtime_dl)
    dl_label, _, dl_detail = dl_engine.get_status()
    st.markdown("### Deep Learning Encoder — `microsoft/unixcoder-base-nine`")
    if dl_engine.is_runtime_available():
        st.success(f"**Runtime Status:** {dl_label} — {dl_detail}")
    else:
        st.info(
            f"**Runtime Status:** {dl_label} — {dl_detail} "
            "The metrics below are recorded local CPU benchmarks from the reference build."
        )
    st.write(
        "- **Architecture:** RoBERTa-based unified cross-modal code transformer (~125M parameters, Apache-2.0)\n"
        "- **Inference:** CPU-only PyTorch (`torch.no_grad()`), attention-masked mean pooling, L2-normalized **768-d** embeddings\n"
        "- **Max context:** 512 tokens (explicit UI warning shown if exceeded)\n"
        "- **Native pretraining languages (9):** Java, Ruby, Python, PHP, JavaScript, Go, C, C++, C#\n"
        "- **Security:** Loaded with `trust_remote_code=False`"
    )
    if dl_meta:
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Indexed Patterns", str(dl_meta["pattern_count"]))
        d2.metric("NL Concept Tags", str(dl_meta["concept_count"]))
        d3.metric("CPU Model Load", f"{dl_meta['cpu_model_load_seconds']:.2f} s")
        d4.metric("Single-Snippet Latency", f"{dl_meta['single_snippet_inference_ms']:.1f} ms")
        st.caption(f"Local build HF cache: `{dl_meta['hf_home']}` · Built: `{dl_meta['built_at']}`")
    else:
        st.warning("DL index metadata not found yet. Run `python scripts/build_pattern_index.py`.")

# --- Tab 3: Support Matrix ---
with tab_matrix:
    st.markdown("### Explicit Per-Feature Language Support Matrix")
    st.dataframe(pd.DataFrame(LANGUAGE_SUPPORT_MATRIX), use_container_width=True, hide_index=True)
    st.caption(
        "Only Python uses full AST parsing (`ast` + `radon`) and local syntax validation (`ast.parse`). "
        "Non-Python structural metrics use safe regex/brace heuristics. Zero user code is ever executed."
    )

# --- Tab 4: Setup Guide ---
with tab_setup:
    st.markdown("### Enabling Gemini API & Supabase PostgreSQL Later")
    st.write(
        f"- **Current Gemini Status:** `{'Configured (' + settings.masked_gemini_key + ')' if settings.gemini_configured else 'Offline (GEMINI_API_KEY not set)'}`\n"
        f"- **Current Supabase Status:** `{'Configured' if settings.supabase_configured else 'Not configured (using Local SQLite Fallback)'}`"
    )
    st.markdown(
        """
#### Step 1 — Enable Google Gemini API (Generative AI features)
1. Visit **Google AI Studio** (`aistudio.google.com`) and create a free-tier API key.
2. Copy `.env.example` to `.env` in the project root.
3. Add:
   ```env
   GEMINI_API_KEY=your_real_api_key_here
   GEMINI_MODEL=gemini-3.8-flash
   ```
   *(Or paste it temporarily into the sidebar's **Session Override** box without editing files.)*
4. Restart the app or run `python scripts/verify_setup.py --check-live`.

#### Step 2 — Enable Supabase PostgreSQL (Cloud History & Analytics)
1. Create a free project at **supabase.com**.
2. Open **SQL Editor**, paste the contents of `sql/schema.sql`, and click **Run**.
3. Open **Project Settings → API** and copy your Project URL and **`anon` / publishable** key (never use `service_role`!).
4. Add to `.env`:
   ```env
   SUPABASE_URL=https://your-project-ref.supabase.co
   SUPABASE_KEY=your_anon_publishable_key
   ```
5. Verify with `python scripts/verify_setup.py --check-live`. The sidebar storage pill switches to **Supabase PostgreSQL**.
        """
    )
