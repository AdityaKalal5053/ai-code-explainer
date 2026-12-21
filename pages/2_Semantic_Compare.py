"""Page 2: Deep Learning Semantic Code Comparison & Reference Pattern Explorer."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import DATA_DIR
from src.dl_engine import DLEngineError
from src.ui_helpers import get_dl_engine, get_repository, inject_css, render_sidebar_status
from src.validators import validate_code_input

st.set_page_config(page_title="Semantic Compare | AI Code Explainer", page_icon="🧬", layout="wide")
inject_css()
settings = render_sidebar_status()

st.title("Semantic Code Comparison (Deep Learning)")
st.caption(
    "Measures semantic similarity between two code snippets using pretrained "
    "`microsoft/unixcoder-base-nine` 768-d embeddings running locally on CPU — ideal for "
    "clone detection and verifying refactors."
)

tab_cmp, tab_corpus = st.tabs(["Compare Two Snippets", "Explore Reference Pattern Corpus"])

dl_engine = get_dl_engine(settings.unixcoder_model, settings.hf_home, settings.enable_runtime_dl)
dl_runtime_ok = dl_engine.is_runtime_available()

with tab_cmp:
    if not dl_runtime_ok:
        st.info(
            "**Live UniXcoder embedding comparison is disabled in Cloud-Lite mode.**\n\n"
            f"{dl_engine.runtime_unavailable_reason()}\n\n"
            "The **Explore Reference Pattern Corpus** tab remains fully usable without PyTorch or transformers."
        )

    default_a = (
        "def binary_search(nums, target):\n"
        "    left, right = 0, len(nums) - 1\n"
        "    while left <= right:\n"
        "        mid = (left + right) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        if nums[mid] < target:\n"
        "            left = mid + 1\n"
        "        else:\n"
        "            right = mid - 1\n"
        "    return -1\n"
    )
    default_b = (
        "def find_sorted(arr, value):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        m = lo + (hi - lo) // 2\n"
        "        if arr[m] == value:\n"
        "            return m\n"
        "        if arr[m] < value:\n"
        "            lo = m + 1\n"
        "        else:\n"
        "            hi = m - 1\n"
        "    return -1\n"
    )

    c1, c2 = st.columns(2)
    with c1:
        code_a = st.text_area("Snippet A (Original / Reference)", value=default_a, height=240)
    with c2:
        code_b = st.text_area("Snippet B (Refactored / Candidate)", value=default_b, height=240)

    comp_label = st.selectbox("Comparison Type", ["Refactor Check", "Clone Detection", "Cross-Language Check"])

    if st.button(
        "Compute Semantic Similarity",
        type="primary",
        use_container_width=True,
        disabled=not dl_runtime_ok,
    ):
        if not dl_runtime_ok:
            st.info(dl_engine.runtime_unavailable_reason())
        else:
            va = validate_code_input(code_a, settings.max_code_chars, settings.max_code_lines)
            vb = validate_code_input(code_b, settings.max_code_chars, settings.max_code_lines)
            if not va.valid:
                st.error("Snippet A: " + "; ".join(va.errors))
            elif not vb.valid:
                st.error("Snippet B: " + "; ".join(vb.errors))
            else:
                try:
                    with st.spinner("Embedding both snippets with UniXcoder-base-nine on CPU..."):
                        comp = dl_engine.compare_snippets(
                            va.cleaned_code,
                            vb.cleaned_code,
                            label=comp_label,
                            label_a="Snippet A",
                            label_b="Snippet B",
                        )
                    repo = get_repository(settings)
                    repo.save_comparison(va.cleaned_code, vb.cleaned_code, comp)

                    if comp.is_truncated:
                        st.warning("One or both snippets exceeded 512 tokens; comparison used the first 512 tokens.")

                    g1, g2 = st.columns([1.2, 1])
                    with g1:
                        fig = go.Figure(
                            go.Indicator(
                                mode="gauge+number",
                                value=round(comp.cosine_similarity * 100, 1),
                                number={"suffix": "%"},
                                title={"text": f"Cosine Similarity ({comp.similarity_band})"},
                                gauge={
                                    "axis": {"range": [0, 100]},
                                    "bar": {"color": "#2563EB"},
                                    "steps": [
                                        {"range": [0, 40], "color": "#FEE2E2"},
                                        {"range": [40, 70], "color": "#FEF3C7"},
                                        {"range": [70, 100], "color": "#DCFCE7"},
                                    ],
                                },
                            )
                        )
                        fig.update_layout(height=270, margin=dict(l=20, r=20, t=50, b=10))
                        st.plotly_chart(fig, use_container_width=True)
                    with g2:
                        st.metric("Raw Cosine Similarity", f"{comp.cosine_similarity:.4f}")
                        st.metric("Inference Latency (CPU)", f"{comp.latency_ms} ms")
                        st.write(f"**Tokens (A / B):** `{comp.token_count_a}` / `{comp.token_count_b}`")
                        if comp.shared_concepts:
                            st.write("**Shared Concepts:** " + ", ".join(f"`{c}`" for c in comp.shared_concepts))
                        st.caption(f"Model: `{comp.model_name}` · Saved to {repo.backend_name}")

                    st.markdown("##### Line-Level Unified Diff")
                    if comp.unified_diff:
                        st.code(comp.unified_diff, language="diff")
                    else:
                        st.success("Snippets are textually identical.")
                except DLEngineError as exc:
                    st.error(str(exc))

    st.divider()
    st.markdown("##### Recent Comparisons")
    recent = get_repository(settings).list_comparisons(limit=15)
    if recent:
        rdf = pd.DataFrame(recent)[["created_at", "comparison_label", "similarity_score", "similarity_band", "model_name"]]
        st.dataframe(rdf, use_container_width=True, hide_index=True)
    else:
        st.caption("No comparisons saved yet.")

with tab_corpus:
    corpus_path = DATA_DIR / "code_patterns.csv"
    if corpus_path.exists():
        cdf = pd.read_csv(corpus_path)
        f1, f2 = st.columns(2)
        with f1:
            kind_filter = st.selectbox("Filter by Kind", ["All"] + sorted(cdf["kind"].unique().tolist()))
        with f2:
            lang_filter = st.selectbox("Filter by Language", ["All"] + sorted(cdf["language"].unique().tolist()))
        view = cdf.copy()
        if kind_filter != "All":
            view = view[view["kind"] == kind_filter]
        if lang_filter != "All":
            view = view[view["language"] == lang_filter]
        st.write(f"Showing **{len(view)}** curated patterns / anti-patterns.")
        for _, row in view.iterrows():
            icon = "⚠️" if row["kind"] == "anti_pattern" else "📌"
            with st.expander(f"{icon} [{row['pattern_id']}] {row['name']} — {row['language']} ({row['category']})"):
                st.write(row["description"])
                st.code(row["code"], language=str(row["language"]).lower().replace("html/css", "html"))
                st.info(f"**Advice:** {row['advice']}")
    else:
        st.warning("`data/code_patterns.csv` not found. Run `python scripts/build_patterns_csv.py`.")
