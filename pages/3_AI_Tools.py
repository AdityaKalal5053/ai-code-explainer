"""Page 3: Stretch AI Tools — Code Conversion, AI Chatbot, Interactive Quizzes & Code Generation.

All four tools require a real Gemini API key for LLM calls. When offline, every tab shows
an honest setup banner (no fake responses). Quiz grading is 100% deterministic in Python.
"""

from __future__ import annotations

import streamlit as st

from src.config import SUPPORTED_LANGUAGES
from src.dl_engine import DLEngineError
from src.genai_engine import GenAIError, GenAINotConfiguredError
from src.schemas import LearningMode
from src.ui_helpers import (
    get_dl_engine,
    get_genai_engine,
    get_repository,
    inject_css,
    render_gemini_missing_banner,
    render_sidebar_status,
)
from src.utils import check_python_syntax
from src.validators import validate_code_input, validate_natural_language_prompt

st.set_page_config(page_title="AI Tools | AI Code Explainer", page_icon="🧰", layout="wide")
inject_css()
settings = render_sidebar_status()
repo = get_repository(settings)

st.title("AI Coding Tools (Stretch Suite)")
st.caption(
    "Four interactive learning & productivity tools powered by **Google Gemini** "
    "with local **AST / UniXcoder** verification and persistent **history storage**."
)

if not settings.gemini_configured:
    render_gemini_missing_banner("Code Conversion, AI Chatbot, Quizzes & Code Generation")

active_code = st.session_state.get("active_code_for_tools", "")
active_lang = st.session_state.get("active_lang_for_tools", "Python")

tab_conv, tab_chat, tab_quiz, tab_gen = st.tabs([
    "Code Converter",
    "AI Coding Assistant Chat",
    "Interactive Quiz",
    "Code Generator",
])

# --- Tab 1: Code Conversion ---
with tab_conv:
    st.markdown("#### Convert Code Between Programming Languages")
    c1, c2 = st.columns(2)
    with c1:
        src_lang = st.selectbox(
            "Source Language",
            options=list(SUPPORTED_LANGUAGES),
            index=list(SUPPORTED_LANGUAGES).index(active_lang) if active_lang in SUPPORTED_LANGUAGES else 0,
            key="conv_src_lang",
        )
    with c2:
        default_tgt = "JavaScript" if src_lang == "Python" else "Python"
        tgt_lang = st.selectbox(
            "Target Language",
            options=list(SUPPORTED_LANGUAGES),
            index=list(SUPPORTED_LANGUAGES).index(default_tgt),
            key="conv_tgt_lang",
        )

    src_code = st.text_area(
        "Source Code to Convert",
        value=active_code,
        height=200,
        key="conv_src_code",
        placeholder="Paste code here (or run Analyze Code first to auto-populate)...",
    )

    if st.button(
        "Convert Code",
        type="primary",
        disabled=not settings.gemini_configured,
        use_container_width=True,
    ):
        if src_lang == tgt_lang:
            st.warning("Please choose two different languages.")
        else:
            val = validate_code_input(src_code, settings.max_code_chars, settings.max_code_lines)
            if not val.valid:
                st.error("; ".join(val.errors))
            else:
                try:
                    gen = get_genai_engine(settings)
                    with st.spinner(f"Converting {src_lang} → {tgt_lang} via {settings.gemini_model}..."):
                        conv = gen.convert_code(val.cleaned_code, src_lang, tgt_lang)

                    # Optional local cross-verification
                    sim_val = None
                    if tgt_lang == "Python":
                        ok, syn_err = check_python_syntax(conv.converted_code)
                        if ok:
                            st.success("Converted Python code passed local `ast.parse()` syntax check.")
                        else:
                            st.warning(f"Converted Python syntax check failed: {syn_err}")

                    dl = get_dl_engine(
                        settings.unixcoder_model,
                        settings.hf_home,
                        settings.enable_runtime_dl,
                    )
                    if dl.is_runtime_available() and (dl.is_model_loaded() or dl.is_index_ready()):
                        try:
                            cmp = dl.compare_snippets(val.cleaned_code, conv.converted_code)
                            sim_val = cmp.cosine_similarity
                            st.info(
                                f"UniXcoder semantic similarity (cross-language proxy): "
                                f"**{sim_val:.3f}** ({cmp.similarity_band})"
                            )
                        except DLEngineError:
                            pass

                    repo.save_conversion(
                        source_language=src_lang,
                        target_language=tgt_lang,
                        source_code=val.cleaned_code,
                        converted_code=conv.converted_code,
                        semantic_similarity=sim_val,
                        genai_model=settings.gemini_model,
                    )

                    st.markdown(f"##### Converted {tgt_lang} Code")
                    st.code(conv.converted_code, language=tgt_lang.lower().replace("html/css", "html").replace("c++", "cpp"))
                    if conv.conversion_notes:
                        st.markdown("**Conversion Notes:**")
                        for n in conv.conversion_notes:
                            st.markdown(f"- {n}")
                    if conv.idiom_differences:
                        st.markdown("**Idiom Differences:**")
                        for d in conv.idiom_differences:
                            st.markdown(f"- {d}")
                except (GenAINotConfiguredError, GenAIError) as exc:
                    st.error(str(exc))

# --- Tab 2: Context-Aware AI Coding Assistant Chatbot ---
with tab_chat:
    st.markdown("#### Context-Aware AI Coding Assistant")
    use_active = st.checkbox(
        f"Ground chat with active snippet ({active_lang}, {len(active_code)} chars)",
        value=bool(active_code),
    )
    if st.button("Start New Chat Session"):
        st.session_state.pop("chat_session_id", None)
        st.session_state["chat_history"] = []
        st.rerun()

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input(
        "Ask about algorithms, debugging, optimization, or the active code...",
        disabled=not settings.gemini_configured,
    )
    if user_prompt:
        vp = validate_natural_language_prompt(user_prompt, max_chars=2000)
        if not vp.valid:
            st.error("; ".join(vp.errors))
        else:
            if "chat_session_id" not in st.session_state:
                sid = repo.create_chat_session(title=vp.cleaned_code[:50])
                st.session_state["chat_session_id"] = sid
            sid = st.session_state["chat_session_id"]

            st.session_state["chat_history"].append({"role": "user", "content": vp.cleaned_code})
            repo.add_chat_message(sid, "user", vp.cleaned_code)
            with st.chat_message("user"):
                st.markdown(vp.cleaned_code)

            try:
                gen = get_genai_engine(settings)
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        reply = gen.chat_with_context(
                            history=st.session_state["chat_history"][:-1],
                            user_message=vp.cleaned_code,
                            code_context=active_code if use_active else "",
                            language=active_lang if use_active else "",
                        )
                    st.markdown(reply)
                st.session_state["chat_history"].append({"role": "assistant", "content": reply})
                repo.add_chat_message(sid, "assistant", reply)
            except (GenAINotConfiguredError, GenAIError) as exc:
                st.error(str(exc))

# --- Tab 3: Interactive Quizzes (Deterministic Python Grading!) ---
with tab_quiz:
    st.markdown("#### Interactive Programming Quiz")
    st.caption("MCQs are generated from your code via Gemini and **graded deterministically in Python**.")

    q1, q2, q3 = st.columns([2, 1, 1])
    with q1:
        quiz_lang = st.selectbox(
            "Language",
            options=list(SUPPORTED_LANGUAGES),
            index=list(SUPPORTED_LANGUAGES).index(active_lang) if active_lang in SUPPORTED_LANGUAGES else 0,
            key="quiz_lang",
        )
    with q2:
        difficulty = st.selectbox("Difficulty", ["easy", "medium", "hard"], index=1)
    with q3:
        n_qs = st.slider("Questions", min_value=3, max_value=5, value=4)

    quiz_code = st.text_area(
        "Code to base the quiz on",
        value=active_code,
        height=170,
        key="quiz_code",
        placeholder="Paste code to generate targeted comprehension questions...",
    )

    if st.button(
        "Generate Quiz",
        type="primary",
        disabled=not settings.gemini_configured,
        use_container_width=True,
    ):
        val = validate_code_input(quiz_code, settings.max_code_chars, settings.max_code_lines)
        if not val.valid:
            st.error("; ".join(val.errors))
        else:
            try:
                gen = get_genai_engine(settings)
                with st.spinner("Generating quiz questions..."):
                    quiz_obj = gen.generate_quiz(val.cleaned_code, quiz_lang, difficulty, n_qs)
                st.session_state["active_quiz"] = quiz_obj.model_dump()
                st.session_state["quiz_submitted"] = False
            except (GenAINotConfiguredError, GenAIError) as exc:
                st.error(str(exc))

    active_quiz = st.session_state.get("active_quiz")
    if active_quiz:
        st.divider()
        st.markdown(f"##### {active_quiz['title']} ({active_quiz['difficulty'].title()})")
        with st.form("quiz_form"):
            choices: list[int] = []
            for idx, q in enumerate(active_quiz["questions"]):
                st.markdown(f"**Q{idx + 1}. {q['question']}**")
                selected_opt = st.radio(
                    f"Select answer for Q{idx + 1}",
                    options=list(range(len(q["options"]))),
                    format_func=lambda i, opts=q["options"]: opts[i],
                    key=f"quiz_ans_{idx}",
                    label_visibility="collapsed",
                )
                choices.append(int(selected_opt))
            submitted = st.form_submit_button("Submit & Grade Quiz", type="primary")

        if submitted:
            # Deterministic Python grading
            score = 0
            total = len(active_quiz["questions"])
            for idx, q in enumerate(active_quiz["questions"]):
                correct_idx = int(q["correct_index"])
                if choices[idx] == correct_idx:
                    score += 1
                    st.success(f"Q{idx + 1}: Correct! — {q['explanation']}")
                else:
                    st.error(
                        f"Q{idx + 1}: Incorrect. Correct answer: **{q['options'][correct_idx]}** — "
                        f"{q['explanation']}"
                    )

            st.metric("Final Score", f"{score} / {total}", f"{(score / total) * 100:.0f}%")
            repo.save_quiz_attempt(
                title=active_quiz["title"],
                language=active_quiz["language"],
                difficulty=active_quiz["difficulty"],
                questions=active_quiz["questions"],
                user_answers=choices,
                score=score,
                total_questions=total,
            )
            st.caption(f"Quiz attempt saved to **{repo.backend_name}** and visible on the Analytics Dashboard.")

# --- Tab 4: Natural-Language Code Generator ---
with tab_gen:
    st.markdown("#### Generate Code from Natural Language")
    g1, g2 = st.columns([1.2, 1])
    with g1:
        gen_lang = st.selectbox("Target Language", options=list(SUPPORTED_LANGUAGES), key="gen_lang")
    with g2:
        gen_mode: LearningMode = st.selectbox(
            "Explanation Style",
            options=["beginner", "developer"],
            format_func=lambda m: "Beginner-Friendly" if m == "beginner" else "Developer",
            key="gen_mode",
        )

    nl_req = st.text_area(
        "Describe what you want the code to do",
        height=130,
        placeholder="Example: Write a function that finds the longest palindromic substring and handles empty strings.",
    )

    if st.button(
        "Generate Code",
        type="primary",
        disabled=not settings.gemini_configured,
        use_container_width=True,
    ):
        vp = validate_natural_language_prompt(nl_req, max_chars=2000)
        if not vp.valid:
            st.error("; ".join(vp.errors))
        else:
            try:
                gen = get_genai_engine(settings)
                with st.spinner(f"Generating {gen_lang} code via {settings.gemini_model}..."):
                    out = gen.generate_code(vp.cleaned_code, gen_lang, gen_mode)
                st.session_state["last_generated_code"] = out.model_dump()
            except (GenAINotConfiguredError, GenAIError) as exc:
                st.error(str(exc))

    gen_out = st.session_state.get("last_generated_code")
    if gen_out:
        st.markdown(f"##### Generated {gen_out['language']} Code")
        if gen_out["language"] == "Python":
            ok, syn_err = check_python_syntax(gen_out["code"])
            if ok:
                st.success("Generated Python code passed local `ast.parse()` syntax check.")
            else:
                st.warning(f"Syntax issue detected in generated Python: {syn_err}")

        st.code(gen_out["code"], language=gen_out["language"].lower().replace("html/css", "html").replace("c++", "cpp"))
        st.write(gen_out["explanation"])
        if gen_out.get("time_complexity"):
            st.caption(f"Expected Time Complexity: `{gen_out['time_complexity']}`")
        if gen_out.get("assumptions"):
            st.markdown("**Assumptions:**")
            for a in gen_out["assumptions"]:
                st.markdown(f"- {a}")

        if st.button("Send Generated Code to Analyzer →", use_container_width=True):
            st.session_state["analyzer_code"] = gen_out["code"]
            st.switch_page("pages/1_Analyze_Code.py")
