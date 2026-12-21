"""Analysis orchestrator coordinating Static, ML, DL, and optional GenAI engines.

Also runs local cross-verification (`ast.parse`, static metric deltas, and UniXcoder
semantic similarity) on GenAI-proposed Python patches and optimizations.
"""

from __future__ import annotations

from src.dl_engine import DLEngine, DLEngineError
from src.genai_engine import GenAIEngine, GenAIError, GenAINotConfiguredError
from src.language_detection import resolve_language_prediction
from src.ml_engine import MLEngine, MLEngineError
from src.schemas import (
    AnalysisResult,
    LanguageResolutionMethod,
    LearningMode,
    StaticMetrics,
    VerificationCheck,
)
from src.static_analysis import analyze_static, compute_rubric_quality_score
from src.utils import check_python_syntax, derive_snippet_title, hash_code, score_to_risk


class AnalysisOrchestrator:
    """Runs selected analysis layers and merges them into a unified `AnalysisResult`."""

    def __init__(
        self,
        ml_engine: MLEngine | None = None,
        dl_engine: DLEngine | None = None,
        genai_engine: GenAIEngine | None = None,
    ) -> None:
        self.ml_engine = ml_engine
        self.dl_engine = dl_engine
        self.genai_engine = genai_engine

    def _verify_candidate_code(
        self,
        original_code: str,
        candidate_code: str,
        language: str,
        orig_metrics: StaticMetrics,
        orig_quality: float | None,
    ) -> VerificationCheck:
        if not candidate_code.strip():
            return VerificationCheck(note="No modified code block returned.")

        syntax_ok: bool | None = None
        syntax_err: str | None = None
        cc_delta: float | None = None
        q_delta: float | None = None
        sim_score: float | None = None
        notes: list[str] = []

        if language == "Python":
            syntax_ok, syntax_err = check_python_syntax(candidate_code)
            if syntax_ok:
                new_metrics = analyze_static(candidate_code, "Python")
                cc_delta = round(
                    new_metrics.cyclomatic_complexity - orig_metrics.cyclomatic_complexity, 2
                )
                new_q = compute_rubric_quality_score(new_metrics)
                if orig_quality is not None:
                    q_delta = round(new_q - orig_quality, 2)
                notes.append("Python AST syntax check passed.")
            else:
                notes.append(f"Warning: proposed Python code failed AST parse ({syntax_err}).")
        else:
            notes.append(f"Local syntax validation is not available for {language}.")

        if self.dl_engine is not None and self.dl_engine.is_model_loaded():
            try:
                comp = self.dl_engine.compare_snippets(original_code, candidate_code)
                sim_score = comp.cosine_similarity
                notes.append(f"UniXcoder semantic similarity: {sim_score:.3f} ({comp.similarity_band}).")
            except Exception:
                pass

        return VerificationCheck(
            syntax_valid=syntax_ok,
            syntax_error=syntax_err,
            semantic_similarity=sim_score,
            complexity_delta=cc_delta,
            quality_delta=q_delta,
            note=" ".join(notes),
        )

    def run(
        self,
        code: str,
        language_override: str = "Auto-detect (ML)",
        learning_mode: LearningMode = "beginner",
        title: str | None = None,
        run_dl: bool = True,
        run_genai: bool = False,
        genai_tasks: tuple[str, ...] = ("explain", "bugs", "optimize", "complexity", "docs"),
    ) -> AnalysisResult:
        warnings: list[str] = []
        engines_run: list[str] = []

        # 1. Machine Learning — Language Detection (+ conservative safeguard on low confidence)
        lang_pred = None
        if self.ml_engine is not None and self.ml_engine.is_ready():
            try:
                lang_pred = self.ml_engine.predict_language(code)
                engines_run.append("ml_language")
            except MLEngineError as exc:
                warnings.append(str(exc))

        resolution_method: LanguageResolutionMethod
        resolution_note = ""
        if language_override and language_override != "Auto-detect (ML)":
            detected_language = language_override
            lang_conf = None
            resolution_method = "manual"
            if lang_pred is not None:
                resolution_note = (
                    f"Manually selected by user ({language_override}); "
                    f"original ML prediction preserved for reference "
                    f"({lang_pred.predicted_language}, {lang_pred.confidence:.1%})."
                )
                lang_pred.resolved_language = language_override
                lang_pred.resolution_method = "manual"
                lang_pred.resolution_note = resolution_note
            else:
                resolution_note = f"Manually selected by user ({language_override})."
        elif lang_pred is not None:
            resolution = resolve_language_prediction(code, lang_pred)
            lang_pred.resolved_language = resolution.resolved_language
            lang_pred.resolution_method = resolution.method
            lang_pred.resolution_note = resolution.note
            detected_language = resolution.resolved_language
            lang_conf = lang_pred.confidence
            resolution_method = resolution.method
            resolution_note = resolution.note
            if resolution.is_uncertain:
                warnings.append(resolution.note)
        else:
            detected_language = "Python"
            lang_conf = None
            resolution_method = "fallback"
            resolution_note = "ML language classifier unavailable; defaulting static analyzer to Python."
            warnings.append(resolution_note)

        # 2. Static / AST Analysis
        static_metrics = analyze_static(code, detected_language)
        engines_run.append("static_analysis")

        # 3. Machine Learning — Code Quality Regression
        qual_pred = None
        if self.ml_engine is not None and self.ml_engine.is_ready():
            try:
                qual_pred = self.ml_engine.predict_quality(static_metrics)
                engines_run.append("ml_quality")
            except MLEngineError as exc:
                warnings.append(str(exc))

        quality_score = (
            qual_pred.score if qual_pred is not None else compute_rubric_quality_score(static_metrics)
        )
        risk_level = score_to_risk(quality_score)

        # 4. Deep Learning — UniXcoder-base-nine Semantic Retrieval
        dl_insights = None
        is_truncated = False
        if run_dl:
            if self.dl_engine is None:
                warnings.append("DL engine is unavailable in this environment (Cloud-Lite mode).")
            elif not self.dl_engine.is_runtime_available():
                warnings.append(f"DL analysis skipped: {self.dl_engine.runtime_unavailable_reason()}")
            elif self.dl_engine.is_index_ready():
                try:
                    dl_insights = self.dl_engine.analyze(code, language=detected_language)
                    is_truncated = dl_insights.is_truncated
                    engines_run.append("dl_unixcoder")
                    if is_truncated:
                        warnings.append(
                            f"Snippet has {dl_insights.token_count} tokens (>512 max). "
                            "UniXcoder analyzed the first 512 tokens."
                        )
                except DLEngineError as exc:
                    warnings.append(f"DL analysis skipped: {exc}")
            else:
                warnings.append(
                    "DL pattern index not built yet. Run: python scripts/build_pattern_index.py"
                )

        # 5. Generative AI — Optional Gemini Structured Outputs
        genai_bundle = None
        genai_model_name = None
        if run_genai:
            if self.genai_engine is None or not self.genai_engine.is_configured:
                warnings.append(
                    "GenAI analysis skipped: GEMINI_API_KEY is not configured. "
                    "Add a key in `.env` or the sidebar to unlock Gemini tabs."
                )
            else:
                try:
                    genai_bundle = self.genai_engine.run_full_bundle(
                        code=code,
                        language=detected_language,
                        learning_mode=learning_mode,
                        static_metrics=static_metrics,
                        tasks=genai_tasks,
                    )
                    genai_model_name = genai_bundle.model_name
                    engines_run.append("genai_gemini")

                    # Local cross-verification of proposed bug fix / optimization
                    if genai_bundle.bugs and genai_bundle.bugs.patched_code.strip():
                        genai_bundle.bug_fix_verification = self._verify_candidate_code(
                            code,
                            genai_bundle.bugs.patched_code,
                            detected_language,
                            static_metrics,
                            compute_rubric_quality_score(static_metrics),
                        )
                    if genai_bundle.optimization and genai_bundle.optimization.optimized_code.strip():
                        genai_bundle.optimization_verification = self._verify_candidate_code(
                            code,
                            genai_bundle.optimization.optimized_code,
                            detected_language,
                            static_metrics,
                            compute_rubric_quality_score(static_metrics),
                        )
                except (GenAINotConfiguredError, GenAIError) as exc:
                    warnings.append(str(exc))

        return AnalysisResult(
            title=title.strip() if title and title.strip() else derive_snippet_title(code, detected_language),
            code_hash=hash_code(code),
            source_code=code,
            detected_language=detected_language,
            language_confidence=lang_conf,
            language_resolution_method=resolution_method,
            language_resolution_note=resolution_note,
            quality_score=quality_score,
            risk_level=risk_level,
            learning_mode=learning_mode,
            static_metrics=static_metrics,
            language_prediction=lang_pred,
            quality_prediction=qual_pred,
            dl_insights=dl_insights,
            genai_output=genai_bundle,
            genai_model=genai_model_name,
            engines_run=engines_run,
            is_truncated_for_dl=is_truncated,
            warnings=warnings,
        )
