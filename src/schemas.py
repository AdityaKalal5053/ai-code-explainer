"""Pydantic schemas shared across engines, repository, UI, and report exporters."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

LearningMode = Literal["beginner", "developer"]
RiskLevel = Literal["Low", "Moderate", "High"]
SeverityLevel = Literal["Critical", "High", "Medium", "Low", "Info"]
LanguageResolutionMethod = Literal[
    "ml",
    "deterministic_refinement",
    "uncertain",
    "manual",
    "fallback",
]

# Explicit per-feature language support matrix shown in UI & documentation
LANGUAGE_SUPPORT_MATRIX: list[dict[str, str]] = [
    {
        "Language": "Python",
        "ML Language Detection": "Full (10-class ML)",
        "Static Metrics": "Full (AST + radon)",
        "Local Syntax Check": "Full (ast.parse)",
        "ML Quality Score": "Full (primary)",
        "DL Embeddings (UniXcoder-nine)": "Pretrained (native)",
        "GenAI (API key required)": "Full",
    },
    {
        "Language": "JavaScript",
        "ML Language Detection": "Full (10-class ML)",
        "Static Metrics": "Heuristic (regex/brace)",
        "Local Syntax Check": "Not local",
        "ML Quality Score": "Heuristic features",
        "DL Embeddings (UniXcoder-nine)": "Pretrained (native)",
        "GenAI (API key required)": "Full",
    },
    {
        "Language": "Java",
        "ML Language Detection": "Full (10-class ML)",
        "Static Metrics": "Heuristic (regex/brace)",
        "Local Syntax Check": "Not local",
        "ML Quality Score": "Heuristic features",
        "DL Embeddings (UniXcoder-nine)": "Pretrained (native)",
        "GenAI (API key required)": "Full",
    },
    {
        "Language": "Go",
        "ML Language Detection": "Full (10-class ML)",
        "Static Metrics": "Heuristic (regex/brace)",
        "Local Syntax Check": "Not local",
        "ML Quality Score": "Heuristic features",
        "DL Embeddings (UniXcoder-nine)": "Pretrained (native)",
        "GenAI (API key required)": "Full",
    },
    {
        "Language": "C",
        "ML Language Detection": "Full (10-class ML)",
        "Static Metrics": "Heuristic (regex/brace)",
        "Local Syntax Check": "Not local",
        "ML Quality Score": "Heuristic features",
        "DL Embeddings (UniXcoder-nine)": "Pretrained (native)",
        "GenAI (API key required)": "Full",
    },
    {
        "Language": "C++",
        "ML Language Detection": "Full (10-class ML)",
        "Static Metrics": "Heuristic (regex/brace)",
        "Local Syntax Check": "Not local",
        "ML Quality Score": "Heuristic features",
        "DL Embeddings (UniXcoder-nine)": "Pretrained (native)",
        "GenAI (API key required)": "Full",
    },
    {
        "Language": "TypeScript",
        "ML Language Detection": "Full (10-class ML)",
        "Static Metrics": "Heuristic (regex/brace)",
        "Local Syntax Check": "Not local",
        "ML Quality Score": "Heuristic features",
        "DL Embeddings (UniXcoder-nine)": "Zero-shot (JS-adjacent)",
        "GenAI (API key required)": "Full",
    },
    {
        "Language": "Rust",
        "ML Language Detection": "Full (10-class ML)",
        "Static Metrics": "Heuristic (regex/brace)",
        "Local Syntax Check": "Not local",
        "ML Quality Score": "Heuristic features",
        "DL Embeddings (UniXcoder-nine)": "Zero-shot (unbenchmarked)",
        "GenAI (API key required)": "Full",
    },
    {
        "Language": "SQL",
        "ML Language Detection": "Full (10-class ML)",
        "Static Metrics": "Basic (clauses/lines)",
        "Local Syntax Check": "Not local",
        "ML Quality Score": "Basic (cautionary)",
        "DL Embeddings (UniXcoder-nine)": "Zero-shot (unbenchmarked)",
        "GenAI (API key required)": "Full",
    },
    {
        "Language": "HTML/CSS",
        "ML Language Detection": "Full (10-class ML)",
        "Static Metrics": "Basic (tags/rules)",
        "Local Syntax Check": "Not local",
        "ML Quality Score": "Basic (cautionary)",
        "DL Embeddings (UniXcoder-nine)": "Zero-shot (unbenchmarked)",
        "GenAI (API key required)": "Full",
    },
]


class StaticIssue(BaseModel):
    """Deterministic issue found by static AST or heuristic checks."""

    line_number: int | None = None
    severity: SeverityLevel = "Medium"
    rule_id: str
    message: str
    suggestion: str


class StaticMetrics(BaseModel):
    """Objective structural metrics extracted without executing user code."""

    language_used: str
    analysis_depth: Literal["full_ast", "heuristic", "basic"] = "heuristic"
    syntax_valid: bool | None = None
    syntax_error: str | None = None
    loc: int = 0
    sloc: int = 0
    blank_lines: int = 0
    comment_lines: int = 0
    comment_ratio: float = 0.0
    function_count: int = 0
    class_count: int = 0
    import_count: int = 0
    loop_count: int = 0
    has_recursion_hint: bool = False
    max_nesting_depth: int = 0
    cyclomatic_complexity: float = 1.0
    maintainability_index: float | None = None
    halstead_volume: float | None = None
    avg_line_length: float = 0.0
    max_line_length: int = 0
    long_line_ratio: float = 0.0
    unique_token_ratio: float = 0.0
    duplicate_line_ratio: float = 0.0
    smell_count: int = 0
    bare_except_count: int = 0
    mutable_default_count: int = 0
    missing_docstring_count: int = 0
    issues: list[StaticIssue] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class LanguagePrediction(BaseModel):
    """Output of the scikit-learn programming language classifier."""

    predicted_language: str
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_margin: float | None = Field(default=None, ge=0.0, le=1.0)
    top_predictions: list[tuple[str, float]] = Field(default_factory=list)
    low_confidence: bool = False
    resolved_language: str | None = None
    resolution_method: LanguageResolutionMethod = "ml"
    resolution_note: str = ""
    model_name: str = "unknown"
    latency_ms: float = 0.0


class QualityPrediction(BaseModel):
    """Output of the scikit-learn code quality regressor."""

    score: float = Field(ge=0.0, le=100.0)
    risk_level: RiskLevel
    rubric_baseline_score: float = Field(ge=0.0, le=100.0)
    model_name: str = "unknown"
    top_factors: list[dict[str, Any]] = Field(default_factory=list)
    methodology_note: str = (
        "ML regressor trained on a documented multi-factor engineering rubric "
        "(Maintainability, cyclomatic complexity, nesting, documentation, and static smells)."
    )
    latency_ms: float = 0.0


class PatternMatch(BaseModel):
    """Nearest pattern or anti-pattern retrieved via UniXcoder cosine similarity."""

    pattern_id: str
    name: str
    category: str
    kind: Literal["pattern", "anti_pattern", "algorithm", "data_structure"] = "pattern"
    language: str
    similarity: float = Field(ge=-1.0, le=1.0)
    description: str
    advice: str


class ConceptTag(BaseModel):
    """Zero-shot natural-language concept matched in UniXcoder embedding space."""

    concept: str
    score: float = Field(ge=-1.0, le=1.0)
    description: str


class DLInsights(BaseModel):
    """Output of the pretrained UniXcoder-base-nine deep learning engine."""

    model_name: str
    embedding_dim: int = 768
    is_native_language: bool = True
    language_coverage_note: str = ""
    token_count: int = 0
    is_truncated: bool = False
    top_matches: list[PatternMatch] = Field(default_factory=list)
    concept_tags: list[ConceptTag] = Field(default_factory=list)
    latency_ms: float = 0.0


class ComparisonResult(BaseModel):
    """Pairwise semantic comparison between two snippets via UniXcoder."""

    model_name: str
    cosine_similarity: float = Field(ge=-1.0, le=1.0)
    similarity_band: str
    label: str = "Semantic Comparison"
    shared_concepts: list[str] = Field(default_factory=list)
    token_count_a: int = 0
    token_count_b: int = 0
    is_truncated: bool = False
    latency_ms: float = 0.0
    unified_diff: str = ""


# --- GenAI structured output schemas (validated from Gemini JSON) ---


class LineExplanation(BaseModel):
    line_range: str
    code_snippet: str
    explanation: str
    concept: str = ""


class GlossaryItem(BaseModel):
    term: str
    definition: str


class CodeExplanationResponse(BaseModel):
    summary: str
    mental_model: str = ""
    line_by_line: list[LineExplanation] = Field(default_factory=list)
    key_takeaways: list[str] = Field(default_factory=list)
    glossary: list[GlossaryItem] = Field(default_factory=list)


class BugFinding(BaseModel):
    severity: SeverityLevel = "Medium"
    line_number: str = "N/A"
    issue_type: str
    explanation: str
    fix_hint: str


class BugAuditResponse(BaseModel):
    overall_status: str
    issues: list[BugFinding] = Field(default_factory=list)
    patched_code: str = ""
    confidence_notes: str = ""


class OptimizationSuggestion(BaseModel):
    title: str
    impact: Literal["High", "Medium", "Low"] = "Medium"
    rationale: str
    before_snippet: str = ""
    after_snippet: str = ""


class OptimizationResponse(BaseModel):
    summary: str
    suggestions: list[OptimizationSuggestion] = Field(default_factory=list)
    optimized_code: str = ""


class ComplexityResponse(BaseModel):
    time_complexity: str
    time_reasoning: str
    space_complexity: str
    space_reasoning: str
    bottleneck: str = ""
    scalability_note: str = ""


class DocumentationResponse(BaseModel):
    executive_summary: str
    parameters_or_inputs: list[str] = Field(default_factory=list)
    returns_or_outputs: str = ""
    documented_code: str = ""
    usage_example: str = ""


class VerificationCheck(BaseModel):
    """Local cross-verification applied to GenAI-generated Python code."""

    syntax_valid: bool | None = None
    syntax_error: str | None = None
    semantic_similarity: float | None = None
    complexity_delta: float | None = None
    quality_delta: float | None = None
    note: str = ""


class GenAIAnalysisBundle(BaseModel):
    model_name: str
    learning_mode: LearningMode
    explanation: CodeExplanationResponse | None = None
    bugs: BugAuditResponse | None = None
    optimization: OptimizationResponse | None = None
    complexity: ComplexityResponse | None = None
    documentation: DocumentationResponse | None = None
    bug_fix_verification: VerificationCheck | None = None
    optimization_verification: VerificationCheck | None = None
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


# --- Stretch feature schemas ---


class CodeConversionResponse(BaseModel):
    source_language: str
    target_language: str
    converted_code: str
    conversion_notes: list[str] = Field(default_factory=list)
    idiom_differences: list[str] = Field(default_factory=list)


class GeneratedCodeResponse(BaseModel):
    language: str
    code: str
    explanation: str
    assumptions: list[str] = Field(default_factory=list)
    time_complexity: str = ""


class QuizQuestion(BaseModel):
    question: str
    options: list[str] = Field(min_length=4, max_length=4)
    correct_index: int = Field(ge=0, le=3)
    explanation: str
    topic: str = ""


class QuizResponse(BaseModel):
    title: str
    language: str
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    questions: list[QuizQuestion] = Field(default_factory=list)


def revalidate_same_schema(value: Any, target_cls: type[BaseModel]) -> Any:
    """Re-validate a BaseModel produced by a reloaded copy of the same schema class.

    Streamlit's hot-reloader can re-import ``src.schemas`` while ``@st.cache_resource``
    retains engine instances created before the reload. Pydantic v2 rejects the
    pre-reload class object via strict identity check (``type=model_type``).

    This helper strictly checks that ``value`` is a ``BaseModel`` with the exact same
    module and qualname as ``target_cls`` and runs full ``model_validate`` on its
    dumped fields. Genuinely invalid inputs or mismatched model types pass through
    unchanged so Pydantic raises its normal ``ValidationError``.
    """
    if (
        isinstance(value, BaseModel)
        and not isinstance(value, target_cls)
        and type(value).__module__ == target_cls.__module__
        and type(value).__qualname__ == target_cls.__qualname__
    ):
        return target_cls.model_validate(value.model_dump(mode="python"))
    return value


class AnalysisResult(BaseModel):
    """Unified result persisted to Supabase/SQLite and rendered in UI/PDF."""

    id: str | None = None
    title: str
    code_hash: str
    source_code: str
    detected_language: str
    language_confidence: float | None = None
    language_resolution_method: LanguageResolutionMethod = "ml"
    language_resolution_note: str = ""
    quality_score: float | None = None
    risk_level: RiskLevel | None = None
    learning_mode: LearningMode = "beginner"
    static_metrics: StaticMetrics
    language_prediction: LanguagePrediction | None = None
    quality_prediction: QualityPrediction | None = None
    dl_insights: DLInsights | None = None
    genai_output: GenAIAnalysisBundle | None = None
    genai_model: str | None = None
    engines_run: list[str] = Field(default_factory=list)
    is_truncated_for_dl: bool = False
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("static_metrics", mode="before")
    @classmethod
    def _coerce_static_metrics(cls, value: Any) -> Any:
        return revalidate_same_schema(value, StaticMetrics)

    @field_validator("language_prediction", mode="before")
    @classmethod
    def _coerce_language_prediction(cls, value: Any) -> Any:
        return revalidate_same_schema(value, LanguagePrediction)

    @field_validator("quality_prediction", mode="before")
    @classmethod
    def _coerce_quality_prediction(cls, value: Any) -> Any:
        return revalidate_same_schema(value, QualityPrediction)

    @field_validator("dl_insights", mode="before")
    @classmethod
    def _coerce_dl_insights(cls, value: Any) -> Any:
        return revalidate_same_schema(value, DLInsights)

    @field_validator("genai_output", mode="before")
    @classmethod
    def _coerce_genai_output(cls, value: Any) -> Any:
        return revalidate_same_schema(value, GenAIAnalysisBundle)
