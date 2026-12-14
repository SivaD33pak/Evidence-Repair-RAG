"""Pydantic schemas for Phase 15 agentic experiments, ablations, grading, and comparisons."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from backend.app.schemas.dataset import (
    Answerability,
    BenchmarkCategory,
    FailureCategory,
    QuestionType,
)

SystemType = Literal[
    "fixed_rag",
    "always_on_iterative",
    "evidence_repair",
    "ablation_no_inspector",
    "ablation_no_diagnoser",
    "ablation_no_planner",
    "ablation_no_verifier",
    "ablation_no_budget",
]

DatasetSplitName = Literal["validation", "held_out_test", "demo", "unspecified"]


class AgenticExperimentRunRequest(BaseModel):
    """Request payload for ``POST /experiments/agentic/run``."""

    dataset_id: str
    system_type: SystemType = "evidence_repair"
    split_name: DatasetSplitName = "unspecified"
    retrieval_strategy: str = "hybrid"
    top_k: int | None = Field(default=None, gt=0)
    initial_top_k: int | None = Field(default=None, gt=0)
    dense_weight: float | None = Field(default=None, ge=0.0)
    bm25_weight: float | None = Field(default=None, ge=0.0)
    rrf_constant: int | None = Field(default=None, gt=0)
    reranking_enabled: bool = False
    use_extractive_fallback: bool = True

    # Always-On Iterative RAG policy parameters (System B)
    always_on_actions: list[str] = Field(
        default_factory=lambda: ["candidate_pool_expansion", "strategy_switch"]
    )

    # Optional supplementary LLM-as-a-judge (never replaces deterministic or human evaluation)
    enable_llm_judge: bool = False

    # Optional runtime overrides for Validation-split threshold tuning
    inspection_mode: Literal["heuristic", "llm", "combined"] | None = None
    diagnosis_mode: Literal["rule_based", "llm_assisted", "combined"] | None = None
    planner_mode: Literal["rule_based", "llm_assisted", "combined"] | None = None
    evidence_min_relevance: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_min_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_min_completeness: float | None = Field(default=None, ge=0.0, le=1.0)
    max_repair_attempts: int | None = Field(default=None, ge=1, le=10)
    max_llm_calls: int | None = Field(default=None, ge=1, le=20)
    verification_min_improvement_delta: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("dataset_id")
    @classmethod
    def validate_dataset_id(cls, value: str) -> str:
        """Reject empty dataset IDs."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("dataset_id must not be empty.")
        return stripped

    @field_validator("retrieval_strategy")
    @classmethod
    def normalize_strategy(cls, value: str) -> str:
        """Normalize retrieval strategy name."""
        stripped = value.strip().lower()
        if not stripped:
            raise ValueError("retrieval_strategy must not be empty.")
        return stripped


class HumanGradeItem(BaseModel):
    """Human evaluation rubric annotation for one question in an experiment."""

    question_id: str
    correctness: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    completeness: float = Field(ge=0.0, le=1.0)
    notes: str | None = None


class HumanGradeSubmissionRequest(BaseModel):
    """Request payload for ``POST /experiments/agentic/{experiment_id}/grades``."""

    reviewer: str = "human_reviewer"
    grades: list[HumanGradeItem] = Field(min_length=1)


class AgenticQuestionEvalResult(BaseModel):
    """Per-question evaluation metrics, answer quality, reliability, and trace links."""

    question_id: str
    question_text: str
    benchmark_category: BenchmarkCategory | None = None
    answerability: Answerability = "answerable"
    failure_category: FailureCategory = "none"
    question_type: QuestionType | None = None
    workflow_id: str | None = None

    relevant_chunk_ids: list[str] = Field(default_factory=list)
    initial_retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    final_retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    initial_retrieval_metrics: dict[str, Any] = Field(default_factory=dict)
    final_retrieval_metrics: dict[str, Any] = Field(default_factory=dict)
    retrieval_delta: dict[str, Any] = Field(default_factory=dict)

    repair_triggered: bool = False
    repair_succeeded: bool | None = None
    repair_attempts_count: int = 0
    stop_reason: str | None = None

    expected_answer: str | None = None
    generated_answer: str | None = None
    generation_model: str | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    abstained: bool = False
    abstention_reason: str | None = None
    abstention_result: str | None = None

    answer_correctness: float | None = None
    faithfulness: float | None = None
    citation_correctness: float | None = None
    answer_completeness: float | None = None
    appropriate_abstention: float | None = None

    human_grades: dict[str, Any] | None = None
    llm_judge_scores: dict[str, Any] | None = None
    budget_consumption: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0


class AgenticExperimentSummary(BaseModel):
    """Summary metadata and aggregate metrics for a saved Phase 15 experiment."""

    experiment_id: str
    system_type: SystemType
    ablation_component: str | None = None
    dataset_id: str
    dataset_name: str
    split_name: DatasetSplitName = "unspecified"
    model_configuration: dict[str, Any] = Field(default_factory=dict)
    retrieval_configuration: dict[str, Any] = Field(default_factory=dict)
    inspection_configuration: dict[str, Any] = Field(default_factory=dict)
    repair_configuration: dict[str, Any] = Field(default_factory=dict)
    budget_configuration: dict[str, Any] = Field(default_factory=dict)
    aggregate_metrics: dict[str, Any] = Field(default_factory=dict)
    reliability_metrics: dict[str, Any] = Field(default_factory=dict)
    efficiency_metrics: dict[str, Any] = Field(default_factory=dict)
    statistical_summary: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class AgenticExperimentListResponse(BaseModel):
    """Response payload for ``GET /experiments/agentic``."""

    experiments: list[AgenticExperimentSummary]
    total: int


class AgenticExperimentDetailResponse(AgenticExperimentSummary):
    """Full Phase 15 experiment payload including question-level results and traces."""

    trace_file_path: str | None = None
    question_results: list[AgenticQuestionEvalResult] = Field(default_factory=list)


class PairedComparisonMetric(BaseModel):
    """Paired statistical comparison for one metric across identical questions."""

    metric_name: str
    n: int
    baseline_mean: float | None = None
    candidate_mean: float | None = None
    mean_diff: float | None = None
    sd_diff: float | None = None
    ci_95_low: float | None = None
    ci_95_high: float | None = None
    wins: int = 0
    ties: int = 0
    losses: int = 0
    power_note: str = ""


class PairedComparisonResult(BaseModel):
    """Paired comparison between a baseline experiment and a candidate experiment."""

    baseline_experiment_id: str
    baseline_system_type: str
    candidate_experiment_id: str
    candidate_system_type: str
    shared_question_count: int
    metrics: list[PairedComparisonMetric] = Field(default_factory=list)


class AgenticComparisonResponse(BaseModel):
    """Response payload for ``GET /experiments/agentic/compare``."""

    experiments: list[AgenticExperimentSummary]
    paired_comparisons: list[PairedComparisonResult] = Field(default_factory=list)
