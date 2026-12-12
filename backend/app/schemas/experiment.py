"""Pydantic schemas for retrieval evaluation experiments and traces."""

from datetime import datetime

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.app.config import validate_hybrid_weights
from backend.app.schemas.retrieval import RetrievalResult


class ExperimentRunRequest(BaseModel):
    """Request payload to execute a retrieval evaluation experiment."""

    dataset_id: str
    retrieval_strategy: str = "hybrid"
    top_k: int | None = Field(default=None, gt=0)
    initial_top_k: int | None = Field(default=None, gt=0)
    dense_weight: float | None = Field(default=None, ge=0.0)
    bm25_weight: float | None = Field(default=None, ge=0.0)
    reranking_enabled: bool = False

    @field_validator("dataset_id")
    @classmethod
    def validate_dataset_id(cls, value: str) -> str:
        """Reject empty or whitespace-only dataset IDs."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("dataset_id must not be empty.")
        return stripped

    @field_validator("retrieval_strategy")
    @classmethod
    def validate_strategy_name(cls, value: str) -> str:
        """Normalize and reject blank retrieval_strategy values."""
        stripped = value.strip().lower()
        if not stripped:
            raise ValueError("retrieval_strategy must not be empty.")
        return stripped

    @model_validator(mode="after")
    def validate_hybrid_and_pool(self) -> "ExperimentRunRequest":
        """Validate hybrid weights when provided and ensure initial_top_k >= top_k."""
        if self.retrieval_strategy == "hybrid":
            if self.dense_weight is not None and self.bm25_weight is not None:
                validate_hybrid_weights(self.dense_weight, self.bm25_weight)
        if (
            self.initial_top_k is not None
            and self.top_k is not None
            and self.initial_top_k < self.top_k
        ):
            raise ValueError(
                f"initial_top_k ({self.initial_top_k}) must be >= top_k ({self.top_k})."
            )
        return self


class QuestionEvaluationResult(BaseModel):
    """Per-question evaluation metrics and full retrieval trace."""

    question_id: str
    question_text: str
    status: str
    relevant_chunk_ids: list[str]
    retrieved_chunk_ids: list[str]
    retrieved_chunks: list[RetrievalResult]
    precision_at_k: float | None = None
    recall_at_k: float | None = None
    reciprocal_rank: float | None = None
    hit_at_k: float | None = None
    latency_ms: float


class ExperimentSummary(BaseModel):
    """Saved experiment configuration and aggregate evaluation metrics."""

    experiment_id: str
    dataset_id: str
    dataset_name: str
    retrieval_strategy: str
    embedding_model: str | None = None
    chunk_size: int
    chunk_overlap: int
    top_k: int
    initial_top_k: int | None = None
    dense_weight: float | None = None
    bm25_weight: float | None = None
    reranking_enabled: bool
    reranker_model: str | None = None
    question_count: int
    labeled_question_count: int
    skipped_unlabeled_count: int
    avg_precision_at_k: float
    avg_recall_at_k: float
    mrr: float
    hit_rate_at_k: float
    avg_latency_ms: float
    created_at: datetime


class ExperimentListResponse(BaseModel):
    """Response payload for listing saved evaluation experiments."""

    experiments: list[ExperimentSummary]
    total: int


class ExperimentDetailResponse(ExperimentSummary):
    """Full experiment details including per-question retrieval traces."""

    trace_file_path: str | None = None
    question_results: list[QuestionEvaluationResult]
