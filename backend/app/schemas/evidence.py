"""Pydantic schemas for Phase 9 evidence sufficiency inspection."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.app.config import validate_evidence_inspection_mode, validate_hybrid_weights
from backend.app.schemas.retrieval import (
    RetrievalResult,
    _normalize_strategy,
    _validate_non_empty_query,
)

InspectionMode = Literal["heuristic", "llm", "combined"]


class EvidenceInspectionResult(BaseModel):
    """Structured sufficiency evaluation of retrieved evidence passages.

    Note: ``relevance_score``, ``coverage_score``, and ``completeness_score`` are
    bounded ``[0.0, 1.0]`` heuristic/assessment indicators, not calibrated probabilities.
    """

    is_sufficient: bool
    relevance_score: float = Field(ge=0.0, le=1.0)
    coverage_score: float = Field(ge=0.0, le=1.0)
    completeness_score: float = Field(ge=0.0, le=1.0)
    missing_aspects: list[str] = Field(default_factory=list)
    supporting_chunk_ids: list[str] = Field(default_factory=list)
    explanation: str
    inspection_method: InspectionMode
    has_contradictions: bool = False
    contradiction_notes: list[str] = Field(default_factory=list)
    quality_issues: list[str] = Field(default_factory=list)
    fallback_used: bool = False
    fallback_reason: str | None = None
    model_name: str | None = None
    prompt_version: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class EvidenceInspectRequest(BaseModel):
    """Request payload for ``POST /agentic/inspect``."""

    query: str
    top_k: int | None = Field(default=None, gt=0)
    strategy: str = "hybrid"
    rerank: bool | None = None
    initial_top_k: int | None = Field(default=None, gt=0)
    dense_weight: float | None = Field(default=None, ge=0.0)
    bm25_weight: float | None = Field(default=None, ge=0.0)
    rrf_constant: int | None = Field(default=None, gt=0)
    inspection_mode: InspectionMode | None = None

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        """Reject empty or whitespace-only queries."""
        return _validate_non_empty_query(value)

    @field_validator("strategy")
    @classmethod
    def normalize_strategy(cls, value: str) -> str:
        """Normalize and reject blank retrieval strategy names."""
        return _normalize_strategy(value)

    @field_validator("inspection_mode", mode="before")
    @classmethod
    def normalize_inspection_mode(cls, value: str | None) -> str | None:
        """Normalize and validate optional inspection_mode override."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("inspection_mode must be a string.")
        return validate_evidence_inspection_mode(value)

    @model_validator(mode="after")
    def validate_weights_not_both_zero(self) -> "EvidenceInspectRequest":
        """Reject explicit weights when both dense_weight and bm25_weight are zero."""
        if self.dense_weight is not None and self.bm25_weight is not None:
            validate_hybrid_weights(self.dense_weight, self.bm25_weight)
        return self


class EvidenceInspectResponse(BaseModel):
    """Response payload returning evidence inspection alongside retrieved passages."""

    query: str
    strategy: str
    top_k: int
    reranked: bool
    inspection_result: EvidenceInspectionResult
    retrieved_chunks: list[RetrievalResult]
