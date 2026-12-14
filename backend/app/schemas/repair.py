"""Pydantic schemas for Phase 11 targeted retrieval repair planning and execution."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.app.config import validate_hybrid_weights, validate_repair_planner_mode
from backend.app.schemas.diagnosis import RepairActionType
from backend.app.schemas.retrieval import (
    RetrievalResult,
    _normalize_strategy,
    _validate_non_empty_query,
)

RepairPlannerMode = Literal["rule_based", "llm_assisted", "combined"]


class RepairPlan(BaseModel):
    """Structured repair plan selecting one validated action and its parameters."""

    selected_action: RepairActionType
    action_parameters: dict[str, Any] = Field(default_factory=dict)
    reason: str
    expected_improvement: str
    estimated_cost: float = Field(ge=0.0)
    planner_method: RepairPlannerMode = "rule_based"
    fallback_used: bool = False
    fallback_reason: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class RepairExecutionResult(BaseModel):
    """Structured outcome of executing one targeted retrieval repair action."""

    action_name: RepairActionType
    query_used: str
    subqueries: list[str] = Field(default_factory=list)
    expanded_terms: list[str] = Field(default_factory=list)
    added_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievalResult] = Field(default_factory=list)
    original_chunk_ids: list[str] = Field(default_factory=list)
    new_chunk_ids: list[str] = Field(default_factory=list)
    ranking_and_score_info: dict[str, Any] = Field(default_factory=dict)
    duration_ms: float = Field(ge=0.0)
    success: bool
    error_message: str | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    subquery_chunk_map: dict[str, list[str]] = Field(default_factory=dict)
    usage_counts: dict[str, int] = Field(default_factory=dict)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class RepairExecuteRequest(BaseModel):
    """Request payload for ``POST /repair/execute``."""

    query: str
    action_name: RepairActionType
    action_parameters: dict[str, Any] = Field(default_factory=dict)
    previous_chunk_ids: list[str] = Field(default_factory=list)
    previous_chunks: list[RetrievalResult] | None = None
    strategy: str = "hybrid"
    top_k: int | None = Field(default=None, gt=0)
    initial_top_k: int | None = Field(default=None, gt=0)
    dense_weight: float | None = Field(default=None, ge=0.0)
    bm25_weight: float | None = Field(default=None, ge=0.0)
    rrf_constant: int | None = Field(default=None, gt=0)
    rerank: bool | None = None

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

    @model_validator(mode="after")
    def validate_weights_not_both_zero(self) -> "RepairExecuteRequest":
        """Reject explicit weights when both dense_weight and bm25_weight are zero."""
        if self.dense_weight is not None and self.bm25_weight is not None:
            validate_hybrid_weights(self.dense_weight, self.bm25_weight)
        return self


def normalize_repair_planner_mode(mode: str | None) -> RepairPlannerMode | None:
    """Validate optional planner mode override."""
    if mode is None:
        return None
    return validate_repair_planner_mode(mode)  # type: ignore[return-value]
