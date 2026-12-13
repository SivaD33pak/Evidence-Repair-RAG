"""Pydantic schemas and strict taxonomy enums for Phase 10 retrieval failure diagnosis."""

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.app.config import (
    validate_diagnosis_mode,
    validate_diagnosis_policy,
    validate_evidence_inspection_mode,
    validate_hybrid_weights,
)
from backend.app.schemas.evidence import EvidenceInspectionResult, InspectionMode
from backend.app.schemas.retrieval import (
    RetrievalResult,
    _normalize_strategy,
    _validate_non_empty_query,
)

DiagnosisMode = Literal["rule_based", "llm_assisted", "combined"]
DiagnosisPolicy = Literal["rule_first", "prefer_llm_when_ambiguous", "llm_first"]


class FailureCategory(StrEnum):
    """Strict 7-category retrieval failure taxonomy for Phase 10 diagnosis."""

    KEYWORD_MISMATCH = "keyword_mismatch"
    SEMANTIC_RETRIEVAL_FAILURE = "semantic_retrieval_failure"
    KEYWORD_RETRIEVAL_FAILURE = "keyword_retrieval_failure"
    RANKING_FAILURE = "ranking_failure"
    MULTI_PART_QUESTION = "multi_part_question"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    POTENTIALLY_UNAVAILABLE = "potentially_unavailable"


class RepairActionType(StrEnum):
    """Strict Phase 11 supported retrieval repair actions."""

    QUERY_REWRITING = "query_rewriting"
    QUERY_EXPANSION = "query_expansion"
    STRATEGY_SWITCH = "strategy_switch"
    CANDIDATE_POOL_EXPANSION = "candidate_pool_expansion"
    RERANKING = "reranking"
    ADJACENT_CHUNK_RETRIEVAL = "adjacent_chunk_retrieval"
    QUERY_DECOMPOSITION = "query_decomposition"
    BROADER_RETRIEVAL = "broader_retrieval"


class FailureDiagnosis(BaseModel):
    """Structured retrieval failure diagnosis derived from observable signals."""

    primary_failure: FailureCategory
    secondary_failures: list[FailureCategory] = Field(default_factory=list)
    explanation: str
    recommended_actions: list[RepairActionType] = Field(default_factory=list)
    diagnostic_signals: dict[str, Any] = Field(default_factory=dict)
    diagnosis_method: DiagnosisMode

    @model_validator(mode="after")
    def deduplicate_lists(self) -> "FailureDiagnosis":
        """Deduplicate secondary_failures (excluding primary) and recommended_actions."""
        dedup_secondary: list[FailureCategory] = []
        seen_failures: set[FailureCategory] = {self.primary_failure}
        for item in self.secondary_failures:
            if item not in seen_failures:
                seen_failures.add(item)
                dedup_secondary.append(item)
        self.secondary_failures = dedup_secondary

        dedup_actions: list[RepairActionType] = []
        seen_actions: set[RepairActionType] = set()
        for action in self.recommended_actions:
            if action not in seen_actions:
                seen_actions.add(action)
                dedup_actions.append(action)
        self.recommended_actions = dedup_actions
        return self


class FailureDiagnoseRequest(BaseModel):
    """Request payload for ``POST /agentic/diagnose``."""

    query: str
    top_k: int | None = Field(default=None, gt=0)
    strategy: str = "hybrid"
    rerank: bool | None = None
    initial_top_k: int | None = Field(default=None, gt=0)
    dense_weight: float | None = Field(default=None, ge=0.0)
    bm25_weight: float | None = Field(default=None, ge=0.0)
    rrf_constant: int | None = Field(default=None, gt=0)
    inspection_mode: InspectionMode | None = None
    diagnosis_mode: DiagnosisMode | None = None
    diagnosis_policy: DiagnosisPolicy | None = None
    enable_cross_strategy_probes: bool = True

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

    @field_validator("diagnosis_mode", mode="before")
    @classmethod
    def normalize_diagnosis_mode(cls, value: str | None) -> str | None:
        """Normalize and validate optional diagnosis_mode override."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("diagnosis_mode must be a string.")
        return validate_diagnosis_mode(value)

    @field_validator("diagnosis_policy", mode="before")
    @classmethod
    def normalize_diagnosis_policy(cls, value: str | None) -> str | None:
        """Normalize and validate optional diagnosis_policy override."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("diagnosis_policy must be a string.")
        return validate_diagnosis_policy(value)

    @model_validator(mode="after")
    def validate_weights_not_both_zero(self) -> "FailureDiagnoseRequest":
        """Reject explicit weights when both dense_weight and bm25_weight are zero."""
        if self.dense_weight is not None and self.bm25_weight is not None:
            validate_hybrid_weights(self.dense_weight, self.bm25_weight)
        return self


class FailureDiagnoseResponse(BaseModel):
    """Response payload returning retrieval, inspection, and failure diagnosis."""

    query: str
    strategy: str
    top_k: int
    reranked: bool
    original_chunk_ids: list[str]
    retrieved_chunks: list[RetrievalResult]
    inspection_result: EvidenceInspectionResult
    primary_failure: FailureCategory
    secondary_failures: list[FailureCategory]
    diagnostic_signals: dict[str, Any]
    recommended_actions: list[RepairActionType]
    explanation: str
    diagnosis_method: DiagnosisMode
