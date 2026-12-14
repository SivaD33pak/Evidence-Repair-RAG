"""Pydantic schemas for Phase 13 evidence verification, stopping rules, and abstention."""

from typing import Any, Literal

from pydantic import BaseModel, Field

VerificationDecision = Literal["accept", "reject", "continue"]
VerificationOutcome = Literal["improvement", "no_meaningful_change", "degradation"]
AbstentionReason = Literal[
    "evidence_not_found",
    "evidence_incomplete",
    "evidence_contradictory",
    "budget_exhausted",
    "repair_attempts_unsuccessful",
]
StopReason = Literal[
    "evidence_sufficient",
    "max_repair_attempts_reached",
    "budget_exhausted",
    "no_valid_action",
    "consecutive_no_improvement",
    "critical_error",
]


class VerificationResult(BaseModel):
    """Structured before-vs-after evidence verification across 7 quality dimensions.

    Decision rules:
    - ``"accept"``: ``improved=True``, repaired evidence is sufficient, and no
      contradictions are present; the orchestrator adopts repaired evidence and stops.
    - ``"continue"``: ``improved=True`` across verification dimensions, but evidence
      remains incomplete; the orchestrator adopts the better evidence and may continue.
    - ``"reject"``: ``improved=False`` (``"no_meaningful_change"`` or ``"degradation"``);
      the orchestrator discards the repair and preserves the previous valid evidence.
    """

    improved: bool
    improvement_score: float
    previous_coverage: float = Field(ge=0.0, le=1.0)
    new_coverage: float = Field(ge=0.0, le=1.0)
    previous_relevance: float = Field(ge=0.0, le=1.0)
    new_relevance: float = Field(ge=0.0, le=1.0)
    new_supporting_chunk_ids: list[str] = Field(default_factory=list)
    removed_chunk_ids: list[str] = Field(default_factory=list)
    decision: VerificationDecision
    explanation: str

    # Extended 7-dimension, outcome classification, and traceability metadata
    outcome: VerificationOutcome = "no_meaningful_change"
    previous_completeness: float = Field(default=0.0, ge=0.0, le=1.0)
    new_completeness: float = Field(default=0.0, ge=0.0, le=1.0)
    previous_diversity: float = Field(default=0.0, ge=0.0, le=1.0)
    new_diversity: float = Field(default=0.0, ge=0.0, le=1.0)
    previous_duplicate_count: int = Field(default=0, ge=0)
    new_duplicate_count: int = Field(default=0, ge=0)
    previous_has_contradictions: bool = False
    new_has_contradictions: bool = False
    dimension_breakdown: dict[str, Any] = Field(default_factory=dict)
    verification_method: str = "deterministic"
    inspection_method_used: str = "heuristic"
    model_name: str | None = None
    prompt_version: str | None = None
    is_preliminary: bool = False
