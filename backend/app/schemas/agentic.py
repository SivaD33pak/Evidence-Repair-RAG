"""Pydantic schemas, workflow state machine, and API contracts for Phase 12."""

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

from backend.app.config import (
    validate_diagnosis_mode,
    validate_diagnosis_policy,
    validate_evidence_inspection_mode,
    validate_hybrid_weights,
    validate_repair_planner_mode,
)
from backend.app.schemas.diagnosis import DiagnosisMode, DiagnosisPolicy, FailureDiagnosis
from backend.app.schemas.evidence import EvidenceInspectionResult, InspectionMode
from backend.app.schemas.generation import SourceCitation
from backend.app.schemas.repair import RepairExecutionResult, RepairPlan, RepairPlannerMode
from backend.app.schemas.retrieval import (
    RetrievalResult,
    _normalize_strategy,
    _validate_non_empty_query,
)


class WorkflowStatus(StrEnum):
    """Supported execution statuses for the Phase 12 Evidence-Repair state machine."""

    STARTED = "started"
    RETRIEVING = "retrieving"
    INSPECTING = "inspecting"
    DIAGNOSING = "diagnosing"
    PLANNING = "planning"
    EXECUTING_REPAIR = "executing_repair"
    VERIFYING = "verifying"
    GENERATING = "generating"
    COMPLETED = "completed"
    ABSTAINED = "abstained"
    BUDGET_EXHAUSTED = "budget_exhausted"
    FAILED = "failed"


TERMINAL_WORKFLOW_STATUSES: frozenset[WorkflowStatus] = frozenset(
    {
        WorkflowStatus.COMPLETED,
        WorkflowStatus.ABSTAINED,
        WorkflowStatus.BUDGET_EXHAUSTED,
        WorkflowStatus.FAILED,
    }
)

ALLOWED_WORKFLOW_TRANSITIONS: dict[WorkflowStatus, frozenset[WorkflowStatus]] = {
    WorkflowStatus.STARTED: frozenset(
        {WorkflowStatus.RETRIEVING, WorkflowStatus.FAILED}
    ),
    WorkflowStatus.RETRIEVING: frozenset(
        {WorkflowStatus.INSPECTING, WorkflowStatus.FAILED}
    ),
    WorkflowStatus.INSPECTING: frozenset(
        {WorkflowStatus.GENERATING, WorkflowStatus.DIAGNOSING, WorkflowStatus.FAILED}
    ),
    WorkflowStatus.DIAGNOSING: frozenset(
        {WorkflowStatus.PLANNING, WorkflowStatus.GENERATING, WorkflowStatus.FAILED}
    ),
    WorkflowStatus.PLANNING: frozenset(
        {WorkflowStatus.EXECUTING_REPAIR, WorkflowStatus.GENERATING, WorkflowStatus.FAILED}
    ),
    WorkflowStatus.EXECUTING_REPAIR: frozenset(
        {WorkflowStatus.VERIFYING, WorkflowStatus.GENERATING, WorkflowStatus.FAILED}
    ),
    WorkflowStatus.VERIFYING: frozenset(
        {
            WorkflowStatus.GENERATING,
            WorkflowStatus.PLANNING,
            WorkflowStatus.DIAGNOSING,
            WorkflowStatus.FAILED,
        }
    ),
    WorkflowStatus.GENERATING: frozenset(
        {
            WorkflowStatus.COMPLETED,
            WorkflowStatus.ABSTAINED,
            WorkflowStatus.BUDGET_EXHAUSTED,
            WorkflowStatus.FAILED,
        }
    ),
    WorkflowStatus.COMPLETED: frozenset(),
    WorkflowStatus.ABSTAINED: frozenset(),
    WorkflowStatus.BUDGET_EXHAUSTED: frozenset(),
    WorkflowStatus.FAILED: frozenset(),
}


class InvalidWorkflowTransitionError(ValueError):
    """Raised when a workflow attempts an unsupported status transition."""


def validate_workflow_transition(
    current: WorkflowStatus,
    target: WorkflowStatus,
) -> WorkflowStatus:
    """Validate and return ``target`` if ``current -> target`` is permitted."""
    allowed = ALLOWED_WORKFLOW_TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        allowed_str = ", ".join(sorted(s.value for s in allowed)) or "none (terminal state)"
        raise InvalidWorkflowTransitionError(
            f"Invalid workflow transition '{current.value}' -> '{target.value}'. "
            f"Allowed from '{current.value}': {allowed_str}."
        )
    return target


class MinimalBudgetState(BaseModel):
    """Phase 12 hard execution bounds and observed call counters (expanded in Phase 14)."""

    max_repair_attempts: int = Field(ge=1)
    max_llm_calls: int = Field(ge=1)
    repair_attempts_used: int = Field(default=0, ge=0)
    llm_calls_used: int = Field(default=0, ge=0)
    retrieval_calls_used: int = Field(default=0, ge=0)
    reranking_calls_used: int = Field(default=0, ge=0)
    total_duration_ms: float = Field(default=0.0, ge=0.0)

    @computed_field
    @property
    def remaining_attempts(self) -> int:
        """Return remaining repair attempts allowed under the hard limit."""
        return max(0, self.max_repair_attempts - self.repair_attempts_used)

    @computed_field
    @property
    def remaining_llm_calls(self) -> int:
        """Return remaining Ollama LLM calls allowed under the hard limit."""
        return max(0, self.max_llm_calls - self.llm_calls_used)


class PreliminaryVerificationResult(BaseModel):
    """Phase 12 before/after evidence comparison summary (upgraded in Phase 13)."""

    improved: bool
    improvement_score: float
    previous_coverage: float = Field(ge=0.0, le=1.0)
    new_coverage: float = Field(ge=0.0, le=1.0)
    previous_relevance: float = Field(ge=0.0, le=1.0)
    new_relevance: float = Field(ge=0.0, le=1.0)
    new_supporting_chunk_ids: list[str] = Field(default_factory=list)
    removed_chunk_ids: list[str] = Field(default_factory=list)
    decision: Literal["accept", "reject", "continue"]
    explanation: str
    is_preliminary: bool = True


class RepairAttemptRecord(BaseModel):
    """Full record of one diagnosis -> plan -> execute -> verify repair iteration."""

    attempt_number: int = Field(ge=1)
    diagnosis: FailureDiagnosis
    repair_plan: RepairPlan
    execution_result: RepairExecutionResult
    verification_result: PreliminaryVerificationResult
    accepted: bool
    duration_ms: float = Field(ge=0.0)


class WorkflowState(BaseModel):
    """Central mutable state tracked by AgenticOrchestrator across all 11 steps."""

    workflow_id: str
    original_query: str
    current_query: str
    initial_results: list[RetrievalResult] = Field(default_factory=list)
    current_results: list[RetrievalResult] = Field(default_factory=list)
    inspection_history: list[EvidenceInspectionResult] = Field(default_factory=list)
    diagnosis_history: list[FailureDiagnosis] = Field(default_factory=list)
    repair_attempts: list[RepairAttemptRecord] = Field(default_factory=list)
    verification_history: list[PreliminaryVerificationResult] = Field(default_factory=list)
    accepted_chunk_ids: list[str] = Field(default_factory=list)
    current_iteration: int = Field(default=0, ge=0)
    maximum_iterations: int = Field(ge=1)
    workflow_status: WorkflowStatus = WorkflowStatus.STARTED
    budget_state: MinimalBudgetState

    # Runtime retrieval context shared cleanly with RepairPlanner & RepairExecutor
    document_collection: str | None = None
    current_strategy: str = "hybrid"
    top_k: int = Field(default=5, gt=0)
    initial_top_k: int | None = None
    dense_weight: float | None = None
    bm25_weight: float | None = None
    rrf_constant: int | None = None
    reranked: bool = False
    error_message: str | None = None

    def transition_to(self, next_status: WorkflowStatus) -> WorkflowStatus:
        """Validate and apply a workflow status transition."""
        validated = validate_workflow_transition(self.workflow_status, next_status)
        self.workflow_status = validated
        return validated


class AgenticAnswerRequest(BaseModel):
    """Request payload for ``POST /agentic/answer``."""

    model_config = ConfigDict(populate_by_name=True)

    query: str
    retrieval_strategy: str = Field(
        default="hybrid",
        validation_alias=AliasChoices("retrieval_strategy", "strategy"),
    )
    top_k: int | None = Field(default=None, gt=0)
    enable_reranking: bool | None = Field(
        default=None,
        validation_alias=AliasChoices("enable_reranking", "rerank"),
    )
    enable_repair: bool = True
    initial_top_k: int | None = Field(default=None, gt=0)
    dense_weight: float | None = Field(default=None, ge=0.0)
    bm25_weight: float | None = Field(default=None, ge=0.0)
    rrf_constant: int | None = Field(default=None, gt=0)
    inspection_mode: InspectionMode | None = None
    diagnosis_mode: DiagnosisMode | None = None
    diagnosis_policy: DiagnosisPolicy | None = None
    planner_mode: RepairPlannerMode | None = None
    document_collection: str | None = None
    use_extractive_fallback: bool = True

    @field_validator("query")
    @classmethod
    def validate_non_empty_query(cls, value: str) -> str:
        """Reject empty or whitespace-only queries."""
        return _validate_non_empty_query(value)

    @field_validator("retrieval_strategy")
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

    @field_validator("planner_mode", mode="before")
    @classmethod
    def normalize_planner_mode(cls, value: str | None) -> str | None:
        """Normalize and validate optional planner_mode override."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("planner_mode must be a string.")
        return validate_repair_planner_mode(value)

    @model_validator(mode="after")
    def validate_weights_not_both_zero(self) -> "AgenticAnswerRequest":
        """Reject explicit weights when both dense_weight and bm25_weight are zero."""
        if self.dense_weight is not None and self.bm25_weight is not None:
            validate_hybrid_weights(self.dense_weight, self.bm25_weight)
        return self


class AgenticAnswerResponse(BaseModel):
    """Complete Evidence-Repair workflow result returned by ``POST /agentic/answer``."""

    workflow_id: str
    query: str
    current_query: str
    final_answer: str
    citations: list[SourceCitation] = Field(default_factory=list)
    accepted_evidence: list[RetrievalResult] = Field(default_factory=list)
    initial_evidence: list[RetrievalResult] = Field(default_factory=list)
    inspection_result: EvidenceInspectionResult | None = None
    diagnosis: FailureDiagnosis | None = None
    repair_attempts: list[RepairAttemptRecord] = Field(default_factory=list)
    verification_results: list[PreliminaryVerificationResult] = Field(default_factory=list)
    workflow_status: WorkflowStatus
    budget_summary: dict[str, Any] = Field(default_factory=dict)
    abstention_reason: str | None = None
    generation_model: str | None = None
    fallback_used: bool = False
    error_message: str | None = None
    total_duration_ms: float = Field(default=0.0, ge=0.0)


class WorkflowSummary(BaseModel):
    """Summary metadata for a stored workflow in ``GET /agentic/workflows``."""

    workflow_id: str
    original_query: str
    workflow_status: str
    document_collection: str | None = None
    started_at: datetime
    ended_at: datetime | None = None
    repair_attempt_count: int = Field(default=0, ge=0)
    abstention_reason: str | None = None
    error_message: str | None = None


class WorkflowListResponse(BaseModel):
    """Response payload for ``GET /agentic/workflows``."""

    workflows: list[WorkflowSummary]
    total: int = Field(ge=0)


class WorkflowDetailResponse(BaseModel):
    """Full persisted workflow record returned by ``GET /agentic/workflows/{id}``."""

    workflow_id: str
    original_query: str
    current_query: str
    workflow_status: str
    document_collection: str | None = None
    started_at: datetime
    ended_at: datetime | None = None
    configuration: dict[str, Any] = Field(default_factory=dict)
    initial_retrieval: list[dict[str, Any]] = Field(default_factory=list)
    accepted_evidence: list[dict[str, Any]] = Field(default_factory=list)
    inspection_result: dict[str, Any] | None = None
    inspection_history: list[dict[str, Any]] = Field(default_factory=list)
    diagnosis: dict[str, Any] | None = None
    diagnosis_history: list[dict[str, Any]] = Field(default_factory=list)
    verification_results: list[dict[str, Any]] = Field(default_factory=list)
    repair_attempts: list[dict[str, Any]] = Field(default_factory=list)
    final_answer: str | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    final_source_chunk_ids: list[str] = Field(default_factory=list)
    budget_summary: dict[str, Any] = Field(default_factory=dict)
    abstention_reason: str | None = None
    error_message: str | None = None


class WorkflowStepResponse(BaseModel):
    """One chronological step inside ``GET /agentic/workflows/{id}/trace``."""

    step_index: int
    step_name: str
    status: str
    input_payload: dict[str, Any] = Field(default_factory=dict)
    output_payload: dict[str, Any] = Field(default_factory=dict)
    duration_ms: float = 0.0
    error_message: str | None = None
    created_at: datetime


class WorkflowTraceResponse(BaseModel):
    """Chronological execution trace returned by ``GET /agentic/workflows/{id}/trace``."""

    workflow_id: str
    original_query: str
    workflow_status: str
    started_at: datetime
    ended_at: datetime | None = None
    steps: list[WorkflowStepResponse] = Field(default_factory=list)
    repair_attempts: list[dict[str, Any]] = Field(default_factory=list)
    budget_summary: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None
