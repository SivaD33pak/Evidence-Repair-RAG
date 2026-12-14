"""Pydantic schemas for Phase 14 budget limits, usage tracking, and cost summaries."""

from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field


class UsageRecord(BaseModel):
    """Observed computational usage emitted by one executed workflow operation.

    ``input_tokens`` and ``output_tokens`` remain ``None`` whenever Ollama is not
    called or does not report token counts; they are never fabricated.
    """

    retrieval_calls: int = Field(default=0, ge=0)
    reranking_calls: int = Field(default=0, ge=0)
    llm_calls: int = Field(default=0, ge=0)
    repair_attempts: int = Field(default=0, ge=0)
    query_rewriting_calls: int = Field(default=0, ge=0)
    decomposition_calls: int = Field(default=0, ge=0)
    inspection_calls: int = Field(default=0, ge=0)
    verification_calls: int = Field(default=0, ge=0)
    retrieved_candidate_count: int = Field(default=0, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    duration_seconds: float = Field(default=0.0, ge=0.0)


class BudgetState(BaseModel):
    """Mutable workflow budget limits and observed resource usage counters."""

    max_repair_attempts: int = Field(default=3, ge=1)
    max_llm_calls: int = Field(default=6, ge=1)
    max_query_rewrites: int = Field(default=2, ge=0)
    max_decomposition_calls: int = Field(default=1, ge=0)
    max_candidate_chunks: int = Field(default=80, ge=1)
    max_workflow_duration_seconds: float = Field(default=180.0, gt=0.0)
    max_context_tokens: int = Field(default=4096, ge=1)
    max_generation_tokens: int = Field(default=1024, ge=1)

    repair_attempts: int = Field(default=0, ge=0)
    retrieval_calls: int = Field(default=0, ge=0)
    reranking_calls: int = Field(default=0, ge=0)
    llm_calls: int = Field(default=0, ge=0)
    query_rewriting_calls: int = Field(default=0, ge=0)
    decomposition_calls: int = Field(default=0, ge=0)
    inspection_calls: int = Field(default=0, ge=0)
    verification_calls: int = Field(default=0, ge=0)
    retrieved_candidate_count: int = Field(default=0, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_duration_seconds: float = Field(default=0.0, ge=0.0)

    @computed_field
    @property
    def remaining_attempts(self) -> int:
        """Return remaining repair attempts allowed under MAX_REPAIR_ATTEMPTS."""
        return max(0, self.max_repair_attempts - self.repair_attempts)

    @computed_field
    @property
    def remaining_llm_calls(self) -> int:
        """Return remaining Ollama LLM calls allowed under MAX_LLM_CALLS."""
        return max(0, self.max_llm_calls - self.llm_calls)

    @computed_field
    @property
    def remaining_query_rewrites(self) -> int:
        """Return remaining query rewriting calls allowed under MAX_QUERY_REWRITES."""
        return max(0, self.max_query_rewrites - self.query_rewriting_calls)

    @computed_field
    @property
    def remaining_decomposition_calls(self) -> int:
        """Return remaining decomposition calls allowed under MAX_DECOMPOSITION_CALLS."""
        return max(0, self.max_decomposition_calls - self.decomposition_calls)

    @computed_field
    @property
    def remaining_candidate_chunks(self) -> int:
        """Return remaining candidate chunk budget under MAX_CANDIDATE_CHUNKS."""
        return max(0, self.max_candidate_chunks - self.retrieved_candidate_count)

    @computed_field
    @property
    def remaining_duration_seconds(self) -> float:
        """Return remaining wall-clock workflow budget in seconds."""
        return round(max(0.0, self.max_workflow_duration_seconds - self.total_duration_seconds), 4)

    @computed_field
    @property
    def remaining_context_tokens(self) -> int:
        """Return remaining context token budget when observed, else full limit."""
        if self.input_tokens is None:
            return self.max_context_tokens
        return max(0, self.max_context_tokens - self.input_tokens)

    @computed_field
    @property
    def remaining_generation_tokens(self) -> int:
        """Return remaining generation token budget when observed, else full limit."""
        if self.output_tokens is None:
            return self.max_generation_tokens
        return max(0, self.max_generation_tokens - self.output_tokens)

    @computed_field
    @property
    def tokens_available(self) -> bool:
        """Whether at least one Ollama call reported real token counts."""
        return self.input_tokens is not None or self.output_tokens is not None

    @computed_field
    @property
    def total_tokens(self) -> int | None:
        """Total observed tokens when reported by Ollama, else None."""
        if not self.tokens_available:
            return None
        return (self.input_tokens or 0) + (self.output_tokens or 0)

    # Backward-compatible Phase 12/13 computed fields
    @computed_field
    @property
    def repair_attempts_used(self) -> int:
        """Backward-compatible alias for ``repair_attempts``."""
        return self.repair_attempts

    @computed_field
    @property
    def llm_calls_used(self) -> int:
        """Backward-compatible alias for ``llm_calls``."""
        return self.llm_calls

    @computed_field
    @property
    def retrieval_calls_used(self) -> int:
        """Backward-compatible alias for ``retrieval_calls``."""
        return self.retrieval_calls

    @computed_field
    @property
    def reranking_calls_used(self) -> int:
        """Backward-compatible alias for ``reranking_calls``."""
        return self.reranking_calls

    @computed_field
    @property
    def total_duration_ms(self) -> float:
        """Total elapsed workflow duration in milliseconds."""
        return round(self.total_duration_seconds * 1000.0, 2)


class BudgetDecision(BaseModel):
    """Result of ``BudgetController.can_execute`` before an expensive operation."""

    allowed: bool
    reason: str
    estimated_cost: float = Field(ge=0.0)
    remaining_budget: dict[str, Any] = Field(default_factory=dict)
    action: str = ""
    blocked_by: str | None = None


class BudgetSummary(BaseModel):
    """Complete budget report persisted in SQLite and returned in API responses.

    Separates observed computational usage from the normalized ``estimated_internal_cost``
    score (which is never real monetary expenditure).
    """

    initial_budget: dict[str, Any]
    consumed_budget: dict[str, Any]
    remaining_budget: dict[str, Any]

    repair_attempts: int = Field(ge=0)
    retrieval_calls: int = Field(ge=0)
    reranking_calls: int = Field(ge=0)
    llm_calls: int = Field(ge=0)
    query_rewriting_calls: int = Field(default=0, ge=0)
    decomposition_calls: int = Field(default=0, ge=0)
    inspection_calls: int = Field(default=0, ge=0)
    verification_calls: int = Field(default=0, ge=0)
    retrieved_candidate_count: int = Field(default=0, ge=0)

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    tokens_available: bool = False
    token_status: Literal["observed", "unavailable"] = "unavailable"

    total_duration: float = Field(ge=0.0)
    total_duration_seconds: float = Field(ge=0.0)
    estimated_internal_cost: float = Field(ge=0.0)
    cost_weights: dict[str, float] = Field(default_factory=dict)
    cost_note: str = (
        "Normalized internal cost score from configured weights; not real monetary spend."
    )

    # Backward-compatible Phase 12/13 summary keys
    max_repair_attempts: int = Field(ge=1)
    max_llm_calls: int = Field(ge=1)
    repair_attempts_used: int = Field(ge=0)
    llm_calls_used: int = Field(ge=0)
    retrieval_calls_used: int = Field(ge=0)
    reranking_calls_used: int = Field(ge=0)
    total_duration_ms: float = Field(ge=0.0)
