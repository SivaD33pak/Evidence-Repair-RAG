"""Phase 14 Budget Controller: hard limits, observed usage tracking, and cost scoring.

Strictly separates directly observed computational usage (calls, candidates, wall-clock
duration, and Ollama token counts only when reported) from the normalized internal
estimated cost score (never presented as real monetary expenditure).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.app.config import Settings, get_settings
from backend.app.schemas.budget import (
    BudgetDecision,
    BudgetState,
    BudgetSummary,
    UsageRecord,
)
from backend.app.schemas.diagnosis import RepairActionType

_REPAIR_ACTION_VALUES: frozenset[str] = frozenset(a.value for a in RepairActionType)
_CANDIDATE_RETRIEVING_ACTIONS: frozenset[str] = frozenset(
    {
        "initial_retrieval",
        "retrieval",
        "diagnostic_probes",
        RepairActionType.QUERY_REWRITING.value,
        RepairActionType.QUERY_EXPANSION.value,
        RepairActionType.STRATEGY_SWITCH.value,
        RepairActionType.CANDIDATE_POOL_EXPANSION.value,
        RepairActionType.ADJACENT_CHUNK_RETRIEVAL.value,
        RepairActionType.QUERY_DECOMPOSITION.value,
        RepairActionType.BROADER_RETRIEVAL.value,
    }
)
_LLM_REQUIRED_ACTIONS: frozenset[str] = frozenset(
    {
        "inspect_evidence_llm",
        "verify_evidence_llm",
        "diagnose_failure_llm",
        "plan_repair_llm",
        "generate_answer_llm",
        RepairActionType.QUERY_REWRITING.value,
    }
)


def extract_ollama_token_usage(raw_json: Any) -> tuple[int | None, int | None]:
    """Extract observed Ollama ``prompt_eval_count`` and ``eval_count`` if present.

    Returns ``(None, None)`` when Ollama does not expose token statistics; never
    estimates or invents token counts.
    """
    if not isinstance(raw_json, Mapping):
        return None, None

    raw_in = raw_json.get("prompt_eval_count")
    raw_out = raw_json.get("eval_count")

    input_tokens = (
        int(raw_in)
        if isinstance(raw_in, int) and not isinstance(raw_in, bool) and raw_in >= 0
        else None
    )
    output_tokens = (
        int(raw_out)
        if isinstance(raw_out, int) and not isinstance(raw_out, bool) and raw_out >= 0
        else None
    )
    return input_tokens, output_tokens


class BudgetController:
    """Enforces configurable workflow resource limits and tracks computational usage."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        enabled: bool = True,
    ) -> None:
        self.settings = get_settings() if settings is None else settings
        self.enabled = enabled

    def create_initial_state(self) -> BudgetState:
        """Create a fresh BudgetState initialized from configured limits."""
        return BudgetState(
            max_repair_attempts=self.settings.max_repair_attempts,
            max_llm_calls=self.settings.max_llm_calls,
            max_query_rewrites=self.settings.max_query_rewrites,
            max_decomposition_calls=self.settings.max_decomposition_calls,
            max_candidate_chunks=self.settings.max_candidate_chunks,
            max_workflow_duration_seconds=self.settings.max_workflow_duration_seconds,
            max_context_tokens=self.settings.max_context_tokens,
            max_generation_tokens=self.settings.max_generation_tokens,
        )

    def _effective_duration(
        self,
        budget_state: BudgetState,
        elapsed_seconds: float | None = None,
    ) -> float:
        """Return current wall-clock duration in seconds."""
        if elapsed_seconds is None:
            return budget_state.total_duration_seconds
        return max(budget_state.total_duration_seconds, max(0.0, float(elapsed_seconds)))

    def _remaining_budget_dict(
        self,
        budget_state: BudgetState,
        *,
        elapsed_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Compute remaining budget across every tracked resource limit."""
        effective_elapsed = self._effective_duration(budget_state, elapsed_seconds)
        remaining_duration = round(
            max(0.0, budget_state.max_workflow_duration_seconds - effective_elapsed),
            4,
        )
        return {
            "repair_attempts": budget_state.remaining_attempts,
            "llm_calls": budget_state.remaining_llm_calls,
            "query_rewrites": budget_state.remaining_query_rewrites,
            "decomposition_calls": budget_state.remaining_decomposition_calls,
            "candidate_chunks": budget_state.remaining_candidate_chunks,
            "duration_seconds": remaining_duration,
            "context_tokens": budget_state.remaining_context_tokens,
            "generation_tokens": budget_state.remaining_generation_tokens,
        }

    def estimate_action_cost(
        self,
        action: str,
        *,
        action_parameters: Mapping[str, Any] | None = None,
        use_rerank: bool = False,
        use_llm: bool | None = None,
        subquestion_count: int | None = None,
        estimated_tokens: int = 0,
    ) -> float:
        """Compute normalized internal cost estimate for a candidate operation."""
        action_key = action.strip().lower()
        params = action_parameters or {}
        retrieval_calls = 0
        reranking_calls = 0
        llm_calls = 0

        if action_key in ("initial_retrieval", "retrieval"):
            retrieval_calls = 1
            reranking_calls = 1 if use_rerank else 0
        elif action_key == "diagnostic_probes":
            retrieval_calls = 2
        elif action_key in _LLM_REQUIRED_ACTIONS:
            llm_calls = 1
            if action_key == RepairActionType.QUERY_REWRITING.value:
                retrieval_calls = 1
                reranking_calls = 1 if use_rerank else 0
        elif action_key == RepairActionType.ADJACENT_CHUNK_RETRIEVAL.value:
            retrieval_calls = 0
        elif action_key == RepairActionType.RERANKING.value:
            retrieval_calls = 1 if bool(params.get("expand_before_rerank", False)) else 0
            reranking_calls = 1
        elif action_key == RepairActionType.QUERY_DECOMPOSITION.value:
            resolved_subq = (
                subquestion_count
                if subquestion_count is not None
                else int(params.get("max_subquestions") or self.settings.max_subquestions)
            )
            resolved_subq = max(1, resolved_subq)
            llm_enabled = (
                bool(params.get("use_llm", self.settings.repair_llm_enabled))
                if use_llm is None
                else bool(use_llm)
            )
            retrieval_calls = resolved_subq
            reranking_calls = resolved_subq if use_rerank else 0
            llm_calls = 1 if llm_enabled else 0
        elif action_key in (
            RepairActionType.QUERY_EXPANSION.value,
            RepairActionType.STRATEGY_SWITCH.value,
            RepairActionType.CANDIDATE_POOL_EXPANSION.value,
            RepairActionType.BROADER_RETRIEVAL.value,
        ):
            retrieval_calls = 1
            reranking_calls = 1 if use_rerank else 0

        cost = (
            self.settings.budget_retrieval_weight * retrieval_calls
            + self.settings.budget_reranking_weight * reranking_calls
            + self.settings.budget_llm_weight * llm_calls
            + self.settings.budget_token_weight * max(0, int(estimated_tokens))
        )
        return round(cost, 4)

    def can_execute(
        self,
        action: str,
        budget_state: BudgetState,
        *,
        action_parameters: Mapping[str, Any] | None = None,
        candidate_chunks_requested: int | None = None,
        projected_context_tokens: int | None = None,
        elapsed_seconds: float | None = None,
        use_rerank: bool = False,
    ) -> BudgetDecision:
        """Check whether ``action`` is allowed under all configured budget limits."""
        action_key = action.strip().lower()
        params = action_parameters or {}
        effective_elapsed = self._effective_duration(budget_state, elapsed_seconds)
        remaining = self._remaining_budget_dict(
            budget_state, elapsed_seconds=effective_elapsed
        )
        estimated_cost = self.estimate_action_cost(
            action_key,
            action_parameters=params,
            use_rerank=use_rerank,
        )

        if not self.enabled:
            return BudgetDecision(
                allowed=True,
                reason="Budget enforcement disabled (ablation mode).",
                estimated_cost=estimated_cost,
                remaining_budget=remaining,
                action=action_key,
            )

        def _deny(reason: str, blocked_by: str) -> BudgetDecision:
            return BudgetDecision(
                allowed=False,
                reason=reason,
                estimated_cost=estimated_cost,
                remaining_budget=remaining,
                action=action_key,
                blocked_by=blocked_by,
            )

        if effective_elapsed >= budget_state.max_workflow_duration_seconds:
            return _deny(
                f"MAX_WORKFLOW_DURATION_SECONDS ({budget_state.max_workflow_duration_seconds:g}s) "
                f"reached (elapsed {effective_elapsed:.2f}s).",
                "max_workflow_duration_seconds",
            )

        if (
            action_key in _REPAIR_ACTION_VALUES
            and budget_state.repair_attempts >= budget_state.max_repair_attempts
        ):
            return _deny(
                f"MAX_REPAIR_ATTEMPTS ({budget_state.max_repair_attempts}) reached.",
                "max_repair_attempts",
            )

        decomp_uses_llm = (
            action_key == RepairActionType.QUERY_DECOMPOSITION.value
            and bool(params.get("use_llm", self.settings.repair_llm_enabled))
        )
        requires_llm = action_key in _LLM_REQUIRED_ACTIONS or decomp_uses_llm
        if requires_llm:
            if budget_state.llm_calls >= budget_state.max_llm_calls:
                return _deny(
                    f"MAX_LLM_CALLS ({budget_state.max_llm_calls}) reached for '{action_key}'.",
                    "max_llm_calls",
                )
            if (
                budget_state.input_tokens is not None
                and budget_state.input_tokens >= budget_state.max_context_tokens
            ):
                return _deny(
                    f"MAX_CONTEXT_TOKENS ({budget_state.max_context_tokens}) reached.",
                    "max_context_tokens",
                )
            if projected_context_tokens is not None:
                projected_total = (budget_state.input_tokens or 0) + max(
                    0, projected_context_tokens
                )
                if projected_total > budget_state.max_context_tokens:
                    return _deny(
                        f"Projected context tokens ({projected_total}) exceed "
                        f"MAX_CONTEXT_TOKENS ({budget_state.max_context_tokens}).",
                        "max_context_tokens",
                    )
            if (
                budget_state.output_tokens is not None
                and budget_state.output_tokens >= budget_state.max_generation_tokens
            ):
                return _deny(
                    f"MAX_GENERATION_TOKENS ({budget_state.max_generation_tokens}) reached.",
                    "max_generation_tokens",
                )

        if (
            action_key == RepairActionType.QUERY_REWRITING.value
            and budget_state.query_rewriting_calls >= budget_state.max_query_rewrites
        ):
            return _deny(
                f"MAX_QUERY_REWRITES ({budget_state.max_query_rewrites}) reached.",
                "max_query_rewrites",
            )

        if (
            action_key == RepairActionType.QUERY_DECOMPOSITION.value
            and budget_state.decomposition_calls >= budget_state.max_decomposition_calls
        ):
            return _deny(
                f"MAX_DECOMPOSITION_CALLS ({budget_state.max_decomposition_calls}) reached.",
                "max_decomposition_calls",
            )

        retrieves_candidates = action_key in _CANDIDATE_RETRIEVING_ACTIONS or (
            action_key == RepairActionType.RERANKING.value
            and bool(params.get("expand_before_rerank", False))
        )
        if retrieves_candidates:
            if budget_state.retrieved_candidate_count >= budget_state.max_candidate_chunks:
                return _deny(
                    f"MAX_CANDIDATE_CHUNKS ({budget_state.max_candidate_chunks}) reached.",
                    "max_candidate_chunks",
                )
            if (
                candidate_chunks_requested is not None
                and candidate_chunks_requested > 0
                and budget_state.retrieved_candidate_count + candidate_chunks_requested
                > budget_state.max_candidate_chunks
            ):
                return _deny(
                    f"Requested {candidate_chunks_requested} candidate chunk(s) would exceed "
                    f"MAX_CANDIDATE_CHUNKS ({budget_state.max_candidate_chunks}, "
                    f"used {budget_state.retrieved_candidate_count}).",
                    "max_candidate_chunks",
                )

        return BudgetDecision(
            allowed=True,
            reason="Within configured workflow budget.",
            estimated_cost=estimated_cost,
            remaining_budget=remaining,
            action=action_key,
        )

    def record_usage(
        self,
        action: str,
        usage: UsageRecord,
        budget_state: BudgetState,
    ) -> BudgetState:
        """Record observed computational usage onto ``budget_state`` and return it."""
        _ = action
        budget_state.repair_attempts += usage.repair_attempts
        budget_state.retrieval_calls += usage.retrieval_calls
        budget_state.reranking_calls += usage.reranking_calls
        budget_state.llm_calls += usage.llm_calls
        budget_state.query_rewriting_calls += usage.query_rewriting_calls
        budget_state.decomposition_calls += usage.decomposition_calls
        budget_state.inspection_calls += usage.inspection_calls
        budget_state.verification_calls += usage.verification_calls
        budget_state.retrieved_candidate_count += usage.retrieved_candidate_count

        if usage.input_tokens is not None:
            budget_state.input_tokens = (budget_state.input_tokens or 0) + usage.input_tokens
        if usage.output_tokens is not None:
            budget_state.output_tokens = (budget_state.output_tokens or 0) + usage.output_tokens
        if usage.duration_seconds > 0.0:
            budget_state.total_duration_seconds = round(
                budget_state.total_duration_seconds + usage.duration_seconds,
                4,
            )
        return budget_state

    def compute_estimated_internal_cost(self, budget_state: BudgetState) -> float:
        """Compute normalized internal cost score using configured weights."""
        observed_tokens = (
            (budget_state.input_tokens or 0) + (budget_state.output_tokens or 0)
            if budget_state.tokens_available
            else 0
        )
        score = (
            self.settings.budget_retrieval_weight * budget_state.retrieval_calls
            + self.settings.budget_reranking_weight * budget_state.reranking_calls
            + self.settings.budget_llm_weight * budget_state.llm_calls
            + self.settings.budget_token_weight * observed_tokens
        )
        return round(score, 4)

    def get_remaining_budget(
        self,
        budget_state: BudgetState,
        *,
        elapsed_seconds: float | None = None,
    ) -> BudgetSummary:
        """Build a full BudgetSummary separating actual usage from estimated cost."""
        effective_elapsed = round(
            self._effective_duration(budget_state, elapsed_seconds),
            4,
        )
        if elapsed_seconds is not None and effective_elapsed > budget_state.total_duration_seconds:
            budget_state.total_duration_seconds = effective_elapsed

        initial_budget = {
            "max_repair_attempts": budget_state.max_repair_attempts,
            "max_llm_calls": budget_state.max_llm_calls,
            "max_query_rewrites": budget_state.max_query_rewrites,
            "max_decomposition_calls": budget_state.max_decomposition_calls,
            "max_candidate_chunks": budget_state.max_candidate_chunks,
            "max_workflow_duration_seconds": budget_state.max_workflow_duration_seconds,
            "max_context_tokens": budget_state.max_context_tokens,
            "max_generation_tokens": budget_state.max_generation_tokens,
        }
        consumed_budget = {
            "repair_attempts": budget_state.repair_attempts,
            "retrieval_calls": budget_state.retrieval_calls,
            "reranking_calls": budget_state.reranking_calls,
            "llm_calls": budget_state.llm_calls,
            "query_rewriting_calls": budget_state.query_rewriting_calls,
            "decomposition_calls": budget_state.decomposition_calls,
            "inspection_calls": budget_state.inspection_calls,
            "verification_calls": budget_state.verification_calls,
            "retrieved_candidate_count": budget_state.retrieved_candidate_count,
            "input_tokens": budget_state.input_tokens,
            "output_tokens": budget_state.output_tokens,
            "total_duration_seconds": effective_elapsed,
        }
        remaining_budget = self._remaining_budget_dict(
            budget_state, elapsed_seconds=effective_elapsed
        )
        cost_weights = {
            "retrieval_weight": self.settings.budget_retrieval_weight,
            "reranking_weight": self.settings.budget_reranking_weight,
            "llm_weight": self.settings.budget_llm_weight,
            "token_weight": self.settings.budget_token_weight,
        }
        estimated_cost = self.compute_estimated_internal_cost(budget_state)
        tokens_available = budget_state.tokens_available

        return BudgetSummary(
            initial_budget=initial_budget,
            consumed_budget=consumed_budget,
            remaining_budget=remaining_budget,
            repair_attempts=budget_state.repair_attempts,
            retrieval_calls=budget_state.retrieval_calls,
            reranking_calls=budget_state.reranking_calls,
            llm_calls=budget_state.llm_calls,
            query_rewriting_calls=budget_state.query_rewriting_calls,
            decomposition_calls=budget_state.decomposition_calls,
            inspection_calls=budget_state.inspection_calls,
            verification_calls=budget_state.verification_calls,
            retrieved_candidate_count=budget_state.retrieved_candidate_count,
            input_tokens=budget_state.input_tokens,
            output_tokens=budget_state.output_tokens,
            total_tokens=budget_state.total_tokens,
            tokens_available=tokens_available,
            token_status="observed" if tokens_available else "unavailable",
            total_duration=effective_elapsed,
            total_duration_seconds=effective_elapsed,
            estimated_internal_cost=estimated_cost,
            cost_weights=cost_weights,
            max_repair_attempts=budget_state.max_repair_attempts,
            max_llm_calls=budget_state.max_llm_calls,
            repair_attempts_used=budget_state.repair_attempts,
            llm_calls_used=budget_state.llm_calls,
            retrieval_calls_used=budget_state.retrieval_calls,
            reranking_calls_used=budget_state.reranking_calls,
            total_duration_ms=round(effective_elapsed * 1000.0, 2),
        )


def can_execute(
    action: str,
    budget_state: BudgetState,
    *,
    settings: Settings | None = None,
    action_parameters: Mapping[str, Any] | None = None,
    candidate_chunks_requested: int | None = None,
    projected_context_tokens: int | None = None,
    elapsed_seconds: float | None = None,
    use_rerank: bool = False,
) -> BudgetDecision:
    """Module-level Phase 14 entry point delegating to BudgetController.can_execute."""
    return BudgetController(settings=settings).can_execute(
        action,
        budget_state,
        action_parameters=action_parameters,
        candidate_chunks_requested=candidate_chunks_requested,
        projected_context_tokens=projected_context_tokens,
        elapsed_seconds=elapsed_seconds,
        use_rerank=use_rerank,
    )


def record_usage(
    action: str,
    usage: UsageRecord,
    budget_state: BudgetState,
    *,
    settings: Settings | None = None,
) -> BudgetState:
    """Module-level Phase 14 entry point delegating to BudgetController.record_usage."""
    return BudgetController(settings=settings).record_usage(action, usage, budget_state)


def get_remaining_budget(
    budget_state: BudgetState,
    *,
    settings: Settings | None = None,
    elapsed_seconds: float | None = None,
) -> BudgetSummary:
    """Module-level Phase 14 entry point delegating to BudgetController.get_remaining_budget."""
    return BudgetController(settings=settings).get_remaining_budget(
        budget_state,
        elapsed_seconds=elapsed_seconds,
    )
