"""Central Phase 12 Agentic Orchestrator implementing the 11-step Evidence-Repair loop.

Coordinates RetrievalService, EvidenceInspector, FailureDiagnoser, RepairPlanner,
RepairExecutor, and GenerationService without allowing components to call each other
directly. Enforces minimal hard execution bounds (MAX_REPAIR_ATTEMPTS, MAX_LLM_CALLS)
and persists complete chronological traces to SQLite via WorkflowLogger.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.schemas.agentic import (
    AgenticAnswerRequest,
    AgenticAnswerResponse,
    MinimalBudgetState,
    PreliminaryVerificationResult,
    RepairAttemptRecord,
    WorkflowState,
    WorkflowStatus,
)
from backend.app.schemas.diagnosis import RepairActionType
from backend.app.schemas.evidence import EvidenceInspectionResult, InspectionMode
from backend.app.schemas.generation import GenerationResponse, SourceCitation
from backend.app.schemas.repair import RepairExecutionResult
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.diagnostic_probes import collect_read_only_diagnostic_context
from backend.app.services.evidence_inspector import EvidenceInspector
from backend.app.services.failure_diagnoser import FailureDiagnoser
from backend.app.services.generation_service import (
    GenerationService,
    build_source_citations,
)
from backend.app.services.repair_executor import RepairExecutor
from backend.app.services.repair_planner import NoRepairActionAvailableError, RepairPlanner
from backend.app.services.retrieval_service import InvalidStrategyError, RetrievalService
from backend.app.services.workflow_logger import WorkflowLogger

logger = logging.getLogger(__name__)

# Optional Phase 13 verifier callback signature for clean drop-in upgrade.
VerifierFn = Callable[
    [
        str,
        list[RetrievalResult],
        list[RetrievalResult],
        EvidenceInspectionResult,
        EvidenceInspectionResult,
    ],
    PreliminaryVerificationResult,
]


def _preliminary_verify_repair(
    query: str,
    previous_evidence: list[RetrievalResult],
    repaired_evidence: list[RetrievalResult],
    previous_inspection: EvidenceInspectionResult,
    repaired_inspection: EvidenceInspectionResult,
) -> PreliminaryVerificationResult:
    """Minimal Phase 12 before/after comparison stub (upgraded in Phase 13)."""
    prev_support = set(previous_inspection.supporting_chunk_ids)
    new_support = set(repaired_inspection.supporting_chunk_ids)
    added_supporting = [
        cid for cid in repaired_inspection.supporting_chunk_ids if cid not in prev_support
    ]
    removed_supporting = [
        cid for cid in previous_inspection.supporting_chunk_ids if cid not in new_support
    ]

    prev_composite = (
        previous_inspection.relevance_score
        + previous_inspection.coverage_score
        + previous_inspection.completeness_score
    ) / 3.0
    new_composite = (
        repaired_inspection.relevance_score
        + repaired_inspection.coverage_score
        + repaired_inspection.completeness_score
    ) / 3.0
    improvement_score = round(new_composite - prev_composite, 4)

    introduced_contradiction = (
        repaired_inspection.has_contradictions and not previous_inspection.has_contradictions
    )
    empty_regression = bool(previous_evidence) and not repaired_evidence

    if introduced_contradiction or empty_regression:
        improved = False
    elif repaired_inspection.is_sufficient and not previous_inspection.is_sufficient:
        improved = True
    else:
        coverage_gain = repaired_inspection.coverage_score - previous_inspection.coverage_score
        completeness_gain = (
            repaired_inspection.completeness_score - previous_inspection.completeness_score
        )
        improved = (
            (improvement_score > 0.02 and len(removed_supporting) <= len(added_supporting))
            or (coverage_gain > 0.05)
            or (completeness_gain > 0.05)
            or (bool(added_supporting) and len(new_support) > len(prev_support))
        )

    if improved and repaired_inspection.is_sufficient:
        decision = "accept"
        explanation = (
            f"Preliminary verification accepted repair for '{query[:60]}': "
            f"evidence is now sufficient (coverage {previous_inspection.coverage_score:.2f} -> "
            f"{repaired_inspection.coverage_score:.2f})."
        )
    elif improved:
        decision = "continue"
        explanation = (
            f"Preliminary verification observed improvement (delta={improvement_score:+.3f}, "
            f"+{len(added_supporting)} supporting chunk(s)), but evidence remains incomplete."
        )
    else:
        decision = "reject"
        reason = (
            "introduced contradictions"
            if introduced_contradiction
            else ("returned empty evidence" if empty_regression else "no meaningful gain")
        )
        explanation = (
            f"Preliminary verification rejected repair ({reason}); "
            "preserving previous evidence."
        )

    return PreliminaryVerificationResult(
        improved=improved,
        improvement_score=improvement_score,
        previous_coverage=previous_inspection.coverage_score,
        new_coverage=repaired_inspection.coverage_score,
        previous_relevance=previous_inspection.relevance_score,
        new_relevance=repaired_inspection.relevance_score,
        new_supporting_chunk_ids=added_supporting,
        removed_chunk_ids=removed_supporting,
        decision=decision,
        explanation=explanation,
        is_preliminary=True,
    )


def _select_abstention_reason(
    *,
    stop_reason: str | None,
    latest_inspection: EvidenceInspectionResult | None,
    current_results: list[RetrievalResult],
    repair_attempts: list[RepairAttemptRecord],
) -> str:
    """Determine explicit abstention_reason without fabricating claims."""
    if stop_reason == "budget_exhausted":
        return "budget_exhausted"
    if latest_inspection is not None and latest_inspection.has_contradictions:
        return "evidence_contradictory"
    if not current_results or (
        latest_inspection is not None and not latest_inspection.supporting_chunk_ids
    ):
        return "evidence_not_found"
    if repair_attempts:
        return "repair_attempts_unsuccessful"
    return "evidence_incomplete"


def _build_abstention_answer(
    *,
    abstention_reason: str,
    latest_inspection: EvidenceInspectionResult | None,
) -> str:
    """Build a transparent, non-speculative abstention response."""
    missing = (
        ", ".join(latest_inspection.missing_aspects)
        if latest_inspection and latest_inspection.missing_aspects
        else "required supporting details"
    )
    if abstention_reason == "evidence_contradictory":
        return (
            "Abstaining from answering: the retrieved passages contain conflicting "
            "information that cannot be resolved safely from the available evidence."
        )
    if abstention_reason == "evidence_not_found":
        return (
            "Abstaining from answering: no sufficient supporting passages were found in "
            "the indexed documents for this question."
        )
    if abstention_reason == "budget_exhausted":
        return (
            "Abstaining from a definitive answer: the workflow reached its execution "
            f"budget before gathering sufficient evidence for {missing}."
        )
    return (
        "Abstaining from a definitive answer: available retrieved passages remain "
        f"insufficient to reliably answer ({missing})."
    )


class AgenticOrchestrator:
    """Executes the strict 11-step Evidence-Repair RAG workflow."""

    def __init__(
        self,
        *,
        retrieval_service: RetrievalService,
        generation_service: GenerationService,
        evidence_inspector: EvidenceInspector,
        failure_diagnoser: FailureDiagnoser,
        repair_planner: RepairPlanner,
        repair_executor: RepairExecutor,
        db: Session,
        settings: Settings | None = None,
        verifier: VerifierFn | None = None,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.generation_service = generation_service
        self.evidence_inspector = evidence_inspector
        self.failure_diagnoser = failure_diagnoser
        self.repair_planner = repair_planner
        self.repair_executor = repair_executor
        self.db = db
        self.settings = get_settings() if settings is None else settings
        self.logger_service = WorkflowLogger(db)
        self._verifier: VerifierFn = verifier or _preliminary_verify_repair

    def _safe_inspection_mode(
        self,
        requested_mode: InspectionMode | None,
        budget: MinimalBudgetState,
    ) -> tuple[InspectionMode, bool]:
        """Resolve inspection mode while respecting MAX_LLM_CALLS."""
        target: InspectionMode = (
            requested_mode
            if requested_mode is not None
            else self.evidence_inspector.inspection_mode
        )
        if target in ("llm", "combined") and budget.remaining_llm_calls <= 0:
            return "heuristic", True
        return target, False

    def _record_step(
        self,
        *,
        workflow_id: str,
        step_counter: list[int],
        step_name: str,
        status: str,
        input_payload: dict[str, Any],
        output_payload: dict[str, Any],
        started_perf: float,
        error_message: str | None = None,
    ) -> None:
        """Increment step counter and persist a chronological WorkflowStep."""
        step_counter[0] += 1
        elapsed_ms = (time.perf_counter() - started_perf) * 1000.0
        self.logger_service.log_step(
            workflow_id=workflow_id,
            step_index=step_counter[0],
            step_name=step_name,
            status=status,
            input_payload=input_payload,
            output_payload=output_payload,
            duration_ms=elapsed_ms,
            error_message=error_message,
        )

    def run_workflow(self, request: AgenticAnswerRequest) -> AgenticAnswerResponse:
        """Execute the complete 11-step Evidence-Repair workflow and persist its trace."""
        if request.retrieval_strategy not in self.retrieval_service.supported_strategies:
            available = ", ".join(self.retrieval_service.supported_strategies)
            raise InvalidStrategyError(
                f"Unsupported retrieval strategy '{request.retrieval_strategy}'. "
                f"Available: {available}."
            )

        workflow_started = time.perf_counter()
        use_rerank = (
            self.settings.reranking_enabled
            if request.enable_reranking is None
            else request.enable_reranking
        )
        default_k = self.settings.final_top_k if use_rerank else self.settings.default_top_k
        resolved_top_k = request.top_k if request.top_k is not None else default_k

        budget_state = MinimalBudgetState(
            max_repair_attempts=self.settings.max_repair_attempts,
            max_llm_calls=self.settings.max_llm_calls,
        )
        workflow_id = f"wf_{uuid4().hex[:12]}"
        state = WorkflowState(
            workflow_id=workflow_id,
            original_query=request.query,
            current_query=request.query,
            maximum_iterations=self.settings.max_repair_attempts,
            workflow_status=WorkflowStatus.STARTED,
            budget_state=budget_state,
            document_collection=request.document_collection,
            current_strategy=request.retrieval_strategy,
            top_k=resolved_top_k,
            initial_top_k=request.initial_top_k,
            dense_weight=request.dense_weight,
            bm25_weight=request.bm25_weight,
            rrf_constant=request.rrf_constant,
            reranked=use_rerank,
        )

        # Safe configuration snapshot only (never expose secrets or env vars).
        safe_config: dict[str, Any] = {
            "retrieval_strategy": request.retrieval_strategy,
            "top_k": resolved_top_k,
            "enable_reranking": use_rerank,
            "enable_repair": request.enable_repair,
            "inspection_mode": request.inspection_mode or self.evidence_inspector.inspection_mode,
            "diagnosis_mode": request.diagnosis_mode or self.failure_diagnoser.diagnosis_mode,
            "diagnosis_policy": request.diagnosis_policy or self.failure_diagnoser.diagnosis_policy,
            "planner_mode": request.planner_mode or self.repair_planner.planner_mode,
            "max_repair_attempts": self.settings.max_repair_attempts,
            "max_llm_calls": self.settings.max_llm_calls,
        }

        step_counter = [0]
        step_t0 = time.perf_counter()
        self.logger_service.create_workflow(state=state, configuration=safe_config)
        self._record_step(
            workflow_id=workflow_id,
            step_counter=step_counter,
            step_name="create_workflow",
            status="completed",
            input_payload={"query": request.query, "configuration": safe_config},
            output_payload={
                "workflow_id": workflow_id,
                "workflow_status": state.workflow_status.value,
            },
            started_perf=step_t0,
        )

        active_step_name = "initial_retrieval"
        active_step_t0 = time.perf_counter()
        stop_reason: str | None = None
        final_answer = ""
        citations: list[SourceCitation] = []
        generation_model: str | None = None
        fallback_used = False
        abstention_reason: str | None = None

        try:
            # Step 2: Initial Retrieval
            active_step_name = "initial_retrieval"
            active_step_t0 = time.perf_counter()
            state.transition_to(WorkflowStatus.RETRIEVING)
            initial_chunks = self.retrieval_service.search(
                query=state.original_query,
                strategy=state.current_strategy,
                top_k=state.top_k,
                rerank=state.reranked,
                initial_top_k=state.initial_top_k,
                dense_weight=state.dense_weight,
                bm25_weight=state.bm25_weight,
                rrf_constant=state.rrf_constant,
            )
            budget_state.retrieval_calls_used += 1
            if state.reranked:
                budget_state.reranking_calls_used += 1

            state.initial_results = list(initial_chunks)
            state.current_results = list(initial_chunks)
            self._record_step(
                workflow_id=workflow_id,
                step_counter=step_counter,
                step_name="initial_retrieval",
                status="completed",
                input_payload={
                    "query": state.original_query,
                    "strategy": state.current_strategy,
                    "top_k": state.top_k,
                    "rerank": state.reranked,
                },
                output_payload={
                    "retrieved_count": len(initial_chunks),
                    "chunk_ids": [c.chunk_id for c in initial_chunks],
                },
                started_perf=active_step_t0,
            )

            # Step 3: Initial Evidence Inspection
            active_step_name = "inspect_evidence"
            active_step_t0 = time.perf_counter()
            state.transition_to(WorkflowStatus.INSPECTING)
            eff_insp_mode, insp_downgraded = self._safe_inspection_mode(
                request.inspection_mode, budget_state
            )
            initial_inspection = self.evidence_inspector.inspect_evidence(
                query=state.original_query,
                retrieved_chunks=state.current_results,
                mode=eff_insp_mode,
            )
            if eff_insp_mode in ("llm", "combined") and state.current_results:
                budget_state.llm_calls_used += 1

            state.inspection_history.append(initial_inspection)
            state.accepted_chunk_ids = list(initial_inspection.supporting_chunk_ids)
            self._record_step(
                workflow_id=workflow_id,
                step_counter=step_counter,
                step_name="inspect_evidence",
                status="completed",
                input_payload={
                    "chunk_ids": [c.chunk_id for c in state.current_results],
                    "mode": eff_insp_mode,
                    "budget_downgraded": insp_downgraded,
                },
                output_payload={
                    "is_sufficient": initial_inspection.is_sufficient,
                    "relevance_score": initial_inspection.relevance_score,
                    "coverage_score": initial_inspection.coverage_score,
                    "completeness_score": initial_inspection.completeness_score,
                    "missing_aspects": initial_inspection.missing_aspects,
                    "supporting_chunk_ids": initial_inspection.supporting_chunk_ids,
                },
                started_perf=active_step_t0,
            )

            # Steps 4-9: Targeted Repair Loop (only if insufficient and repair enabled)
            latest_inspection = initial_inspection
            if not latest_inspection.is_sufficient and request.enable_repair:
                needs_diagnosis = True
                while True:
                    # Step 4: Failure Diagnosis
                    if needs_diagnosis:
                        active_step_name = "diagnose_failure"
                        active_step_t0 = time.perf_counter()
                        state.transition_to(WorkflowStatus.DIAGNOSING)

                        diag_context: dict[str, Any] | None = None
                        if self.settings.agentic_cross_strategy_probes:
                            diag_context, probe_calls = collect_read_only_diagnostic_context(
                                query=state.original_query,
                                strategy=state.current_strategy,
                                resolved_top_k=state.top_k,
                                retrieved_chunks=state.current_results,
                                original_chunk_ids=[c.chunk_id for c in state.current_results],
                                retrieval_service=self.retrieval_service,
                                db=self.db,
                                settings=self.settings,
                                dense_weight=state.dense_weight,
                                bm25_weight=state.bm25_weight,
                                rrf_constant=state.rrf_constant,
                            )
                            budget_state.retrieval_calls_used += probe_calls

                        diag_mode = (
                            request.diagnosis_mode or self.failure_diagnoser.diagnosis_mode
                        )
                        if (
                            diag_mode in ("llm_assisted", "combined")
                            and budget_state.remaining_llm_calls <= 0
                        ):
                            diag_mode = "rule_based"

                        diagnosis = self.failure_diagnoser.diagnose_failure(
                            query=state.original_query,
                            retrieved_chunks=state.current_results,
                            inspection_result=latest_inspection,
                            diagnostic_context=diag_context,
                            mode=diag_mode,
                            policy=request.diagnosis_policy,
                        )
                        stage_b = (diagnosis.diagnostic_signals or {}).get(
                            "stage_b_llm_diagnosis", {}
                        )
                        if isinstance(stage_b, dict) and stage_b.get("attempted"):
                            budget_state.llm_calls_used += 1

                        state.diagnosis_history.append(diagnosis)
                        self._record_step(
                            workflow_id=workflow_id,
                            step_counter=step_counter,
                            step_name="diagnose_failure",
                            status="completed",
                            input_payload={"mode": diag_mode},
                            output_payload={
                                "primary_failure": diagnosis.primary_failure.value,
                                "recommended_actions": [
                                    a.value for a in diagnosis.recommended_actions
                                ],
                                "diagnosis_method": diagnosis.diagnosis_method,
                            },
                            started_perf=active_step_t0,
                        )
                        needs_diagnosis = False

                    current_diagnosis = state.diagnosis_history[-1]

                    # Step 5: Repair Planning
                    active_step_name = "plan_repair"
                    active_step_t0 = time.perf_counter()
                    state.transition_to(WorkflowStatus.PLANNING)
                    plan_mode = request.planner_mode or self.repair_planner.planner_mode
                    if (
                        plan_mode in ("llm_assisted", "combined")
                        and budget_state.remaining_llm_calls <= 0
                    ):
                        plan_mode = "rule_based"

                    try:
                        repair_plan = self.repair_planner.plan_repair(
                            query=state.original_query,
                            diagnosis=current_diagnosis,
                            inspection_result=latest_inspection,
                            workflow_state=state,
                            mode=plan_mode,
                        )
                    except NoRepairActionAvailableError as exc:
                        self._record_step(
                            workflow_id=workflow_id,
                            step_counter=step_counter,
                            step_name="plan_repair",
                            status="skipped",
                            input_payload={
                                "primary_failure": current_diagnosis.primary_failure.value
                            },
                            output_payload={"reason": str(exc)},
                            started_perf=active_step_t0,
                        )
                        if budget_state.remaining_attempts <= 0:
                            stop_reason = "budget_exhausted"
                        break

                    if (
                        plan_mode in ("llm_assisted", "combined")
                        and not repair_plan.fallback_used
                    ):
                        budget_state.llm_calls_used += 1
                    elif (
                        plan_mode in ("llm_assisted", "combined")
                        and repair_plan.fallback_used
                        and repair_plan.fallback_reason
                        and "No LLM calls remaining" not in repair_plan.fallback_reason
                    ):
                        budget_state.llm_calls_used += 1

                    # Defense-in-depth duplicate action guard
                    attempted_actions = {
                        a.repair_plan.selected_action for a in state.repair_attempts
                    }
                    if repair_plan.selected_action in attempted_actions:
                        self._record_step(
                            workflow_id=workflow_id,
                            step_counter=step_counter,
                            step_name="plan_repair",
                            status="skipped",
                            input_payload={
                                "selected_action": repair_plan.selected_action.value
                            },
                            output_payload={"reason": "Duplicate action blocked by orchestrator."},
                            started_perf=active_step_t0,
                        )
                        break

                    self._record_step(
                        workflow_id=workflow_id,
                        step_counter=step_counter,
                        step_name="plan_repair",
                        status="completed",
                        input_payload={
                            "primary_failure": current_diagnosis.primary_failure.value,
                            "planner_mode": plan_mode,
                        },
                        output_payload={
                            "selected_action": repair_plan.selected_action.value,
                            "action_parameters": repair_plan.action_parameters,
                            "estimated_cost": repair_plan.estimated_cost,
                        },
                        started_perf=active_step_t0,
                    )

                    # Step 6: Hard-Limit Budget Validation
                    active_step_name = "budget_check"
                    active_step_t0 = time.perf_counter()
                    denied_reason: str | None = None
                    if budget_state.remaining_attempts <= 0:
                        denied_reason = (
                            f"MAX_REPAIR_ATTEMPTS ({budget_state.max_repair_attempts}) reached."
                        )
                    elif (
                        repair_plan.selected_action == RepairActionType.QUERY_REWRITING
                        and budget_state.remaining_llm_calls <= 0
                    ):
                        denied_reason = (
                            f"MAX_LLM_CALLS ({budget_state.max_llm_calls}) reached for "
                            "query_rewriting."
                        )

                    if denied_reason is not None:
                        self._record_step(
                            workflow_id=workflow_id,
                            step_counter=step_counter,
                            step_name="budget_check",
                            status="denied",
                            input_payload={
                                "selected_action": repair_plan.selected_action.value,
                                "remaining_attempts": budget_state.remaining_attempts,
                                "remaining_llm_calls": budget_state.remaining_llm_calls,
                            },
                            output_payload={"allowed": False, "reason": denied_reason},
                            started_perf=active_step_t0,
                        )
                        stop_reason = "budget_exhausted"
                        break

                    # Enforce LLM cap on query_decomposition by falling back to deterministic split
                    if (
                        repair_plan.selected_action == RepairActionType.QUERY_DECOMPOSITION
                        and budget_state.remaining_llm_calls <= 0
                    ):
                        updated_params = dict(repair_plan.action_parameters)
                        updated_params["use_llm"] = False
                        repair_plan = repair_plan.model_copy(
                            update={"action_parameters": updated_params}
                        )

                    self._record_step(
                        workflow_id=workflow_id,
                        step_counter=step_counter,
                        step_name="budget_check",
                        status="allowed",
                        input_payload={"selected_action": repair_plan.selected_action.value},
                        output_payload={
                            "allowed": True,
                            "remaining_attempts": budget_state.remaining_attempts,
                            "remaining_llm_calls": budget_state.remaining_llm_calls,
                        },
                        started_perf=active_step_t0,
                    )

                    # Step 7: Execute Repair
                    attempt_t0 = time.perf_counter()
                    active_step_name = "execute_repair"
                    active_step_t0 = time.perf_counter()
                    state.transition_to(WorkflowStatus.EXECUTING_REPAIR)
                    state.current_iteration += 1
                    budget_state.repair_attempts_used += 1

                    exec_result: RepairExecutionResult = self.repair_executor.execute_repair(
                        query=state.original_query,
                        repair_plan=repair_plan,
                        workflow_state=state,
                    )
                    usage = exec_result.usage_counts or {}
                    budget_state.retrieval_calls_used += int(usage.get("retrieval_calls", 0))
                    budget_state.reranking_calls_used += int(usage.get("reranking_calls", 0))
                    budget_state.llm_calls_used += int(usage.get("llm_calls", 0))
                    if exec_result.query_used:
                        state.current_query = exec_result.query_used

                    self._record_step(
                        workflow_id=workflow_id,
                        step_counter=step_counter,
                        step_name="execute_repair",
                        status="completed" if exec_result.success else "failed",
                        input_payload={
                            "attempt_number": state.current_iteration,
                            "action_name": repair_plan.selected_action.value,
                        },
                        output_payload={
                            "success": exec_result.success,
                            "query_used": exec_result.query_used,
                            "retrieved_count": len(exec_result.retrieved_chunks),
                            "new_chunk_ids": exec_result.new_chunk_ids,
                            "usage_counts": exec_result.usage_counts,
                        },
                        started_perf=active_step_t0,
                        error_message=exec_result.error_message,
                    )

                    # Step 8: Preliminary Evidence Verification
                    active_step_name = "verify_evidence"
                    active_step_t0 = time.perf_counter()
                    state.transition_to(WorkflowStatus.VERIFYING)

                    if exec_result.success and exec_result.retrieved_chunks:
                        ver_mode, _ = self._safe_inspection_mode(
                            request.inspection_mode, budget_state
                        )
                        repaired_inspection = self.evidence_inspector.inspect_evidence(
                            query=state.original_query,
                            retrieved_chunks=exec_result.retrieved_chunks,
                            mode=ver_mode,
                        )
                        if ver_mode in ("llm", "combined"):
                            budget_state.llm_calls_used += 1
                    else:
                        repaired_inspection = EvidenceInspectionResult(
                            is_sufficient=False,
                            relevance_score=0.0,
                            coverage_score=0.0,
                            completeness_score=0.0,
                            missing_aspects=latest_inspection.missing_aspects,
                            supporting_chunk_ids=[],
                            explanation=exec_result.error_message
                            or "Repair execution returned no chunks.",
                            inspection_method="heuristic",
                        )

                    verification = self._verifier(
                        state.original_query,
                        state.current_results,
                        exec_result.retrieved_chunks,
                        latest_inspection,
                        repaired_inspection,
                    )
                    state.verification_history.append(verification)

                    attempt_accepted = verification.decision in ("accept", "continue")
                    attempt_duration_ms = (time.perf_counter() - attempt_t0) * 1000.0
                    attempt_record = RepairAttemptRecord(
                        attempt_number=state.current_iteration,
                        diagnosis=current_diagnosis,
                        repair_plan=repair_plan,
                        execution_result=exec_result,
                        verification_result=verification,
                        accepted=attempt_accepted,
                        duration_ms=round(attempt_duration_ms, 2),
                    )
                    state.repair_attempts.append(attempt_record)
                    self.logger_service.log_repair_attempt(
                        workflow_id=workflow_id,
                        attempt=attempt_record,
                    )

                    self._record_step(
                        workflow_id=workflow_id,
                        step_counter=step_counter,
                        step_name="verify_evidence",
                        status="completed",
                        input_payload={"attempt_number": state.current_iteration},
                        output_payload={
                            "improved": verification.improved,
                            "decision": verification.decision,
                            "improvement_score": verification.improvement_score,
                            "accepted": attempt_accepted,
                        },
                        started_perf=active_step_t0,
                    )

                    # Step 9: Decide Next Step
                    if verification.decision == "accept":
                        state.current_results = list(exec_result.retrieved_chunks)
                        state.inspection_history.append(repaired_inspection)
                        state.accepted_chunk_ids = list(
                            repaired_inspection.supporting_chunk_ids
                        )
                        latest_inspection = repaired_inspection
                        break

                    if verification.decision == "continue":
                        state.current_results = list(exec_result.retrieved_chunks)
                        state.inspection_history.append(repaired_inspection)
                        state.accepted_chunk_ids = list(
                            repaired_inspection.supporting_chunk_ids
                        )
                        latest_inspection = repaired_inspection
                        needs_diagnosis = True

                    if budget_state.remaining_attempts <= 0:
                        stop_reason = "budget_exhausted"
                        break

            # Step 10: Grounded Generation or Honest Abstention
            active_step_name = "generate_answer"
            active_step_t0 = time.perf_counter()
            state.transition_to(WorkflowStatus.GENERATING)

            if latest_inspection.is_sufficient and state.current_results:
                allow_llm_gen = budget_state.remaining_llm_calls > 0
                gen_resp: GenerationResponse = self.generation_service.generate_from_evidence(
                    query=state.original_query,
                    retrieval_results=state.current_results,
                    use_extractive_fallback=request.use_extractive_fallback,
                    allow_llm=allow_llm_gen,
                )
                if allow_llm_gen and state.current_results:
                    budget_state.llm_calls_used += 1

                final_answer = gen_resp.answer
                citations = gen_resp.sources
                generation_model = gen_resp.generation_model
                fallback_used = gen_resp.fallback_used
                target_status = (
                    WorkflowStatus.BUDGET_EXHAUSTED
                    if stop_reason == "budget_exhausted"
                    else WorkflowStatus.COMPLETED
                )
            else:
                abstention_reason = _select_abstention_reason(
                    stop_reason=stop_reason,
                    latest_inspection=latest_inspection,
                    current_results=state.current_results,
                    repair_attempts=state.repair_attempts,
                )
                final_answer = _build_abstention_answer(
                    abstention_reason=abstention_reason,
                    latest_inspection=latest_inspection,
                )
                citations = build_source_citations(state.current_results)
                generation_model = "abstained"
                fallback_used = False
                target_status = (
                    WorkflowStatus.BUDGET_EXHAUSTED
                    if stop_reason == "budget_exhausted"
                    else WorkflowStatus.ABSTAINED
                )

            self._record_step(
                workflow_id=workflow_id,
                step_counter=step_counter,
                step_name="generate_answer",
                status="completed",
                input_payload={
                    "evidence_sufficient": latest_inspection.is_sufficient,
                    "accepted_chunk_count": len(state.current_results),
                },
                output_payload={
                    "target_status": target_status.value,
                    "abstention_reason": abstention_reason,
                    "generation_model": generation_model,
                    "citation_count": len(citations),
                },
                started_perf=active_step_t0,
            )

            # Step 11: Finalize & Persist Trace
            state.transition_to(target_status)
            total_duration_ms = round((time.perf_counter() - workflow_started) * 1000.0, 2)
            budget_state.total_duration_ms = total_duration_ms
            budget_summary = budget_state.model_dump(mode="json")

            self.logger_service.finalize_workflow(
                workflow_id=workflow_id,
                state=state,
                final_answer=final_answer,
                citations=[c.model_dump(mode="json") for c in citations],
                final_source_chunk_ids=[c.chunk_id for c in citations],
                budget_summary=budget_summary,
                abstention_reason=abstention_reason,
                error_message=None,
            )

            return AgenticAnswerResponse(
                workflow_id=workflow_id,
                query=state.original_query,
                current_query=state.current_query,
                final_answer=final_answer,
                citations=citations,
                accepted_evidence=state.current_results,
                initial_evidence=state.initial_results,
                inspection_result=latest_inspection,
                diagnosis=state.diagnosis_history[-1] if state.diagnosis_history else None,
                repair_attempts=state.repair_attempts,
                verification_results=state.verification_history,
                workflow_status=state.workflow_status,
                budget_summary=budget_summary,
                abstention_reason=abstention_reason,
                generation_model=generation_model,
                fallback_used=fallback_used,
                error_message=None,
                total_duration_ms=total_duration_ms,
            )

        except Exception as exc:
            logger.exception(
                "Agentic workflow %s failed during step %s: %s",
                workflow_id,
                active_step_name,
                exc,
            )
            error_text = f"{active_step_name} failed: {exc}"
            state.error_message = error_text
            if state.workflow_status != WorkflowStatus.FAILED:
                state.transition_to(WorkflowStatus.FAILED)

            try:
                self._record_step(
                    workflow_id=workflow_id,
                    step_counter=step_counter,
                    step_name=active_step_name,
                    status="failed",
                    input_payload={"query": state.original_query},
                    output_payload={},
                    started_perf=active_step_t0,
                    error_message=str(exc),
                )
            except Exception:
                self.db.rollback()
                logger.exception("Failed to log failure step for workflow %s", workflow_id)

            total_duration_ms = round((time.perf_counter() - workflow_started) * 1000.0, 2)
            budget_state.total_duration_ms = total_duration_ms
            budget_summary = budget_state.model_dump(mode="json")

            try:
                self.logger_service.finalize_workflow(
                    workflow_id=workflow_id,
                    state=state,
                    final_answer=(
                        "The Evidence-Repair workflow failed due to an internal execution error."
                    ),
                    citations=[],
                    final_source_chunk_ids=[],
                    budget_summary=budget_summary,
                    abstention_reason=None,
                    error_message=error_text,
                )
            except Exception:
                self.db.rollback()
                logger.exception("Failed to finalize failed workflow %s", workflow_id)

            return AgenticAnswerResponse(
                workflow_id=workflow_id,
                query=state.original_query,
                current_query=state.current_query,
                final_answer=(
                    "The Evidence-Repair workflow failed due to an internal execution error."
                ),
                citations=[],
                accepted_evidence=state.current_results,
                initial_evidence=state.initial_results,
                inspection_result=(
                    state.inspection_history[-1] if state.inspection_history else None
                ),
                diagnosis=state.diagnosis_history[-1] if state.diagnosis_history else None,
                repair_attempts=state.repair_attempts,
                verification_results=state.verification_history,
                workflow_status=WorkflowStatus.FAILED,
                budget_summary=budget_summary,
                abstention_reason=None,
                generation_model="unavailable",
                fallback_used=False,
                error_message=error_text,
                total_duration_ms=total_duration_ms,
            )
