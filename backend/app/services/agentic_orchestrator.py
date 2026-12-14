"""Central Phase 12 Agentic Orchestrator implementing the 11-step Evidence-Repair loop.

Coordinates RetrievalService, EvidenceInspector, FailureDiagnoser, RepairPlanner,
RepairExecutor, and GenerationService without allowing components to call each other
directly. Enforces minimal hard execution bounds (MAX_REPAIR_ATTEMPTS, MAX_LLM_CALLS)
and persists complete chronological traces to SQLite via WorkflowLogger.
"""

from __future__ import annotations

import inspect
import logging
import time
from collections.abc import Callable
from typing import Any, Literal
from uuid import uuid4

from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.schemas.agentic import (
    AgenticAnswerRequest,
    AgenticAnswerResponse,
    RepairAttemptRecord,
    WorkflowState,
    WorkflowStatus,
)
from backend.app.schemas.budget import BudgetState, UsageRecord
from backend.app.schemas.diagnosis import (
    FailureCategory,
    FailureDiagnosis,
    RepairActionType,
)
from backend.app.schemas.evidence import EvidenceInspectionResult, InspectionMode
from backend.app.schemas.generation import GenerationResponse, SourceCitation
from backend.app.schemas.repair import RepairExecutionResult, RepairPlan
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.schemas.verification import (
    AbstentionReason,
    StopReason,
    VerificationResult,
)
from backend.app.services.budget_controller import BudgetController
from backend.app.services.diagnostic_probes import collect_read_only_diagnostic_context
from backend.app.services.evidence_inspector import EvidenceInspector
from backend.app.services.evidence_verifier import EvidenceVerifier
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

# Optional verifier callback signature (supports Phase 15 Ablation 4 injection).
VerifierFn = Callable[
    [
        str,
        list[RetrievalResult],
        list[RetrievalResult],
        EvidenceInspectionResult,
        EvidenceInspectionResult,
    ],
    VerificationResult,
]

AblationMode = Literal[
    "none",
    "no_inspector",
    "no_diagnoser",
    "no_planner",
    "no_verifier",
    "no_budget",
]

_ABLATION_BLIND_ACTIONS: tuple[RepairActionType, ...] = (
    RepairActionType.BROADER_RETRIEVAL,
    RepairActionType.CANDIDATE_POOL_EXPANSION,
    RepairActionType.STRATEGY_SWITCH,
)


def _blind_passthrough_verifier(
    query: str,
    previous_evidence: list[RetrievalResult],
    repaired_evidence: list[RetrievalResult],
    previous_inspection: EvidenceInspectionResult,
    repaired_inspection: EvidenceInspectionResult,
) -> VerificationResult:
    """Blind pass-through verifier for Phase 15 Ablation 4 (Evidence Verifier removed)."""
    _ = query
    prev_ids = {c.chunk_id for c in previous_evidence}
    new_ids = {c.chunk_id for c in repaired_evidence}
    return VerificationResult(
        improved=True,
        improvement_score=0.0,
        previous_coverage=previous_inspection.coverage_score,
        new_coverage=repaired_inspection.coverage_score,
        previous_relevance=previous_inspection.relevance_score,
        new_relevance=repaired_inspection.relevance_score,
        new_supporting_chunk_ids=[
            c.chunk_id for c in repaired_evidence if c.chunk_id not in prev_ids
        ],
        removed_chunk_ids=[c.chunk_id for c in previous_evidence if c.chunk_id not in new_ids],
        outcome="improvement",
        decision="accept" if repaired_inspection.is_sufficient else "continue",
        explanation=(
            "Evidence Verifier disabled (ablation_no_verifier); "
            "accepting repaired evidence without 7-dimension regression checks."
        ),
        dimension_breakdown={"ablation": "no_verifier"},
    )


def _select_abstention_reason(
    *,
    stop_reason: StopReason | None,
    latest_inspection: EvidenceInspectionResult | None,
    current_results: list[RetrievalResult],
    repair_attempts: list[RepairAttemptRecord],
) -> AbstentionReason:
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
    abstention_reason: AbstentionReason,
    latest_inspection: EvidenceInspectionResult | None,
    supporting_chunks: list[RetrievalResult] | None = None,
) -> str:
    """Build a transparent, non-speculative abstention response."""
    missing = (
        ", ".join(latest_inspection.missing_aspects)
        if latest_inspection and latest_inspection.missing_aspects
        else "required supporting details"
    )
    if abstention_reason == "evidence_contradictory":
        base = (
            "Abstaining from answering: the retrieved passages contain conflicting "
            "information that cannot be resolved safely from the available evidence."
        )
    elif abstention_reason == "evidence_not_found":
        base = (
            "Abstaining from answering: no sufficient supporting passages were found in "
            "the indexed documents for this question."
        )
    elif abstention_reason == "budget_exhausted":
        base = (
            "Abstaining from a definitive answer: the workflow reached its execution "
            f"budget before gathering sufficient evidence for {missing}."
        )
    elif abstention_reason == "repair_attempts_unsuccessful":
        base = (
            "Abstaining from a definitive answer: targeted retrieval repair attempts "
            f"did not yield sufficient evidence for {missing}."
        )
    else:
        base = (
            "Abstaining from a definitive answer: available retrieved passages remain "
            f"insufficient to reliably answer ({missing})."
        )

    if supporting_chunks:
        refs = "; ".join(f"[{c.chunk_id}] ({c.document_name})" for c in supporting_chunks[:3])
        return f"{base} Partial supporting passage(s) found: {refs}."
    return base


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
        evidence_verifier: EvidenceVerifier | None = None,
        verifier: VerifierFn | None = None,
        budget_controller: BudgetController | None = None,
        ablation_mode: AblationMode = "none",
    ) -> None:
        self.retrieval_service = retrieval_service
        self.generation_service = generation_service
        self.evidence_inspector = evidence_inspector
        self.failure_diagnoser = failure_diagnoser
        self.repair_planner = repair_planner
        self.repair_executor = repair_executor
        self.db = db
        self.settings = get_settings() if settings is None else settings
        self.ablation_mode: AblationMode = ablation_mode
        self.logger_service = WorkflowLogger(db)
        if budget_controller is not None:
            self.budget_controller = budget_controller
        else:
            self.budget_controller = BudgetController(
                settings=self.settings,
                enabled=(ablation_mode != "no_budget"),
            )
        if ablation_mode == "no_budget" and self.repair_planner._budget_controller.enabled:
            self.repair_planner._budget_controller = self.budget_controller
        self.evidence_verifier = evidence_verifier or EvidenceVerifier(
            settings=self.settings,
            evidence_inspector=self.evidence_inspector,
        )
        if verifier is not None:
            self._verifier: VerifierFn = verifier
        elif ablation_mode == "no_verifier":
            self._verifier = _blind_passthrough_verifier
        else:
            self._verifier = self.evidence_verifier.verify_repair

    @staticmethod
    def _elapsed_seconds(workflow_started: float) -> float:
        """Return non-negative wall-clock elapsed seconds since workflow start."""
        return round(max(0.0, time.perf_counter() - workflow_started), 4)

    def _safe_inspection_mode(
        self,
        requested_mode: InspectionMode | None,
        budget: BudgetState,
        *,
        action_name: str = "inspect_evidence_llm",
        elapsed_seconds: float = 0.0,
    ) -> tuple[InspectionMode, bool]:
        """Resolve inspection mode while consulting BudgetController before LLM calls."""
        target: InspectionMode = (
            requested_mode
            if requested_mode is not None
            else self.evidence_inspector.inspection_mode
        )
        if target in ("llm", "combined"):
            decision = self.budget_controller.can_execute(
                action_name,
                budget,
                elapsed_seconds=elapsed_seconds,
            )
            if not decision.allowed:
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

        budget_state = self.budget_controller.create_initial_state()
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
            "max_query_rewrites": self.settings.max_query_rewrites,
            "max_decomposition_calls": self.settings.max_decomposition_calls,
            "max_candidate_chunks": self.settings.max_candidate_chunks,
            "max_workflow_duration_seconds": self.settings.max_workflow_duration_seconds,
            "max_context_tokens": self.settings.max_context_tokens,
            "max_generation_tokens": self.settings.max_generation_tokens,
            "max_consecutive_no_improvement": self.settings.max_consecutive_no_improvement,
            "ablation_mode": self.ablation_mode,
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
        stop_reason: StopReason | None = None
        final_answer = ""
        citations: list[SourceCitation] = []
        generation_model: str | None = None
        fallback_used = False
        abstention_reason: AbstentionReason | None = None

        try:
            # Step 2: Initial Retrieval
            active_step_name = "initial_retrieval"
            active_step_t0 = time.perf_counter()
            state.transition_to(WorkflowStatus.RETRIEVING)
            init_budget = self.budget_controller.can_execute(
                "initial_retrieval",
                budget_state,
                candidate_chunks_requested=state.top_k,
                elapsed_seconds=self._elapsed_seconds(workflow_started),
                use_rerank=state.reranked,
            )
            if init_budget.allowed:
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
                self.budget_controller.record_usage(
                    "initial_retrieval",
                    UsageRecord(
                        retrieval_calls=1,
                        reranking_calls=1 if state.reranked else 0,
                        retrieved_candidate_count=len(initial_chunks),
                    ),
                    budget_state,
                )
            else:
                initial_chunks = []
                stop_reason = "budget_exhausted"

            state.initial_results = list(initial_chunks)
            state.current_results = list(initial_chunks)
            self._record_step(
                workflow_id=workflow_id,
                step_counter=step_counter,
                step_name="initial_retrieval",
                status="completed" if init_budget.allowed else "denied",
                input_payload={
                    "query": state.original_query,
                    "strategy": state.current_strategy,
                    "top_k": state.top_k,
                    "rerank": state.reranked,
                },
                output_payload={
                    "retrieved_count": len(initial_chunks),
                    "chunk_ids": [c.chunk_id for c in initial_chunks],
                    "budget_allowed": init_budget.allowed,
                    "budget_reason": init_budget.reason,
                },
                started_perf=active_step_t0,
            )

            # Step 3: Initial Evidence Inspection (or Ablation 1 bypass)
            active_step_name = "inspect_evidence"
            active_step_t0 = time.perf_counter()
            state.transition_to(WorkflowStatus.INSPECTING)
            if self.ablation_mode == "no_inspector":
                eff_insp_mode: InspectionMode = "heuristic"
                insp_downgraded = False
                initial_inspection = EvidenceInspectionResult(
                    is_sufficient=False,
                    relevance_score=0.0,
                    coverage_score=0.0,
                    completeness_score=0.0,
                    missing_aspects=[],
                    supporting_chunk_ids=[c.chunk_id for c in state.current_results],
                    explanation="Evidence Inspector disabled (ablation_no_inspector).",
                    inspection_method="heuristic",
                )
            else:
                eff_insp_mode, insp_downgraded = self._safe_inspection_mode(
                    request.inspection_mode,
                    budget_state,
                    action_name="inspect_evidence_llm",
                    elapsed_seconds=self._elapsed_seconds(workflow_started),
                )
                initial_inspection = self.evidence_inspector.inspect_evidence(
                    query=state.original_query,
                    retrieved_chunks=state.current_results,
                    mode=eff_insp_mode,
                )
                insp_llm_used = (
                    1 if (eff_insp_mode in ("llm", "combined") and state.current_results) else 0
                )
                self.budget_controller.record_usage(
                    "inspect_evidence",
                    UsageRecord(
                        inspection_calls=1,
                        llm_calls=insp_llm_used,
                        input_tokens=(initial_inspection.input_tokens if insp_llm_used else None),
                        output_tokens=(initial_inspection.output_tokens if insp_llm_used else None),
                    ),
                    budget_state,
                )

            state.inspection_history.append(initial_inspection)
            state.accepted_chunk_ids = list(initial_inspection.supporting_chunk_ids)
            self._record_step(
                workflow_id=workflow_id,
                step_counter=step_counter,
                step_name="inspect_evidence",
                status=(
                    "skipped_ablation" if self.ablation_mode == "no_inspector" else "completed"
                ),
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

            # Steps 4-9: Targeted Repair Loop (only if insufficient, repair enabled)
            latest_inspection = initial_inspection
            if (
                not latest_inspection.is_sufficient
                and request.enable_repair
                and stop_reason is None
            ):
                needs_diagnosis = True
                consecutive_no_improvement = 0
                while True:
                    # Step 4: Failure Diagnosis (or Ablation 2 bypass)
                    if needs_diagnosis:
                        active_step_name = "diagnose_failure"
                        active_step_t0 = time.perf_counter()
                        state.transition_to(WorkflowStatus.DIAGNOSING)

                        if self.ablation_mode == "no_diagnoser":
                            diag_mode = "rule_based"
                            diagnosis = FailureDiagnosis(
                                primary_failure=FailureCategory.POTENTIALLY_UNAVAILABLE,
                                secondary_failures=[],
                                explanation=(
                                    "Failure Diagnoser disabled (ablation_no_diagnoser); "
                                    "using unguided generic repair trigger."
                                ),
                                recommended_actions=list(_ABLATION_BLIND_ACTIONS),
                                diagnostic_signals={"ablation": "no_diagnoser"},
                                diagnosis_method="rule_based",
                            )
                            state.diagnosis_history.append(diagnosis)
                            self._record_step(
                                workflow_id=workflow_id,
                                step_counter=step_counter,
                                step_name="diagnose_failure",
                                status="skipped_ablation",
                                input_payload={"mode": "ablation_disabled"},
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
                        else:
                            diag_context: dict[str, Any] | None = None
                            if self.settings.agentic_cross_strategy_probes:
                                probe_decision = self.budget_controller.can_execute(
                                    "diagnostic_probes",
                                    budget_state,
                                    elapsed_seconds=self._elapsed_seconds(workflow_started),
                                )
                                if probe_decision.allowed:
                                    diag_context, probe_calls = (
                                        collect_read_only_diagnostic_context(
                                            query=state.original_query,
                                            strategy=state.current_strategy,
                                            resolved_top_k=state.top_k,
                                            retrieved_chunks=state.current_results,
                                            original_chunk_ids=[
                                                c.chunk_id for c in state.current_results
                                            ],
                                            retrieval_service=self.retrieval_service,
                                            db=self.db,
                                            settings=self.settings,
                                            dense_weight=state.dense_weight,
                                            bm25_weight=state.bm25_weight,
                                            rrf_constant=state.rrf_constant,
                                        )
                                    )
                                    probe_candidates = int(
                                        (diag_context or {}).get("probe_candidate_count", 0)
                                    )
                                    self.budget_controller.record_usage(
                                        "diagnostic_probes",
                                        UsageRecord(
                                            retrieval_calls=probe_calls,
                                            retrieved_candidate_count=probe_candidates,
                                        ),
                                        budget_state,
                                    )
                                else:
                                    diag_context = {
                                        "cross_strategy_probed": False,
                                        "probe_skipped_reason": probe_decision.reason,
                                    }

                            diag_mode = (
                                request.diagnosis_mode or self.failure_diagnoser.diagnosis_mode
                            )
                            if diag_mode in ("llm_assisted", "combined"):
                                diag_llm_decision = self.budget_controller.can_execute(
                                    "diagnose_failure_llm",
                                    budget_state,
                                    elapsed_seconds=self._elapsed_seconds(workflow_started),
                                )
                                if not diag_llm_decision.allowed:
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
                                self.budget_controller.record_usage(
                                    "diagnose_failure",
                                    UsageRecord(
                                        llm_calls=1,
                                        input_tokens=stage_b.get("input_tokens"),
                                        output_tokens=stage_b.get("output_tokens"),
                                    ),
                                    budget_state,
                                )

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

                    # Step 5: Repair Planning (or Ablation 3 diagnosis-blind fallback)
                    active_step_name = "plan_repair"
                    active_step_t0 = time.perf_counter()
                    state.transition_to(WorkflowStatus.PLANNING)
                    if self.ablation_mode == "no_planner":
                        if self.budget_controller.enabled and budget_state.remaining_attempts <= 0:
                            self._record_step(
                                workflow_id=workflow_id,
                                step_counter=step_counter,
                                step_name="plan_repair",
                                status="skipped",
                                input_payload={"mode": "ablation_disabled"},
                                output_payload={"reason": "No repair attempts remaining."},
                                started_perf=active_step_t0,
                            )
                            stop_reason = "max_repair_attempts_reached"
                            break

                        attempted_actions_set = {
                            a.repair_plan.selected_action for a in state.repair_attempts
                        }
                        blind_action = next(
                            (
                                act
                                for act in _ABLATION_BLIND_ACTIONS
                                if act not in attempted_actions_set
                            ),
                            None,
                        )
                        if blind_action is None:
                            self._record_step(
                                workflow_id=workflow_id,
                                step_counter=step_counter,
                                step_name="plan_repair",
                                status="skipped",
                                input_payload={"mode": "ablation_disabled"},
                                output_payload={"reason": "Generic fallback actions exhausted."},
                                started_perf=active_step_t0,
                            )
                            stop_reason = "no_valid_action"
                            break

                        if blind_action == RepairActionType.BROADER_RETRIEVAL:
                            blind_params: dict[str, Any] = {
                                "expanded_top_k": min(
                                    max(
                                        state.top_k * self.settings.repair_expanded_k_multiplier,
                                        self.settings.repair_broader_top_k,
                                    ),
                                    self.settings.repair_max_expanded_top_k,
                                ),
                                "target_strategy": (
                                    "rrf"
                                    if state.current_strategy in ("vector", "bm25")
                                    else state.current_strategy
                                ),
                            }
                        elif blind_action == RepairActionType.CANDIDATE_POOL_EXPANSION:
                            blind_params = {
                                "original_top_k": state.top_k,
                                "expanded_top_k": min(
                                    max(
                                        state.top_k + 1,
                                        state.top_k * self.settings.repair_expanded_k_multiplier,
                                    ),
                                    self.settings.repair_max_expanded_top_k,
                                ),
                                "strategy": state.current_strategy,
                            }
                        else:
                            blind_params = {
                                "previous_strategy": state.current_strategy,
                                "target_strategy": (
                                    "rrf" if state.current_strategy != "rrf" else "hybrid"
                                ),
                                "top_k": state.top_k,
                            }

                        repair_plan = RepairPlan(
                            selected_action=blind_action,
                            action_parameters=blind_params,
                            reason=(
                                "Repair Planner disabled (ablation_no_planner); "
                                f"executing blind fallback '{blind_action.value}'."
                            ),
                            expected_improvement="Generic unguided retrieval expansion.",
                            estimated_cost=self.budget_controller.estimate_action_cost(
                                blind_action.value,
                                action_parameters=blind_params,
                                use_rerank=state.reranked,
                            ),
                            planner_method="rule_based",
                        )
                        self._record_step(
                            workflow_id=workflow_id,
                            step_counter=step_counter,
                            step_name="plan_repair",
                            status="skipped_ablation",
                            input_payload={"mode": "ablation_disabled"},
                            output_payload={
                                "selected_action": repair_plan.selected_action.value,
                                "action_parameters": repair_plan.action_parameters,
                                "estimated_cost": repair_plan.estimated_cost,
                            },
                            started_perf=active_step_t0,
                        )
                    else:
                        plan_mode = request.planner_mode or self.repair_planner.planner_mode
                        if plan_mode in ("llm_assisted", "combined"):
                            plan_llm_decision = self.budget_controller.can_execute(
                                "plan_repair_llm",
                                budget_state,
                                elapsed_seconds=self._elapsed_seconds(workflow_started),
                            )
                            if not plan_llm_decision.allowed:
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
                            if getattr(exc, "blocked_by_budget", False):
                                stop_reason = "budget_exhausted"
                            elif (
                                self.budget_controller.enabled
                                and budget_state.remaining_attempts <= 0
                            ):
                                stop_reason = "max_repair_attempts_reached"
                            else:
                                stop_reason = "no_valid_action"
                            break

                        plan_llm_attempted = (
                            plan_mode in ("llm_assisted", "combined")
                            and not repair_plan.fallback_used
                        ) or (
                            plan_mode in ("llm_assisted", "combined")
                            and repair_plan.fallback_used
                            and repair_plan.fallback_reason is not None
                            and "No LLM calls remaining" not in repair_plan.fallback_reason
                        )
                        if plan_llm_attempted:
                            self.budget_controller.record_usage(
                                "plan_repair",
                                UsageRecord(
                                    llm_calls=1,
                                    input_tokens=repair_plan.input_tokens,
                                    output_tokens=repair_plan.output_tokens,
                                ),
                                budget_state,
                            )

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
                                output_payload={
                                    "reason": "Duplicate action blocked by orchestrator."
                                },
                                started_perf=active_step_t0,
                            )
                            stop_reason = "no_valid_action"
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

                    # Step 6: Comprehensive BudgetController Validation
                    active_step_name = "budget_check"
                    active_step_t0 = time.perf_counter()
                    check_params = dict(repair_plan.action_parameters or {})

                    # Enforce LLM cap on query_decomposition by falling back to deterministic split
                    if (
                        self.budget_controller.enabled
                        and repair_plan.selected_action == RepairActionType.QUERY_DECOMPOSITION
                        and budget_state.remaining_llm_calls <= 0
                    ):
                        check_params["use_llm"] = False
                        repair_plan = repair_plan.model_copy(
                            update={"action_parameters": check_params}
                        )

                    req_chunks = 0
                    if repair_plan.selected_action in (
                        RepairActionType.CANDIDATE_POOL_EXPANSION,
                        RepairActionType.BROADER_RETRIEVAL,
                    ):
                        req_chunks = int(check_params.get("expanded_top_k") or state.top_k)
                    elif repair_plan.selected_action == RepairActionType.QUERY_DECOMPOSITION:
                        subq = int(check_params.get("max_subquestions") or 1)
                        per_k = int(check_params.get("top_k_per_subquestion") or state.top_k)
                        req_chunks = max(1, subq) * max(1, per_k)
                    elif repair_plan.selected_action in (
                        RepairActionType.QUERY_REWRITING,
                        RepairActionType.QUERY_EXPANSION,
                        RepairActionType.STRATEGY_SWITCH,
                    ):
                        req_chunks = state.top_k

                    budget_decision = self.budget_controller.can_execute(
                        repair_plan.selected_action.value,
                        budget_state,
                        action_parameters=check_params,
                        candidate_chunks_requested=req_chunks,
                        elapsed_seconds=self._elapsed_seconds(workflow_started),
                        use_rerank=state.reranked,
                    )

                    if not budget_decision.allowed:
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
                            output_payload=budget_decision.model_dump(mode="json"),
                            started_perf=active_step_t0,
                        )
                        stop_reason = "budget_exhausted"
                        break

                    self._record_step(
                        workflow_id=workflow_id,
                        step_counter=step_counter,
                        step_name="budget_check",
                        status="allowed",
                        input_payload={"selected_action": repair_plan.selected_action.value},
                        output_payload=budget_decision.model_dump(mode="json"),
                        started_perf=active_step_t0,
                    )

                    # Step 7: Execute Repair
                    attempt_t0 = time.perf_counter()
                    active_step_name = "execute_repair"
                    active_step_t0 = time.perf_counter()
                    state.transition_to(WorkflowStatus.EXECUTING_REPAIR)
                    state.current_iteration += 1
                    prev_query = state.current_query

                    exec_result: RepairExecutionResult = self.repair_executor.execute_repair(
                        query=state.original_query,
                        repair_plan=repair_plan,
                        workflow_state=state,
                    )
                    usage = exec_result.usage_counts or {}
                    cand_used = int(
                        usage.get("raw_candidate_count", len(exec_result.retrieved_chunks))
                    )
                    self.budget_controller.record_usage(
                        repair_plan.selected_action.value,
                        UsageRecord(
                            repair_attempts=1,
                            retrieval_calls=int(usage.get("retrieval_calls", 0)),
                            reranking_calls=int(usage.get("reranking_calls", 0)),
                            llm_calls=int(usage.get("llm_calls", 0)),
                            query_rewriting_calls=(
                                1
                                if repair_plan.selected_action == RepairActionType.QUERY_REWRITING
                                else 0
                            ),
                            decomposition_calls=(
                                1
                                if repair_plan.selected_action
                                == RepairActionType.QUERY_DECOMPOSITION
                                else 0
                            ),
                            retrieved_candidate_count=cand_used,
                            input_tokens=exec_result.input_tokens,
                            output_tokens=exec_result.output_tokens,
                        ),
                        budget_state,
                    )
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

                    # Step 8: Evidence Verification (Phase 13 7-dimension verifier)
                    active_step_name = "verify_evidence"
                    active_step_t0 = time.perf_counter()
                    state.transition_to(WorkflowStatus.VERIFYING)

                    if self.ablation_mode == "no_inspector":
                        repaired_inspection = EvidenceInspectionResult(
                            is_sufficient=False,
                            relevance_score=0.0,
                            coverage_score=0.0,
                            completeness_score=0.0,
                            missing_aspects=[],
                            supporting_chunk_ids=[c.chunk_id for c in exec_result.retrieved_chunks],
                            explanation="Evidence Inspector disabled (ablation_no_inspector).",
                            inspection_method="heuristic",
                        )
                    elif exec_result.success and exec_result.retrieved_chunks:
                        ver_mode, _ = self._safe_inspection_mode(
                            request.inspection_mode,
                            budget_state,
                            action_name="verify_evidence_llm",
                            elapsed_seconds=self._elapsed_seconds(workflow_started),
                        )
                        repaired_inspection = self.evidence_inspector.inspect_evidence(
                            query=state.original_query,
                            retrieved_chunks=exec_result.retrieved_chunks,
                            mode=ver_mode,
                        )
                        ver_llm_used = 1 if ver_mode in ("llm", "combined") else 0
                        self.budget_controller.record_usage(
                            "verify_evidence_inspection",
                            UsageRecord(
                                inspection_calls=1,
                                llm_calls=ver_llm_used,
                                input_tokens=(
                                    repaired_inspection.input_tokens if ver_llm_used else None
                                ),
                                output_tokens=(
                                    repaired_inspection.output_tokens if ver_llm_used else None
                                ),
                            ),
                            budget_state,
                        )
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
                    self.budget_controller.record_usage(
                        "verify_evidence",
                        UsageRecord(verification_calls=1),
                        budget_state,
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

                    # Step 9: Decide Next Step & Enforce Stopping Conditions
                    if verification.decision == "accept":
                        state.current_results = list(exec_result.retrieved_chunks)
                        state.inspection_history.append(repaired_inspection)
                        state.accepted_chunk_ids = list(repaired_inspection.supporting_chunk_ids)
                        latest_inspection = repaired_inspection
                        consecutive_no_improvement = 0
                        stop_reason = "evidence_sufficient"
                    elif verification.decision == "continue":
                        state.current_results = list(exec_result.retrieved_chunks)
                        state.inspection_history.append(repaired_inspection)
                        state.accepted_chunk_ids = list(repaired_inspection.supporting_chunk_ids)
                        latest_inspection = repaired_inspection
                        consecutive_no_improvement = 0
                        needs_diagnosis = True
                        if self.budget_controller.enabled and budget_state.remaining_attempts <= 0:
                            stop_reason = "max_repair_attempts_reached"
                    else:
                        # Reject degraded/unchanged repair without losing previous valid evidence.
                        state.current_query = prev_query
                        consecutive_no_improvement += 1
                        if (
                            consecutive_no_improvement
                            >= self.settings.max_consecutive_no_improvement
                        ):
                            stop_reason = "consecutive_no_improvement"
                        elif (
                            self.budget_controller.enabled and budget_state.remaining_attempts <= 0
                        ):
                            stop_reason = "max_repair_attempts_reached"

                    self._record_step(
                        workflow_id=workflow_id,
                        step_counter=step_counter,
                        step_name="verify_evidence",
                        status="completed",
                        input_payload={"attempt_number": state.current_iteration},
                        output_payload={
                            "improved": verification.improved,
                            "outcome": verification.outcome,
                            "decision": verification.decision,
                            "improvement_score": verification.improvement_score,
                            "accepted": attempt_accepted,
                            "new_supporting_chunk_ids": verification.new_supporting_chunk_ids,
                            "removed_chunk_ids": verification.removed_chunk_ids,
                            "consecutive_no_improvement": consecutive_no_improvement,
                            "stop_reason": stop_reason,
                            "model_name": verification.model_name,
                            "prompt_version": verification.prompt_version,
                        },
                        started_perf=active_step_t0,
                    )

                    if stop_reason is not None:
                        break

            # Step 10: Grounded Generation or Honest Abstention
            active_step_name = "generate_answer"
            active_step_t0 = time.perf_counter()
            state.transition_to(WorkflowStatus.GENERATING)

            can_generate = (
                latest_inspection.is_sufficient or self.ablation_mode == "no_inspector"
            ) and bool(state.current_results)
            if can_generate:
                gen_decision = self.budget_controller.can_execute(
                    "generate_answer_llm",
                    budget_state,
                    elapsed_seconds=self._elapsed_seconds(workflow_started),
                )
                allow_llm_gen = gen_decision.allowed
                remaining_gen_tokens = (
                    budget_state.remaining_generation_tokens if allow_llm_gen else None
                )
                gen_kwargs: dict[str, Any] = {
                    "query": state.original_query,
                    "retrieval_results": state.current_results,
                    "use_extractive_fallback": request.use_extractive_fallback,
                    "allow_llm": allow_llm_gen,
                }
                gen_sig = inspect.signature(self.generation_service.generate_from_evidence)
                if "max_generation_tokens" in gen_sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in gen_sig.parameters.values()
                ):
                    gen_kwargs["max_generation_tokens"] = remaining_gen_tokens
                gen_resp: GenerationResponse = self.generation_service.generate_from_evidence(
                    **gen_kwargs
                )
                if allow_llm_gen and state.current_results:
                    self.budget_controller.record_usage(
                        "generate_answer",
                        UsageRecord(
                            llm_calls=1,
                            input_tokens=gen_resp.input_tokens,
                            output_tokens=gen_resp.output_tokens,
                        ),
                        budget_state,
                    )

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
                supporting_set = (
                    set(latest_inspection.supporting_chunk_ids)
                    if latest_inspection is not None
                    else set()
                )
                supporting_chunks = [
                    c for c in state.current_results if c.chunk_id in supporting_set
                ]
                final_answer = _build_abstention_answer(
                    abstention_reason=abstention_reason,
                    latest_inspection=latest_inspection,
                    supporting_chunks=supporting_chunks,
                )
                citations = build_source_citations(supporting_chunks)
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
                    "stop_reason": stop_reason,
                },
                output_payload={
                    "target_status": target_status.value,
                    "stop_reason": stop_reason,
                    "abstention_reason": abstention_reason,
                    "generation_model": generation_model,
                    "citation_count": len(citations),
                },
                started_perf=active_step_t0,
            )

            # Step 11: Finalize & Persist Trace
            state.stop_reason = stop_reason
            state.transition_to(target_status)
            elapsed_seconds = self._elapsed_seconds(workflow_started)
            total_duration_ms = round(elapsed_seconds * 1000.0, 2)
            budget_summary = self.budget_controller.get_remaining_budget(
                budget_state,
                elapsed_seconds=elapsed_seconds,
            ).model_dump(mode="json")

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
                stop_reason=stop_reason,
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
            state.stop_reason = "critical_error"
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

            elapsed_seconds = self._elapsed_seconds(workflow_started)
            total_duration_ms = round(elapsed_seconds * 1000.0, 2)
            budget_summary = self.budget_controller.get_remaining_budget(
                budget_state,
                elapsed_seconds=elapsed_seconds,
            ).model_dump(mode="json")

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
                stop_reason="critical_error",
                abstention_reason=None,
                generation_model="unavailable",
                fallback_used=False,
                error_message=error_text,
                total_duration_ms=total_duration_ms,
            )
