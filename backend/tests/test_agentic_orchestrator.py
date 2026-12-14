"""Unit tests for Phase 12 AgenticOrchestrator, state machine, hard limits, and SQLite traces."""

from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from backend.app.config import Settings
from backend.app.database import Base
from backend.app.models.repair_attempt import RepairAttempt
from backend.app.models.workflow import Workflow
from backend.app.models.workflow_step import WorkflowStep
from backend.app.schemas.agentic import (
    AgenticAnswerRequest,
    InvalidWorkflowTransitionError,
    MinimalBudgetState,
    WorkflowState,
    WorkflowStatus,
)
from backend.app.schemas.diagnosis import RepairActionType
from backend.app.schemas.evidence import EvidenceInspectionResult
from backend.app.schemas.generation import GenerationResponse, SourceCitation
from backend.app.schemas.repair import RepairPlan
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.schemas.verification import VerificationResult
from backend.app.services.agentic_orchestrator import AgenticOrchestrator
from backend.app.services.evidence_inspector import EvidenceInspector
from backend.app.services.failure_diagnoser import FailureDiagnoser
from backend.app.services.repair_executor import RepairExecutor
from backend.app.services.repair_planner import RepairPlanner


@pytest.fixture()
def db_session(tmp_path: Path) -> Generator[Session, None, None]:
    """Isolated SQLite session with all ORM tables created."""
    engine = create_engine(
        f"sqlite:///{tmp_path / 'orchestrator_test.db'}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _chunk(
    chunk_id: str,
    text: str,
    *,
    rank: int = 1,
    score: float = 0.85,
    doc_id: str = "doc_1",
    doc_name: str = "rules.txt",
    chunk_index: int = 0,
    page_number: int = 1,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        document_id=doc_id,
        document_name=doc_name,
        chunk_index=chunk_index,
        page_number=page_number,
        text=text,
        rank=rank,
        score=score,
        score_type="hybrid_weighted_sum",
    )


class _StubRetrievalService:
    """Configurable retrieval stub tracking calls and supporting multiple strategies."""

    def __init__(
        self,
        *,
        by_strategy: dict[str, list[RetrievalResult]] | None = None,
        by_query_substring: dict[str, list[RetrievalResult]] | None = None,
        fail_on_call: int | None = None,
    ) -> None:
        self.by_strategy = by_strategy or {}
        self.by_query_substring = by_query_substring or {}
        self.fail_on_call = fail_on_call
        self.calls: list[tuple[str, str, int | None]] = []

    @property
    def supported_strategies(self) -> list[str]:
        return ["bm25", "hybrid", "rrf", "vector"]

    @property
    def reranker_model_name(self) -> str | None:
        return None

    def search(
        self,
        query: str,
        strategy: str = "vector",
        top_k: int | None = None,
        **_kwargs: Any,
    ) -> list[RetrievalResult]:
        self.calls.append((query, strategy, top_k))
        if self.fail_on_call is not None and len(self.calls) >= self.fail_on_call:
            raise RuntimeError("Simulated retrieval backend outage.")
        for substr, results in self.by_query_substring.items():
            if len(self.calls) > 1 and substr.lower() in query.lower():
                return list(results[:top_k] if top_k else results)
        results = self.by_strategy.get(strategy, self.by_strategy.get("hybrid", []))
        return list(results[:top_k] if top_k else results)

    def rerank_candidates(
        self,
        query: str,
        candidate_chunks: list[RetrievalResult],
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        _ = query
        return list(candidate_chunks[:top_k] if top_k else candidate_chunks)


class _StubGenerationService:
    """Deterministic generation stub counting LLM calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], bool]] = []

    def generate_from_evidence(
        self,
        query: str,
        retrieval_results: list[RetrievalResult],
        *,
        use_extractive_fallback: bool = True,
        allow_llm: bool = True,
    ) -> GenerationResponse:
        _ = use_extractive_fallback
        self.calls.append((query, [c.chunk_id for c in retrieval_results], allow_llm))
        sources = [
            SourceCitation(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                document_name=c.document_name,
                page_number=c.page_number,
                chunk_index=c.chunk_index,
                citation_text=f"Source: {c.document_name}, chunk {c.chunk_id}",
            )
            for c in retrieval_results
        ]
        if not allow_llm:
            return GenerationResponse(
                query=query,
                answer="[Extractive Fallback] " + retrieval_results[0].text,
                sources=sources,
                retrieval_results=retrieval_results,
                generation_model="extractive_fallback",
                fallback_used=True,
            )
        return GenerationResponse(
            query=query,
            answer=f"Grounded answer citing [{retrieval_results[0].chunk_id}].",
            sources=sources,
            retrieval_results=retrieval_results,
            generation_model="llama3.2",
            fallback_used=False,
        )


def _make_orchestrator(
    *,
    db_session: Session,
    retrieval_service: _StubRetrievalService,
    generation_service: _StubGenerationService | None = None,
    settings: Settings | None = None,
    evidence_inspector: EvidenceInspector | None = None,
) -> AgenticOrchestrator:
    cfg = settings or Settings(
        max_repair_attempts=3,
        max_llm_calls=6,
        agentic_cross_strategy_probes=False,
    )
    gen = generation_service or _StubGenerationService()
    return AgenticOrchestrator(
        retrieval_service=retrieval_service,  # type: ignore[arg-type]
        generation_service=gen,  # type: ignore[arg-type]
        evidence_inspector=evidence_inspector or EvidenceInspector(inspection_mode="heuristic"),
        failure_diagnoser=FailureDiagnoser(diagnosis_mode="rule_based"),
        repair_planner=RepairPlanner(planner_mode="rule_based"),
        repair_executor=RepairExecutor(
            retrieval_service=retrieval_service,  # type: ignore[arg-type]
            db=db_session,
            settings=cfg,
        ),
        db=db_session,
        settings=cfg,
    )


def test_orchestrator_happy_path_skips_repair_when_initial_sufficient(
    db_session: Session,
) -> None:
    """Sufficient initial evidence skips diagnosis & repair and persists completed trace."""
    good_chunk = _chunk(
        "c_good",
        "Placement eligibility requires a minimum cumulative CGPA of 7.5 and 85% attendance.",
        score=0.90,
    )
    retrieval = _StubRetrievalService(by_strategy={"hybrid": [good_chunk]})
    gen = _StubGenerationService()
    orchestrator = _make_orchestrator(
        db_session=db_session,
        retrieval_service=retrieval,
        generation_service=gen,
    )

    resp = orchestrator.run_workflow(
        AgenticAnswerRequest(
            query="What minimum CGPA and attendance are required for placement?",
            retrieval_strategy="hybrid",
            top_k=3,
        )
    )

    assert resp.workflow_status == WorkflowStatus.COMPLETED
    assert resp.repair_attempts == []
    assert resp.diagnosis is None
    assert resp.inspection_result is not None and resp.inspection_result.is_sufficient is True
    assert [c.chunk_id for c in resp.initial_evidence] == ["c_good"]
    assert [c.chunk_id for c in resp.accepted_evidence] == ["c_good"]
    assert "c_good" in resp.final_answer
    assert resp.budget_summary["repair_attempts_used"] == 0
    assert resp.budget_summary["llm_calls_used"] == 1

    persisted_wf = db_session.get(Workflow, resp.workflow_id)
    assert persisted_wf is not None
    assert persisted_wf.workflow_status == "completed"
    steps = db_session.scalars(
        select(WorkflowStep)
        .where(WorkflowStep.workflow_id == resp.workflow_id)
        .order_by(WorkflowStep.step_index)
    ).all()
    assert [s.step_name for s in steps] == [
        "create_workflow",
        "initial_retrieval",
        "inspect_evidence",
        "generate_answer",
    ]


def test_orchestrator_repair_path_recovers_missing_aspect_and_preserves_initial(
    db_session: Session,
) -> None:
    """Insufficient initial evidence triggers diagnosis -> decomposition repair -> generation."""
    cgpa_chunk = _chunk(
        "c_cgpa",
        "Placement eligibility requires a minimum cumulative CGPA of 7.5.",
        score=0.82,
    )
    curfew_chunk = _chunk(
        "c_curfew",
        "Hostel curfew for all undergraduate residents is 10:30 PM.",
        rank=2,
        score=0.84,
        chunk_index=1,
    )
    retrieval = _StubRetrievalService(
        by_strategy={"hybrid": [cgpa_chunk]},
        by_query_substring={
            "hostel curfew": [curfew_chunk],
            "minimum cgpa": [cgpa_chunk],
        },
    )
    orchestrator = _make_orchestrator(db_session=db_session, retrieval_service=retrieval)

    resp = orchestrator.run_workflow(
        AgenticAnswerRequest(
            query="What is the minimum CGPA and what is the hostel curfew?",
            retrieval_strategy="hybrid",
            top_k=3,
        )
    )

    assert resp.workflow_status == WorkflowStatus.COMPLETED
    assert len(resp.repair_attempts) == 1
    assert (
        resp.repair_attempts[0].repair_plan.selected_action
        == RepairActionType.QUERY_DECOMPOSITION
    )
    assert resp.repair_attempts[0].accepted is True
    assert resp.repair_attempts[0].verification_result.decision == "accept"
    assert [c.chunk_id for c in resp.initial_evidence] == ["c_cgpa"]
    assert {c.chunk_id for c in resp.accepted_evidence} == {"c_cgpa", "c_curfew"}
    assert resp.inspection_result is not None and resp.inspection_result.is_sufficient is True

    db_attempts = db_session.scalars(
        select(RepairAttempt).where(RepairAttempt.workflow_id == resp.workflow_id)
    ).all()
    assert len(db_attempts) == 1
    assert db_attempts[0].accepted is True


def test_orchestrator_rejects_degraded_repair_and_preserves_previous_evidence(
    db_session: Session,
) -> None:
    """Worse/empty repair results are rejected without overwriting prior valid chunks."""
    partial_chunk = _chunk(
        "c_partial",
        "Placement eligibility requires a minimum cumulative CGPA of 7.5.",
        score=0.75,
    )
    retrieval = _StubRetrievalService(
        by_strategy={
            "hybrid": [partial_chunk],
            "rrf": [],
            "vector": [],
            "bm25": [],
        }
    )
    cfg = Settings(
        max_repair_attempts=1,
        max_llm_calls=4,
        agentic_cross_strategy_probes=False,
    )
    orchestrator = _make_orchestrator(
        db_session=db_session,
        retrieval_service=retrieval,
        settings=cfg,
    )

    resp = orchestrator.run_workflow(
        AgenticAnswerRequest(
            query="What is the minimum CGPA and what is the hostel curfew?",
            retrieval_strategy="hybrid",
            top_k=3,
        )
    )

    assert resp.workflow_status == WorkflowStatus.ABSTAINED
    assert resp.stop_reason == "max_repair_attempts_reached"
    assert len(resp.repair_attempts) == 1
    assert resp.repair_attempts[0].accepted is False
    assert resp.repair_attempts[0].verification_result.decision == "reject"
    assert resp.repair_attempts[0].verification_result.is_preliminary is False
    # Previous better evidence is preserved instead of overwritten by empty repair
    assert [c.chunk_id for c in resp.accepted_evidence] == ["c_partial"]
    assert resp.abstention_reason == "repair_attempts_unsuccessful"


def test_orchestrator_enforces_max_repair_attempts_and_max_llm_calls(
    db_session: Session,
) -> None:
    """Hard limits MAX_REPAIR_ATTEMPTS and MAX_LLM_CALLS are never exceeded."""
    weak_chunk = _chunk("c_weak", "Unrelated campus notice about holidays.", score=0.10)
    retrieval = _StubRetrievalService(by_strategy={"hybrid": [weak_chunk]})
    gen = _StubGenerationService()
    cfg = Settings(
        max_repair_attempts=2,
        max_llm_calls=1,
        max_consecutive_no_improvement=3,
        agentic_cross_strategy_probes=False,
        repair_llm_enabled=True,
    )
    orchestrator = _make_orchestrator(
        db_session=db_session,
        retrieval_service=retrieval,
        generation_service=gen,
        settings=cfg,
    )

    resp = orchestrator.run_workflow(
        AgenticAnswerRequest(
            query="What is the quantum cryptography exam syllabus?",
            retrieval_strategy="hybrid",
            top_k=3,
        )
    )

    assert resp.workflow_status == WorkflowStatus.ABSTAINED
    assert resp.stop_reason == "max_repair_attempts_reached"
    assert len(resp.repair_attempts) <= 2
    assert resp.budget_summary["repair_attempts_used"] <= 2
    assert resp.budget_summary["llm_calls_used"] <= 1


def test_orchestrator_stops_on_consecutive_no_improvement_and_budget_exhaustion(
    db_session: Session,
) -> None:
    """Stopping conditions #3 (budget_exhausted) and #5 (consecutive_no_improvement)."""
    partial_chunk = _chunk(
        "c_partial",
        "Placement eligibility requires a minimum cumulative CGPA of 7.5.",
        score=0.80,
    )
    retrieval = _StubRetrievalService(by_strategy={"hybrid": [partial_chunk]})
    # Condition #5: 2 consecutive non-improving attempts stop before max_repair_attempts=5
    cfg_consec = Settings(
        max_repair_attempts=5,
        max_consecutive_no_improvement=2,
        max_llm_calls=6,
        agentic_cross_strategy_probes=False,
    )
    orch_consec = _make_orchestrator(
        db_session=db_session,
        retrieval_service=retrieval,
        settings=cfg_consec,
    )
    resp_consec = orch_consec.run_workflow(
        AgenticAnswerRequest(
            query="What is the minimum CGPA and what is the hostel curfew?",
            retrieval_strategy="hybrid",
            top_k=3,
        )
    )
    assert resp_consec.workflow_status == WorkflowStatus.ABSTAINED
    assert resp_consec.stop_reason == "consecutive_no_improvement"
    assert resp_consec.abstention_reason == "repair_attempts_unsuccessful"
    assert len(resp_consec.repair_attempts) == 2

    # Condition #3: MAX_LLM_CALLS exhausted when query_rewriting is requested in Step 6
    cfg_budget = Settings(
        max_repair_attempts=3,
        max_llm_calls=1,
        agentic_cross_strategy_probes=False,
        repair_llm_enabled=True,
    )
    orch_budget = _make_orchestrator(
        db_session=db_session,
        retrieval_service=retrieval,
        settings=cfg_budget,
        evidence_inspector=EvidenceInspector(inspection_mode="heuristic"),
    )
    # Simulate an LLM-capable Step 3 inspection consuming the single allowed LLM call,
    # then a planner selecting query_rewriting so Step 6 budget_check denies execution.
    orch_budget.repair_planner.plan_repair = lambda **_kwargs: RepairPlan(  # type: ignore[method-assign]
        selected_action=RepairActionType.QUERY_REWRITING,
        action_parameters={},
        reason="Rewrite terminology.",
        expected_improvement="Match corpus phrasing.",
        estimated_cost=2.5,
    )
    resp_budget = orch_budget.run_workflow(
        AgenticAnswerRequest(
            query="What is the remuneration policy for research interns?",
            retrieval_strategy="hybrid",
            top_k=3,
            inspection_mode="combined",  # Consumes the 1 allowed LLM call in Step 3
        )
    )
    assert resp_budget.workflow_status == WorkflowStatus.BUDGET_EXHAUSTED
    assert resp_budget.stop_reason == "budget_exhausted"
    assert resp_budget.abstention_reason == "budget_exhausted"


def test_orchestrator_abstention_reasons_for_incomplete_and_contradictory_evidence(
    db_session: Session,
) -> None:
    """Abstention distinguishes evidence_incomplete and evidence_contradictory."""
    partial_chunk = _chunk(
        "c_cgpa",
        "Placement eligibility requires a minimum cumulative CGPA of 7.5.",
        score=0.84,
    )
    orch_inc = _make_orchestrator(
        db_session=db_session,
        retrieval_service=_StubRetrievalService(by_strategy={"hybrid": [partial_chunk]}),
    )
    resp_inc = orch_inc.run_workflow(
        AgenticAnswerRequest(
            query="What is the minimum CGPA and what is the hostel curfew?",
            retrieval_strategy="hybrid",
            top_k=3,
            enable_repair=False,
        )
    )
    assert resp_inc.workflow_status == WorkflowStatus.ABSTAINED
    assert resp_inc.abstention_reason == "evidence_incomplete"
    assert [c.chunk_id for c in resp_inc.citations] == ["c_cgpa"]

    c_con1 = _chunk(
        "c_con1",
        "Campus placement eligibility requires a minimum cumulative CGPA of 7.0.",
        rank=1,
        score=0.88,
    )
    c_con2 = _chunk(
        "c_con2",
        "Campus placement eligibility requires a minimum cumulative CGPA of 8.5.",
        rank=2,
        score=0.85,
        chunk_index=1,
    )
    orch_con = _make_orchestrator(
        db_session=db_session,
        retrieval_service=_StubRetrievalService(by_strategy={"hybrid": [c_con1, c_con2]}),
    )
    resp_con = orch_con.run_workflow(
        AgenticAnswerRequest(
            query="What minimum CGPA is required for campus placement?",
            retrieval_strategy="hybrid",
            top_k=3,
            enable_repair=False,
        )
    )
    assert resp_con.workflow_status == WorkflowStatus.ABSTAINED
    assert resp_con.abstention_reason == "evidence_contradictory"
    assert "conflicting" in resp_con.final_answer.lower()


def test_orchestrator_stops_on_critical_error_inside_repair_loop(
    db_session: Session,
) -> None:
    """Stopping condition #6: critical error during repair/verification stops loop cleanly."""
    partial_chunk = _chunk(
        "c_cgpa",
        "Placement eligibility requires a minimum cumulative CGPA of 7.5.",
        score=0.80,
    )
    failing_on_repair = _StubRetrievalService(
        by_strategy={"hybrid": [partial_chunk]},
        fail_on_call=2,
    )

    def _boom_verifier(
        _q: str,
        _p: list[RetrievalResult],
        _r: list[RetrievalResult],
        _pi: EvidenceInspectionResult,
        _ri: EvidenceInspectionResult,
    ) -> VerificationResult:
        raise RuntimeError("Unexpected verifier failure.")

    orchestrator = _make_orchestrator(
        db_session=db_session,
        retrieval_service=failing_on_repair,
    )
    orchestrator._verifier = _boom_verifier
    resp = orchestrator.run_workflow(
        AgenticAnswerRequest(
            query="What is the minimum CGPA and what is the hostel curfew?",
            retrieval_strategy="hybrid",
            top_k=3,
        )
    )
    assert resp.workflow_status == WorkflowStatus.FAILED
    assert resp.stop_reason == "critical_error"
    assert resp.error_message is not None


def test_orchestrator_abstains_honestly_when_no_actions_remain(
    db_session: Session,
) -> None:
    """When all eligible repair actions are exhausted, workflow abstains without fabricating."""
    retrieval = _StubRetrievalService(by_strategy={"hybrid": []})
    cfg = Settings(
        max_repair_attempts=10,
        max_consecutive_no_improvement=10,
        max_llm_calls=6,
        agentic_cross_strategy_probes=False,
        repair_llm_enabled=False,
    )
    orchestrator = _make_orchestrator(
        db_session=db_session,
        retrieval_service=retrieval,
        settings=cfg,
    )

    resp = orchestrator.run_workflow(
        AgenticAnswerRequest(
            query="What is the campus swimming pool timing?",
            retrieval_strategy="hybrid",
            top_k=3,
        )
    )

    assert resp.workflow_status == WorkflowStatus.ABSTAINED
    assert resp.stop_reason == "no_valid_action"
    assert resp.abstention_reason == "evidence_not_found"
    assert "abstain" in resp.final_answer.lower()
    assert resp.citations == []


def test_workflow_state_rejects_invalid_status_transitions() -> None:
    """WorkflowState.transition_to enforces valid transitions and rejects invalid jumps."""
    state = WorkflowState(
        workflow_id="wf_test123",
        original_query="Test query",
        current_query="Test query",
        maximum_iterations=3,
        budget_state=MinimalBudgetState(max_repair_attempts=3, max_llm_calls=6),
    )

    with pytest.raises(InvalidWorkflowTransitionError):
        state.transition_to(WorkflowStatus.COMPLETED)

    with pytest.raises(InvalidWorkflowTransitionError):
        state.transition_to(WorkflowStatus.EXECUTING_REPAIR)

    assert state.transition_to(WorkflowStatus.RETRIEVING) == WorkflowStatus.RETRIEVING
    assert state.transition_to(WorkflowStatus.INSPECTING) == WorkflowStatus.INSPECTING
    assert state.transition_to(WorkflowStatus.GENERATING) == WorkflowStatus.GENERATING
    assert state.transition_to(WorkflowStatus.COMPLETED) == WorkflowStatus.COMPLETED

    with pytest.raises(InvalidWorkflowTransitionError):
        state.transition_to(WorkflowStatus.RETRIEVING)


def test_orchestrator_records_critical_errors_cleanly_in_sqlite(
    db_session: Session,
) -> None:
    """Critical runtime errors persist failed status and error_message on workflow and step."""
    failing_retrieval = _StubRetrievalService(fail_on_call=1)
    orchestrator = _make_orchestrator(
        db_session=db_session,
        retrieval_service=failing_retrieval,
    )

    resp = orchestrator.run_workflow(
        AgenticAnswerRequest(
            query="What is the minimum CGPA?",
            retrieval_strategy="hybrid",
            top_k=3,
        )
    )

    assert resp.workflow_status == WorkflowStatus.FAILED
    assert resp.error_message is not None
    assert "initial_retrieval failed" in resp.error_message

    persisted_wf = db_session.get(Workflow, resp.workflow_id)
    assert persisted_wf is not None
    assert persisted_wf.workflow_status == "failed"
    assert persisted_wf.error_message == resp.error_message

    steps = db_session.scalars(
        select(WorkflowStep)
        .where(WorkflowStep.workflow_id == resp.workflow_id)
        .order_by(WorkflowStep.step_index)
    ).all()
    assert any(s.step_name == "initial_retrieval" and s.status == "failed" for s in steps)
    failed_step = next(s for s in steps if s.status == "failed")
    assert failed_step.error_message is not None
    assert "Simulated retrieval backend outage" in failed_step.error_message


def test_orchestrator_budget_controller_enforces_chunk_duration_and_token_limits(
    db_session: Session,
) -> None:
    """BudgetController enforces candidate, duration, and token limits and persists summary."""
    partial_chunk = _chunk(
        "c_cgpa",
        "Placement eligibility requires a minimum cumulative CGPA of 7.5.",
        score=0.82,
    )
    retrieval = _StubRetrievalService(by_strategy={"hybrid": [partial_chunk]})

    # 1. MAX_CANDIDATE_CHUNKS exhausted after initial retrieval (1) blocks repair loop cleanly
    cfg_chunks = Settings(
        max_repair_attempts=3,
        max_llm_calls=6,
        max_candidate_chunks=1,
        agentic_cross_strategy_probes=False,
    )
    orch_chunks = _make_orchestrator(
        db_session=db_session,
        retrieval_service=retrieval,
        settings=cfg_chunks,
    )
    resp_chunks = orch_chunks.run_workflow(
        AgenticAnswerRequest(
            query="What is the minimum CGPA and what is the hostel curfew?",
            retrieval_strategy="hybrid",
            top_k=1,
        )
    )
    assert resp_chunks.workflow_status == WorkflowStatus.BUDGET_EXHAUSTED
    assert resp_chunks.stop_reason == "budget_exhausted"
    assert resp_chunks.abstention_reason == "budget_exhausted"
    assert [c.chunk_id for c in resp_chunks.accepted_evidence] == ["c_cgpa"]
    summary = resp_chunks.budget_summary
    assert summary["initial_budget"]["max_candidate_chunks"] == 1
    assert summary["consumed_budget"]["retrieved_candidate_count"] == 1
    assert summary["remaining_budget"]["candidate_chunks"] == 0
    assert summary["tokens_available"] is False
    assert summary["input_tokens"] is None
    assert summary["output_tokens"] is None
    assert summary["estimated_internal_cost"] >= 0.0

    persisted = db_session.get(Workflow, resp_chunks.workflow_id)
    assert persisted is not None
    assert persisted.budget_summary["tokens_available"] is False
    assert persisted.budget_summary["estimated_internal_cost"] == summary["estimated_internal_cost"]

    # 2. MAX_WORKFLOW_DURATION_SECONDS exhaustion stops gracefully
    cfg_dur = Settings(
        max_repair_attempts=3,
        max_llm_calls=6,
        max_workflow_duration_seconds=0.00001,
        agentic_cross_strategy_probes=False,
    )
    orch_dur = _make_orchestrator(
        db_session=db_session,
        retrieval_service=retrieval,
        settings=cfg_dur,
    )
    resp_dur = orch_dur.run_workflow(
        AgenticAnswerRequest(
            query="What is the minimum CGPA and what is the hostel curfew?",
            retrieval_strategy="hybrid",
            top_k=1,
        )
    )
    assert resp_dur.workflow_status == WorkflowStatus.BUDGET_EXHAUSTED
    assert resp_dur.stop_reason == "budget_exhausted"

    # 3. Observed Ollama tokens are accumulated without fabrication and capped by MAX_CONTEXT_TOKENS
    good_chunk = _chunk(
        "c_good",
        "Placement eligibility requires a minimum cumulative CGPA of 7.5 and 85% attendance.",
        score=0.90,
    )

    class _TokenGenStub(_StubGenerationService):
        def generate_from_evidence(
            self,
            query: str,
            retrieval_results: list[RetrievalResult],
            *,
            use_extractive_fallback: bool = True,
            allow_llm: bool = True,
            max_generation_tokens: int | None = None,
        ) -> GenerationResponse:
            _ = max_generation_tokens
            res = super().generate_from_evidence(
                query,
                retrieval_results,
                use_extractive_fallback=use_extractive_fallback,
                allow_llm=allow_llm,
            )
            return res.model_copy(update={"input_tokens": 111, "output_tokens": 29})

    orch_tok = _make_orchestrator(
        db_session=db_session,
        retrieval_service=_StubRetrievalService(by_strategy={"hybrid": [good_chunk]}),
        generation_service=_TokenGenStub(),
    )
    resp_tok = orch_tok.run_workflow(
        AgenticAnswerRequest(
            query="What minimum CGPA and attendance are required for placement?",
            retrieval_strategy="hybrid",
            top_k=3,
        )
    )
    assert resp_tok.workflow_status == WorkflowStatus.COMPLETED
    assert resp_tok.budget_summary["tokens_available"] is True
    assert resp_tok.budget_summary["input_tokens"] == 111
    assert resp_tok.budget_summary["output_tokens"] == 29
    assert resp_tok.budget_summary["total_tokens"] == 140
