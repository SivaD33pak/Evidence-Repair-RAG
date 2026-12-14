"""Agentic RAG API routes (Phase 9+: evidence inspection and downstream workflow routes)."""

import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.app.api.dependencies import (
    get_agentic_orchestrator,
    get_evidence_inspector,
    get_failure_diagnoser,
    get_retrieval_service,
)
from backend.app.config import Settings, get_settings
from backend.app.database import get_db
from backend.app.schemas.agentic import (
    AgenticAnswerRequest,
    AgenticAnswerResponse,
    WorkflowDetailResponse,
    WorkflowListResponse,
    WorkflowTraceResponse,
)
from backend.app.schemas.diagnosis import FailureDiagnoseRequest, FailureDiagnoseResponse
from backend.app.schemas.evidence import EvidenceInspectRequest, EvidenceInspectResponse
from backend.app.services import workflow_logger
from backend.app.services.agentic_orchestrator import AgenticOrchestrator
from backend.app.services.diagnostic_probes import collect_read_only_diagnostic_context
from backend.app.services.embedding_service import EmbeddingError
from backend.app.services.evidence_inspector import EvidenceInspector
from backend.app.services.failure_diagnoser import FailureDiagnoser
from backend.app.services.reranking_service import RerankingError
from backend.app.services.retrieval_service import InvalidStrategyError, RetrievalService
from backend.app.services.vector_store import VectorStoreError
from backend.app.services.workflow_logger import WorkflowNotFoundError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/agentic", tags=["Agentic"])


@router.post("/inspect", response_model=EvidenceInspectResponse)
def inspect_retrieved_evidence(
    payload: EvidenceInspectRequest,
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    evidence_inspector: Annotated[EvidenceInspector, Depends(get_evidence_inspector)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> EvidenceInspectResponse:
    """Retrieve passages via RetrievalService and inspect evidence sufficiency."""
    use_rerank = settings.reranking_enabled if payload.rerank is None else payload.rerank
    default_k = settings.final_top_k if use_rerank else settings.default_top_k
    resolved_top_k = payload.top_k if payload.top_k is not None else default_k

    try:
        retrieved_chunks = retrieval_service.search(
            query=payload.query,
            strategy=payload.strategy,
            top_k=resolved_top_k,
            rerank=use_rerank,
            initial_top_k=payload.initial_top_k,
            dense_weight=payload.dense_weight,
            bm25_weight=payload.bm25_weight,
            rrf_constant=payload.rrf_constant,
        )
    except (InvalidStrategyError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (EmbeddingError, VectorStoreError, RerankingError) as exc:
        logger.exception(
            "Retrieval failed during evidence inspection for query %r", payload.query
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    inspection_result = evidence_inspector.inspect_evidence(
        query=payload.query,
        retrieved_chunks=retrieved_chunks,
        mode=payload.inspection_mode,
    )
    was_reranked = any(chunk.reranked for chunk in retrieved_chunks)

    return EvidenceInspectResponse(
        query=payload.query,
        strategy=payload.strategy,
        top_k=resolved_top_k,
        reranked=was_reranked,
        inspection_result=inspection_result,
        retrieved_chunks=retrieved_chunks,
    )


@router.post("/diagnose", response_model=FailureDiagnoseResponse)
def diagnose_retrieval_failure(
    payload: FailureDiagnoseRequest,
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    evidence_inspector: Annotated[EvidenceInspector, Depends(get_evidence_inspector)],
    failure_diagnoser: Annotated[FailureDiagnoser, Depends(get_failure_diagnoser)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> FailureDiagnoseResponse:
    """Retrieve passages, inspect sufficiency, and diagnose any retrieval failure."""
    use_rerank = settings.reranking_enabled if payload.rerank is None else payload.rerank
    default_k = settings.final_top_k if use_rerank else settings.default_top_k
    resolved_top_k = payload.top_k if payload.top_k is not None else default_k

    try:
        retrieved_chunks = retrieval_service.search(
            query=payload.query,
            strategy=payload.strategy,
            top_k=resolved_top_k,
            rerank=use_rerank,
            initial_top_k=payload.initial_top_k,
            dense_weight=payload.dense_weight,
            bm25_weight=payload.bm25_weight,
            rrf_constant=payload.rrf_constant,
        )
    except (InvalidStrategyError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (EmbeddingError, VectorStoreError, RerankingError) as exc:
        logger.exception(
            "Retrieval failed during failure diagnosis for query %r", payload.query
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    original_chunk_ids = [chunk.chunk_id for chunk in retrieved_chunks]
    inspection_result = evidence_inspector.inspect_evidence(
        query=payload.query,
        retrieved_chunks=retrieved_chunks,
        mode=payload.inspection_mode,
    )

    diagnostic_context: dict[str, Any] | None = None
    if payload.enable_cross_strategy_probes and not inspection_result.is_sufficient:
        diagnostic_context, _ = collect_read_only_diagnostic_context(
            query=payload.query,
            strategy=payload.strategy,
            resolved_top_k=resolved_top_k,
            retrieved_chunks=retrieved_chunks,
            original_chunk_ids=original_chunk_ids,
            retrieval_service=retrieval_service,
            db=db,
            settings=settings,
            dense_weight=payload.dense_weight,
            bm25_weight=payload.bm25_weight,
            rrf_constant=payload.rrf_constant,
        )

    diagnosis = failure_diagnoser.diagnose_failure(
        query=payload.query,
        retrieved_chunks=retrieved_chunks,
        inspection_result=inspection_result,
        diagnostic_context=diagnostic_context,
        mode=payload.diagnosis_mode,
        policy=payload.diagnosis_policy,
    )
    was_reranked = any(chunk.reranked for chunk in retrieved_chunks)

    return FailureDiagnoseResponse(
        query=payload.query,
        strategy=payload.strategy,
        top_k=resolved_top_k,
        reranked=was_reranked,
        original_chunk_ids=original_chunk_ids,
        retrieved_chunks=retrieved_chunks,
        inspection_result=inspection_result,
        primary_failure=diagnosis.primary_failure,
        secondary_failures=diagnosis.secondary_failures,
        diagnostic_signals=diagnosis.diagnostic_signals,
        recommended_actions=diagnosis.recommended_actions,
        explanation=diagnosis.explanation,
        diagnosis_method=diagnosis.diagnosis_method,
    )


@router.post("/answer", response_model=AgenticAnswerResponse)
def run_agentic_answer(
    payload: AgenticAnswerRequest,
    orchestrator: Annotated[AgenticOrchestrator, Depends(get_agentic_orchestrator)],
) -> AgenticAnswerResponse:
    """Execute the complete Phase 12 Evidence-Repair RAG workflow."""
    try:
        return orchestrator.run_workflow(payload)
    except (InvalidStrategyError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get("/workflows", response_model=WorkflowListResponse)
def list_stored_workflows(
    db: Annotated[Session, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    workflow_status: Annotated[str | None, Query()] = None,
) -> WorkflowListResponse:
    """List persisted Evidence-Repair workflows ordered newest-first."""
    rows, total = workflow_logger.list_workflows(
        db,
        limit=limit,
        offset=offset,
        workflow_status=workflow_status,
    )
    summaries = [workflow_logger.to_workflow_summary(row) for row in rows]
    return WorkflowListResponse(workflows=summaries, total=total)


@router.get("/workflows/{workflow_id}", response_model=WorkflowDetailResponse)
def get_stored_workflow(
    workflow_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> WorkflowDetailResponse:
    """Retrieve full persisted workflow details without re-running retrieval or LLMs."""
    try:
        row = workflow_logger.get_workflow(db, workflow_id)
    except WorkflowNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return workflow_logger.to_workflow_detail(row)


@router.get("/workflows/{workflow_id}/trace", response_model=WorkflowTraceResponse)
def get_stored_workflow_trace(
    workflow_id: str,
    db: Annotated[Session, Depends(get_db)],
) -> WorkflowTraceResponse:
    """Retrieve chronological workflow steps and repair attempts for a workflow."""
    try:
        row = workflow_logger.get_workflow(db, workflow_id)
    except WorkflowNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return workflow_logger.to_workflow_trace(row)
