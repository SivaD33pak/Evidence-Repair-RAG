"""Agentic RAG API routes (Phase 9+: evidence inspection and downstream workflow routes)."""

import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.api.dependencies import (
    get_evidence_inspector,
    get_failure_diagnoser,
    get_retrieval_service,
)
from backend.app.config import Settings, get_settings
from backend.app.database import get_db
from backend.app.models.chunk import Chunk
from backend.app.schemas.diagnosis import FailureDiagnoseRequest, FailureDiagnoseResponse
from backend.app.schemas.evidence import EvidenceInspectRequest, EvidenceInspectResponse
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.bm25_service import tokenize
from backend.app.services.embedding_service import EmbeddingError
from backend.app.services.evidence_inspector import (
    EvidenceInspector,
    extract_content_tokens,
    interpret_chunk_relevance,
)
from backend.app.services.failure_diagnoser import FailureDiagnoser
from backend.app.services.reranking_service import RerankingError
from backend.app.services.retrieval_service import InvalidStrategyError, RetrievalService
from backend.app.services.vector_store import VectorStoreError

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


def _collect_read_only_diagnostic_context(
    *,
    payload: FailureDiagnoseRequest,
    resolved_top_k: int,
    retrieved_chunks: list[RetrievalResult],
    original_chunk_ids: list[str],
    retrieval_service: RetrievalService,
    db: Session,
    settings: Settings,
) -> dict[str, Any]:
    """Gather optional read-only cross-strategy, expanded-K, and neighbor chunk signals."""
    context: dict[str, Any] = {"cross_strategy_probed": True}
    probe_notes: list[str] = []
    original_id_set = set(original_chunk_ids)

    if payload.strategy == "vector":
        try:
            bm25_hits = retrieval_service.search(
                query=payload.query, strategy="bm25", top_k=resolved_top_k, rerank=False
            )
            context["bm25_probe_count"] = len(bm25_hits)
        except (InvalidStrategyError, ValueError, EmbeddingError, VectorStoreError) as exc:
            probe_notes.append(f"bm25_probe_skipped: {exc}")
    elif payload.strategy == "bm25":
        try:
            vector_hits = retrieval_service.search(
                query=payload.query, strategy="vector", top_k=resolved_top_k, rerank=False
            )
            context["vector_probe_count"] = len(vector_hits)
        except (InvalidStrategyError, ValueError, EmbeddingError, VectorStoreError) as exc:
            probe_notes.append(f"vector_probe_skipped: {exc}")
    elif not retrieved_chunks:
        for modality, key in (("vector", "vector_probe_count"), ("bm25", "bm25_probe_count")):
            try:
                hits = retrieval_service.search(
                    query=payload.query, strategy=modality, top_k=resolved_top_k, rerank=False
                )
                context[key] = len(hits)
            except (InvalidStrategyError, ValueError, EmbeddingError, VectorStoreError) as exc:
                probe_notes.append(f"{modality}_probe_skipped: {exc}")

    expanded_k = min(
        max(resolved_top_k + 1, settings.rerank_candidates * 2),
        resolved_top_k * settings.diagnosis_expanded_k_multiplier,
    )
    if expanded_k > resolved_top_k:
        try:
            expanded_hits = retrieval_service.search(
                query=payload.query,
                strategy=payload.strategy,
                top_k=expanded_k,
                rerank=False,
                dense_weight=payload.dense_weight,
                bm25_weight=payload.bm25_weight,
                rrf_constant=payload.rrf_constant,
            )
            context["expanded_k_candidate_count"] = len(expanded_hits)
            query_content = extract_content_tokens(payload.query)
            new_relevant_hits = []
            for candidate in expanded_hits:
                if candidate.chunk_id in original_id_set:
                    continue
                cand_tokens = frozenset(tokenize(candidate.text))
                overlap = (
                    len(query_content & cand_tokens) / len(query_content)
                    if query_content
                    else 0.0
                )
                if interpret_chunk_relevance(candidate, overlap) >= settings.evidence_min_relevance:
                    new_relevant_hits.append(candidate)
            context["expanded_k_found_new_candidates"] = bool(new_relevant_hits)
        except (InvalidStrategyError, ValueError, EmbeddingError, VectorStoreError) as exc:
            probe_notes.append(f"expanded_k_probe_skipped: {exc}")

    neighbor_filters = [
        (Chunk.document_id == c.document_id)
        & (Chunk.chunk_index.in_([c.chunk_index - 1, c.chunk_index + 1]))
        for c in retrieved_chunks
        if c.chunk_index is not None and c.chunk_index >= 0
    ]
    if neighbor_filters:
        try:
            neighbor_ids = db.scalars(select(Chunk.id).where(or_(*neighbor_filters))).all()
            missing_neighbors = [nid for nid in neighbor_ids if nid not in original_id_set]
            context["missing_adjacent_neighbor_count"] = len(set(missing_neighbors))
        except SQLAlchemyError as exc:
            probe_notes.append(f"adjacent_neighbor_probe_skipped: {exc}")

    if probe_notes:
        context["probe_notes"] = probe_notes
    return context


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
        diagnostic_context = _collect_read_only_diagnostic_context(
            payload=payload,
            resolved_top_k=resolved_top_k,
            retrieved_chunks=retrieved_chunks,
            original_chunk_ids=original_chunk_ids,
            retrieval_service=retrieval_service,
            db=db,
            settings=settings,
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
