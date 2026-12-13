"""Agentic RAG API routes (Phase 9+: evidence inspection and downstream workflow routes)."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.dependencies import get_evidence_inspector, get_retrieval_service
from backend.app.config import Settings, get_settings
from backend.app.schemas.evidence import EvidenceInspectRequest, EvidenceInspectResponse
from backend.app.services.embedding_service import EmbeddingError
from backend.app.services.evidence_inspector import EvidenceInspector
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
