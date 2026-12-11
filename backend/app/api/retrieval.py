"""Vector retrieval and cross-encoder reranking API routes."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.dependencies import get_retrieval_service
from backend.app.config import Settings, get_settings
from backend.app.schemas.retrieval import (
    RerankRequest,
    RerankResponse,
    VectorSearchRequest,
    VectorSearchResponse,
)
from backend.app.services.embedding_service import EmbeddingError
from backend.app.services.reranking_service import RerankingError
from backend.app.services.retrieval_service import InvalidStrategyError, RetrievalService
from backend.app.services.vector_store import VectorStoreError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/retrieval", tags=["Retrieval"])


@router.post("/vector", response_model=VectorSearchResponse)
def vector_search(
    payload: VectorSearchRequest,
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> VectorSearchResponse:
    """Search indexed document chunks using dense vector similarity."""
    top_k = payload.top_k if payload.top_k is not None else settings.default_top_k
    try:
        results = retrieval_service.vector_search(query=payload.query, top_k=top_k)
    except (InvalidStrategyError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (EmbeddingError, VectorStoreError) as exc:
        logger.exception("Vector retrieval failed for query %r", payload.query)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return VectorSearchResponse(
        query=payload.query,
        top_k=top_k,
        strategy="vector",
        results=results,
    )


@router.post("/rerank", response_model=RerankResponse)
def rerank_search(
    payload: RerankRequest,
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> RerankResponse:
    """Retrieve candidate chunks (or accept explicit candidates) and optionally rerank them."""
    final_top_k = payload.top_k if payload.top_k is not None else settings.final_top_k
    initial_top_k = (
        payload.initial_top_k
        if payload.initial_top_k is not None
        else settings.initial_retrieval_top_k
    )

    try:
        if payload.candidates is not None:
            resolved_initial_k = len(payload.candidates)
            if payload.rerank:
                results = retrieval_service.rerank_candidates(
                    query=payload.query,
                    candidate_chunks=payload.candidates,
                    top_k=final_top_k,
                )
            else:
                results = payload.candidates[:final_top_k]
        else:
            resolved_initial_k = initial_top_k
            results = retrieval_service.search(
                query=payload.query,
                strategy=payload.strategy,
                top_k=final_top_k,
                rerank=payload.rerank,
                initial_top_k=initial_top_k if payload.rerank else None,
            )
    except (InvalidStrategyError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (EmbeddingError, VectorStoreError, RerankingError) as exc:
        logger.exception("Retrieval rerank failed for query %r", payload.query)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return RerankResponse(
        query=payload.query,
        strategy=payload.strategy,
        reranked=payload.rerank,
        reranker_model=retrieval_service.reranker_model_name if payload.rerank else None,
        initial_top_k=resolved_initial_k,
        top_k=final_top_k,
        results=results,
    )
