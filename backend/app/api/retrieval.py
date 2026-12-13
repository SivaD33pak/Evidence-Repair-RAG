"""Vector, BM25, hybrid retrieval, and cross-encoder reranking API routes."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.dependencies import get_retrieval_service
from backend.app.config import Settings, get_settings
from backend.app.schemas.retrieval import (
    RerankRequest,
    RerankResponse,
    SearchRequest,
    SearchResponse,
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


@router.post("/search", response_model=SearchResponse)
def unified_search(
    payload: SearchRequest,
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> SearchResponse:
    """Search indexed document chunks via vector, BM25, or weighted hybrid retrieval."""
    use_rerank = settings.reranking_enabled if payload.rerank is None else payload.rerank
    default_k = settings.final_top_k if use_rerank else settings.default_top_k
    resolved_top_k = payload.top_k if payload.top_k is not None else default_k

    is_hybrid = payload.strategy == "hybrid"
    is_rrf = payload.strategy == "rrf"
    resolved_dense_w = (
        (payload.dense_weight if payload.dense_weight is not None else settings.dense_weight)
        if is_hybrid
        else None
    )
    resolved_bm25_w = (
        (payload.bm25_weight if payload.bm25_weight is not None else settings.bm25_weight)
        if is_hybrid
        else None
    )
    resolved_rrf_k = (
        (payload.rrf_constant if payload.rrf_constant is not None else settings.rrf_constant)
        if is_rrf
        else None
    )
    resolved_initial_k: int | None = None
    if use_rerank or is_hybrid or is_rrf:
        resolved_initial_k = (
            payload.initial_top_k
            if payload.initial_top_k is not None
            else max(settings.initial_retrieval_top_k, resolved_top_k)
        )

    try:
        results = retrieval_service.search(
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
            "Retrieval failed for strategy %r, query %r", payload.strategy, payload.query
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return SearchResponse(
        query=payload.query,
        strategy=payload.strategy,
        top_k=resolved_top_k,
        initial_top_k=resolved_initial_k,
        dense_weight=resolved_dense_w,
        bm25_weight=resolved_bm25_w,
        rrf_constant=resolved_rrf_k,
        reranked=use_rerank,
        reranker_model=retrieval_service.reranker_model_name if use_rerank else None,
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
        logger.exception("Retrieval rerank failed for query %r", payload.query)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    resolved_rrf_k = (
        (payload.rrf_constant if payload.rrf_constant is not None else settings.rrf_constant)
        if payload.candidates is None and payload.strategy == "rrf"
        else None
    )

    return RerankResponse(
        query=payload.query,
        strategy=payload.strategy,
        rrf_constant=resolved_rrf_k,
        reranked=payload.rerank,
        reranker_model=retrieval_service.reranker_model_name if payload.rerank else None,
        initial_top_k=resolved_initial_k,
        top_k=final_top_k,
        results=results,
    )
