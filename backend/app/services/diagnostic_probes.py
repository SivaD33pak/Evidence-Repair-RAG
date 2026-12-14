"""Shared read-only diagnostic probe helper for Phase 10 diagnosis and Phase 12 orchestration."""

from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.config import Settings
from backend.app.models.chunk import Chunk
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.bm25_service import tokenize
from backend.app.services.embedding_service import EmbeddingError
from backend.app.services.evidence_inspector import (
    extract_content_tokens,
    interpret_chunk_relevance,
)
from backend.app.services.retrieval_service import InvalidStrategyError, RetrievalService
from backend.app.services.vector_store import VectorStoreError


def collect_read_only_diagnostic_context(
    *,
    query: str,
    strategy: str,
    resolved_top_k: int,
    retrieved_chunks: list[RetrievalResult],
    original_chunk_ids: list[str],
    retrieval_service: RetrievalService,
    db: Session,
    settings: Settings,
    dense_weight: float | None = None,
    bm25_weight: float | None = None,
    rrf_constant: int | None = None,
) -> tuple[dict[str, Any], int]:
    """Gather read-only cross-strategy, expanded-K, and neighbor chunk signals.

    Returns ``(context_dict, retrieval_calls_made)``.
    """
    context: dict[str, Any] = {"cross_strategy_probed": True}
    probe_notes: list[str] = []
    original_id_set = set(original_chunk_ids)
    retrieval_calls = 0
    probe_candidate_count = 0

    if strategy == "vector":
        try:
            bm25_hits = retrieval_service.search(
                query=query, strategy="bm25", top_k=resolved_top_k, rerank=False
            )
            retrieval_calls += 1
            probe_candidate_count += len(bm25_hits)
            context["bm25_probe_count"] = len(bm25_hits)
        except (InvalidStrategyError, ValueError, EmbeddingError, VectorStoreError) as exc:
            probe_notes.append(f"bm25_probe_skipped: {exc}")
    elif strategy == "bm25":
        try:
            vector_hits = retrieval_service.search(
                query=query, strategy="vector", top_k=resolved_top_k, rerank=False
            )
            retrieval_calls += 1
            probe_candidate_count += len(vector_hits)
            context["vector_probe_count"] = len(vector_hits)
        except (InvalidStrategyError, ValueError, EmbeddingError, VectorStoreError) as exc:
            probe_notes.append(f"vector_probe_skipped: {exc}")
    elif not retrieved_chunks:
        for modality, key in (("vector", "vector_probe_count"), ("bm25", "bm25_probe_count")):
            try:
                hits = retrieval_service.search(
                    query=query, strategy=modality, top_k=resolved_top_k, rerank=False
                )
                retrieval_calls += 1
                probe_candidate_count += len(hits)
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
                query=query,
                strategy=strategy,
                top_k=expanded_k,
                rerank=False,
                dense_weight=dense_weight,
                bm25_weight=bm25_weight,
                rrf_constant=rrf_constant,
            )
            retrieval_calls += 1
            probe_candidate_count += len(expanded_hits)
            context["expanded_k_candidate_count"] = len(expanded_hits)
            query_content = extract_content_tokens(query)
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
    context["probe_candidate_count"] = probe_candidate_count
    return context, retrieval_calls
