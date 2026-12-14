"""FastAPI dependency providers for shared Phase 2+ retrieval services."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.database import get_db
from backend.app.services.agentic_orchestrator import AgenticOrchestrator
from backend.app.services.bm25_service import BM25Service
from backend.app.services.budget_controller import BudgetController
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.evidence_inspector import EvidenceInspector
from backend.app.services.evidence_verifier import EvidenceVerifier
from backend.app.services.failure_diagnoser import FailureDiagnoser
from backend.app.services.generation_service import GenerationService
from backend.app.services.repair_executor import RepairExecutor
from backend.app.services.repair_planner import RepairPlanner
from backend.app.services.reranking_service import RerankingService
from backend.app.services.retrieval_service import (
    BM25Retriever,
    HybridRetriever,
    RetrievalService,
    RRFHybridRetriever,
    VectorRetriever,
)
from backend.app.services.vector_store import VectorStore


@lru_cache(maxsize=4)
def _cached_embedding_service(model_name: str) -> EmbeddingService:
    """Return a cached EmbeddingService instance per configured model name."""
    return EmbeddingService(model_name=model_name)


@lru_cache(maxsize=8)
def _cached_vector_store(persist_path: str, collection_name: str) -> VectorStore:
    """Return a cached VectorStore instance per persist directory and collection."""
    return VectorStore(persist_directory=persist_path, collection_name=collection_name)


@lru_cache(maxsize=1)
def _cached_bm25_service() -> BM25Service:
    """Return the singleton BM25Service instance."""
    return BM25Service()


@lru_cache(maxsize=4)
def _cached_reranking_service(
    model_name: str,
    default_top_k: int,
    max_candidates: int,
) -> RerankingService:
    """Return a cached RerankingService instance per model and candidate limits."""
    return RerankingService(
        model_name=model_name,
        default_top_k=default_top_k,
        max_candidates=max_candidates,
    )


def get_embedding_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> EmbeddingService:
    """Provide the configured EmbeddingService singleton."""
    return _cached_embedding_service(settings.embedding_model)


def get_vector_store(
    settings: Annotated[Settings, Depends(get_settings)],
) -> VectorStore:
    """Provide the configured persistent VectorStore instance."""
    resolved_path = str(Path(settings.vector_database_path).resolve())
    return _cached_vector_store(resolved_path, settings.chroma_collection_name)


def get_bm25_service() -> BM25Service:
    """Provide the singleton BM25Service instance."""
    return _cached_bm25_service()


def get_reranking_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> RerankingService:
    """Provide the configured RerankingService singleton."""
    return _cached_reranking_service(
        settings.reranker_model,
        settings.final_top_k,
        settings.rerank_candidates,
    )


def get_retrieval_service(
    embedding_service: Annotated[EmbeddingService, Depends(get_embedding_service)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    bm25_service: Annotated[BM25Service | None, Depends(get_bm25_service)] = None,
    reranking_service: Annotated[RerankingService | None, Depends(get_reranking_service)] = None,
) -> RetrievalService:
    """Provide a RetrievalService wired with vector, BM25, hybrid, and reranking."""
    resolved_bm25 = get_bm25_service() if bm25_service is None else bm25_service
    vector_retriever = VectorRetriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )
    bm25_retriever = BM25Retriever(bm25_service=resolved_bm25)
    hybrid_retriever = HybridRetriever(
        vector_retriever=vector_retriever,
        bm25_retriever=bm25_retriever,
    )
    rrf_retriever = RRFHybridRetriever(
        vector_retriever=vector_retriever,
        bm25_retriever=bm25_retriever,
    )
    return RetrievalService(
        retrievers={
            "vector": vector_retriever,
            "bm25": bm25_retriever,
            "hybrid": hybrid_retriever,
            "rrf": rrf_retriever,
        },
        reranking_service=reranking_service,
    )


def get_generation_service(
    settings: Annotated[Settings, Depends(get_settings)],
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
) -> GenerationService:
    """Provide a GenerationService configured for local Ollama with fallback."""
    return GenerationService(
        retrieval_service=retrieval_service,
        ollama_base_url=settings.ollama_base_url,
        ollama_model=settings.ollama_model,
        timeout_seconds=settings.ollama_timeout_seconds,
    )


def get_evidence_inspector(
    settings: Annotated[Settings, Depends(get_settings)],
) -> EvidenceInspector:
    """Provide an EvidenceInspector configured with Phase 9 thresholds and Ollama settings."""
    return EvidenceInspector(
        ollama_base_url=settings.ollama_base_url,
        ollama_model=settings.ollama_model,
        timeout_seconds=settings.ollama_timeout_seconds,
        min_relevance=settings.evidence_min_relevance,
        min_coverage=settings.evidence_min_coverage,
        min_completeness=settings.evidence_min_completeness,
        inspection_mode=settings.evidence_inspection_mode,  # type: ignore[arg-type]
    )


def get_failure_diagnoser(
    settings: Annotated[Settings, Depends(get_settings)],
) -> FailureDiagnoser:
    """Provide a FailureDiagnoser configured with Phase 10 thresholds, policy, and Ollama."""
    return FailureDiagnoser(
        ollama_base_url=settings.ollama_base_url,
        ollama_model=settings.ollama_model,
        timeout_seconds=settings.ollama_timeout_seconds,
        diagnosis_mode=settings.diagnosis_mode,  # type: ignore[arg-type]
        diagnosis_policy=settings.diagnosis_policy,  # type: ignore[arg-type]
        low_rank_threshold=settings.diagnosis_low_rank_threshold,
        min_lexical_overlap=settings.diagnosis_min_lexical_overlap,
        short_chunk_chars=settings.diagnosis_short_chunk_chars,
        min_relevance=settings.evidence_min_relevance,
    )


def get_budget_controller(
    settings: Annotated[Settings, Depends(get_settings)],
) -> BudgetController:
    """Provide a Phase 14 BudgetController configured from application settings."""
    return BudgetController(settings=settings)


def get_repair_planner(
    settings: Annotated[Settings, Depends(get_settings)],
    budget_controller: Annotated[BudgetController, Depends(get_budget_controller)],
) -> RepairPlanner:
    """Provide a RepairPlanner configured with Phase 11/14 mode, Ollama, and BudgetController."""
    return RepairPlanner(
        ollama_base_url=settings.ollama_base_url,
        ollama_model=settings.ollama_model,
        timeout_seconds=settings.ollama_timeout_seconds,
        planner_mode=settings.repair_planner_mode,  # type: ignore[arg-type]
        budget_controller=budget_controller,
    )


def get_repair_executor(
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> RepairExecutor:
    """Provide a RepairExecutor wired with RetrievalService, SQLite session, and settings."""
    return RepairExecutor(
        retrieval_service=retrieval_service,
        db=db,
        settings=settings,
    )


def get_evidence_verifier(
    settings: Annotated[Settings, Depends(get_settings)],
    evidence_inspector: Annotated[EvidenceInspector, Depends(get_evidence_inspector)],
) -> EvidenceVerifier:
    """Provide a Phase 13 EvidenceVerifier wired with configured thresholds."""
    return EvidenceVerifier(
        settings=settings,
        evidence_inspector=evidence_inspector,
    )


def get_agentic_orchestrator(
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    generation_service: Annotated[GenerationService, Depends(get_generation_service)],
    evidence_inspector: Annotated[EvidenceInspector, Depends(get_evidence_inspector)],
    failure_diagnoser: Annotated[FailureDiagnoser, Depends(get_failure_diagnoser)],
    repair_planner: Annotated[RepairPlanner, Depends(get_repair_planner)],
    repair_executor: Annotated[RepairExecutor, Depends(get_repair_executor)],
    evidence_verifier: Annotated[EvidenceVerifier, Depends(get_evidence_verifier)],
    budget_controller: Annotated[BudgetController, Depends(get_budget_controller)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AgenticOrchestrator:
    """Provide a Phase 14 AgenticOrchestrator wired with all Mode B services."""
    return AgenticOrchestrator(
        retrieval_service=retrieval_service,
        generation_service=generation_service,
        evidence_inspector=evidence_inspector,
        failure_diagnoser=failure_diagnoser,
        repair_planner=repair_planner,
        repair_executor=repair_executor,
        evidence_verifier=evidence_verifier,
        budget_controller=budget_controller,
        db=db,
        settings=settings,
    )
