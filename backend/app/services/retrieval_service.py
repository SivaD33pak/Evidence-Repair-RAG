"""Common retrieval interface and dense vector retrieval implementation."""

from abc import ABC, abstractmethod

from backend.app.config import get_settings
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.reranking_service import RerankingError, RerankingService
from backend.app.services.vector_store import VectorStore


class InvalidStrategyError(ValueError):
    """Raised when an unsupported retrieval strategy is requested."""


class BaseRetriever(ABC):
    """Abstract interface shared by all retrieval strategies (vector, BM25, hybrid)."""

    @property
    @abstractmethod
    def strategy_name(self) -> str:
        """Return the identifier of this retrieval strategy."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        """Retrieve top_k ranked passages for the given query."""


class VectorRetriever(BaseRetriever):
    """Dense semantic retriever backed by EmbeddingService and VectorStore."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    @property
    def strategy_name(self) -> str:
        """Return strategy name 'vector'."""
        return "vector"

    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        """Embed the query and search ChromaDB for the top_k most similar chunks."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}.")

        query_embedding = self.embedding_service.embed_query(query.strip())
        return self.vector_store.search(query_embedding=query_embedding, top_k=top_k)


class RetrievalService:
    """Coordinator dispatching retrieval requests across registered strategies."""

    def __init__(
        self,
        retrievers: dict[str, BaseRetriever],
        reranking_service: RerankingService | None = None,
    ) -> None:
        if not retrievers:
            raise ValueError("RetrievalService requires at least one retriever.")
        self._retrievers = retrievers
        self._reranking_service = reranking_service

    @property
    def supported_strategies(self) -> list[str]:
        """Return sorted list of registered retrieval strategy names."""
        return sorted(self._retrievers.keys())

    @property
    def reranker_model_name(self) -> str | None:
        """Return the configured reranker model name if a RerankingService is attached."""
        if self._reranking_service is None:
            return None
        return self._reranking_service.model_name

    def rerank_candidates(
        self,
        query: str,
        candidate_chunks: list[RetrievalResult],
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Rerank an explicit list of candidate passages using the configured reranker."""
        if self._reranking_service is None:
            raise RerankingError(
                "Reranking was requested, but no RerankingService is configured."
            )
        return self._reranking_service.rerank(
            query=query,
            candidate_chunks=candidate_chunks,
            top_k=top_k,
        )

    def search(
        self,
        query: str,
        strategy: str = "vector",
        top_k: int | None = None,
        rerank: bool | None = None,
        initial_top_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Run retrieval using the requested strategy with optional Cross-Encoder reranking."""
        if strategy not in self._retrievers:
            available = ", ".join(self.supported_strategies)
            raise InvalidStrategyError(
                f"Unsupported retrieval strategy '{strategy}'. Available: {available}."
            )

        settings = get_settings()
        use_rerank = settings.reranking_enabled if rerank is None else rerank

        if not use_rerank:
            resolved_top_k = settings.default_top_k if top_k is None else top_k
            if resolved_top_k <= 0:
                raise ValueError(f"top_k must be > 0, got {resolved_top_k}.")
            return self._retrievers[strategy].retrieve(query=query, top_k=resolved_top_k)

        if self._reranking_service is None:
            raise RerankingError(
                "Reranking was requested, but no RerankingService is configured."
            )

        final_top_k = settings.final_top_k if top_k is None else top_k
        if final_top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {final_top_k}.")

        if initial_top_k is not None:
            if initial_top_k <= 0:
                raise ValueError(f"initial_top_k must be > 0, got {initial_top_k}.")
            if initial_top_k < final_top_k:
                raise ValueError(
                    f"initial_top_k ({initial_top_k}) must be >= top_k ({final_top_k})."
                )
            candidate_top_k = initial_top_k
        else:
            candidate_top_k = max(settings.initial_retrieval_top_k, final_top_k)

        candidates = self._retrievers[strategy].retrieve(query=query, top_k=candidate_top_k)
        return self._reranking_service.rerank(
            query=query,
            candidate_chunks=candidates,
            top_k=final_top_k,
        )

    def vector_search(self, query: str, top_k: int | None = None) -> list[RetrievalResult]:
        """Convenience method for dense vector retrieval."""
        return self.search(query=query, strategy="vector", top_k=top_k)
