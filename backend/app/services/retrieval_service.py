"""Common retrieval interface and vector, BM25, and weighted hybrid implementations."""

from abc import ABC, abstractmethod

from backend.app.config import get_settings, validate_hybrid_weights
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.bm25_service import BM25Service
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


def min_max_normalize(scores_by_id: dict[str, float]) -> dict[str, float]:
    """Normalize a mapping of chunk_id -> score into [0.0, 1.0] via min-max scaling.

    When all scores in a candidate set are identical (``max == min``), scores > 0
    normalize to ``1.0`` and scores <= 0 normalize to ``0.0``.
    """
    if not scores_by_id:
        return {}

    min_score = min(scores_by_id.values())
    max_score = max(scores_by_id.values())
    if max_score > min_score:
        span = max_score - min_score
        return {
            chunk_id: (score - min_score) / span
            for chunk_id, score in scores_by_id.items()
        }

    constant_value = 1.0 if max_score > 0.0 else 0.0
    return {chunk_id: constant_value for chunk_id in scores_by_id}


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


class BM25Retriever(BaseRetriever):
    """Keyword lexical retriever backed by BM25Service."""

    def __init__(self, bm25_service: BM25Service) -> None:
        self.bm25_service = bm25_service

    @property
    def strategy_name(self) -> str:
        """Return strategy name 'bm25'."""
        return "bm25"

    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        """Search the BM25 index for the top_k matching chunks."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}.")

        return self.bm25_service.search_bm25(query=query.strip(), top_k=top_k)


class HybridRetriever(BaseRetriever):
    """Weighted score-fusion retriever combining vector and BM25 candidates."""

    def __init__(
        self,
        vector_retriever: BaseRetriever,
        bm25_retriever: BaseRetriever,
        default_dense_weight: float | None = None,
        default_bm25_weight: float | None = None,
        candidate_pool_k: int | None = None,
    ) -> None:
        settings = get_settings()
        resolved_dense = (
            settings.dense_weight if default_dense_weight is None else default_dense_weight
        )
        resolved_bm25 = (
            settings.bm25_weight if default_bm25_weight is None else default_bm25_weight
        )
        validate_hybrid_weights(resolved_dense, resolved_bm25)

        resolved_pool = (
            settings.initial_retrieval_top_k if candidate_pool_k is None else candidate_pool_k
        )
        if resolved_pool <= 0:
            raise ValueError(f"candidate_pool_k must be > 0, got {resolved_pool}.")

        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.default_dense_weight = resolved_dense
        self.default_bm25_weight = resolved_bm25
        self.candidate_pool_k = resolved_pool

    @property
    def strategy_name(self) -> str:
        """Return strategy name 'hybrid'."""
        return "hybrid"

    def retrieve(
        self,
        query: str,
        top_k: int,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
        candidate_pool_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve vector and BM25 candidates, min-max normalize, and fuse by weight."""
        clean_query = query.strip() if query else ""
        if not clean_query:
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}.")

        resolved_dense_w = (
            self.default_dense_weight if dense_weight is None else dense_weight
        )
        resolved_bm25_w = (
            self.default_bm25_weight if bm25_weight is None else bm25_weight
        )
        validate_hybrid_weights(resolved_dense_w, resolved_bm25_w)

        base_pool = self.candidate_pool_k if candidate_pool_k is None else candidate_pool_k
        if base_pool <= 0:
            raise ValueError(f"candidate_pool_k must be > 0, got {base_pool}.")
        pool_k = max(top_k, base_pool)

        dense_results = self.vector_retriever.retrieve(query=clean_query, top_k=pool_k)
        bm25_results = self.bm25_retriever.retrieve(query=clean_query, top_k=pool_k)

        if not dense_results and not bm25_results:
            return []

        candidates_by_id: dict[str, RetrievalResult] = {}
        dense_raw_scores: dict[str, float] = {}
        bm25_raw_scores: dict[str, float] = {}

        for item in dense_results:
            candidates_by_id.setdefault(item.chunk_id, item)
            similarity = (
                1.0 - item.score if item.score_type == "cosine_distance" else item.score
            )
            dense_raw_scores[item.chunk_id] = float(similarity)

        for item in bm25_results:
            candidates_by_id.setdefault(item.chunk_id, item)
            bm25_raw_scores[item.chunk_id] = float(item.score)

        dense_normalized = min_max_normalize(dense_raw_scores)
        bm25_normalized = min_max_normalize(bm25_raw_scores)

        fused_items: list[tuple[float, float, float, str, RetrievalResult]] = []
        for chunk_id, base_item in candidates_by_id.items():
            norm_dense = dense_normalized.get(chunk_id, 0.0)
            norm_bm25 = bm25_normalized.get(chunk_id, 0.0)
            hybrid_score = (resolved_dense_w * norm_dense) + (resolved_bm25_w * norm_bm25)

            fused_result = base_item.model_copy(
                update={
                    "score": hybrid_score,
                    "score_type": "hybrid_weighted_sum",
                    "dense_score": dense_raw_scores.get(chunk_id),
                    "bm25_score": bm25_raw_scores.get(chunk_id),
                    "normalized_dense_score": norm_dense,
                    "normalized_bm25_score": norm_bm25,
                    "original_rank": None,
                    "original_score": None,
                    "original_score_type": None,
                    "reranker_score": None,
                    "reranked": False,
                }
            )
            fused_items.append((hybrid_score, norm_dense, norm_bm25, chunk_id, fused_result))

        fused_items.sort(key=lambda entry: (-entry[0], -entry[1], -entry[2], entry[3]))

        return [
            entry[4].model_copy(update={"rank": rank_idx})
            for rank_idx, entry in enumerate(fused_items[:top_k], start=1)
        ]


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

    def _run_retriever(
        self,
        strategy: str,
        query: str,
        top_k: int,
        dense_weight: float | None,
        bm25_weight: float | None,
        candidate_pool_k: int | None,
    ) -> list[RetrievalResult]:
        """Execute a registered retriever, forwarding hybrid parameters when applicable."""
        retriever = self._retrievers[strategy]
        if isinstance(retriever, HybridRetriever):
            return retriever.retrieve(
                query=query,
                top_k=top_k,
                dense_weight=dense_weight,
                bm25_weight=bm25_weight,
                candidate_pool_k=candidate_pool_k,
            )
        return retriever.retrieve(query=query, top_k=top_k)

    def search(
        self,
        query: str,
        strategy: str = "vector",
        top_k: int | None = None,
        rerank: bool | None = None,
        initial_top_k: int | None = None,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
    ) -> list[RetrievalResult]:
        """Run retrieval using the requested strategy with optional Cross-Encoder reranking."""
        if strategy not in self._retrievers:
            available = ", ".join(self.supported_strategies)
            raise InvalidStrategyError(
                f"Unsupported retrieval strategy '{strategy}'. Available: {available}."
            )

        settings = get_settings()
        if dense_weight is not None or bm25_weight is not None:
            validate_hybrid_weights(
                settings.dense_weight if dense_weight is None else dense_weight,
                settings.bm25_weight if bm25_weight is None else bm25_weight,
            )

        use_rerank = settings.reranking_enabled if rerank is None else rerank

        if not use_rerank:
            resolved_top_k = settings.default_top_k if top_k is None else top_k
            if resolved_top_k <= 0:
                raise ValueError(f"top_k must be > 0, got {resolved_top_k}.")
            if initial_top_k is not None and initial_top_k <= 0:
                raise ValueError(f"initial_top_k must be > 0, got {initial_top_k}.")
            return self._run_retriever(
                strategy=strategy,
                query=query,
                top_k=resolved_top_k,
                dense_weight=dense_weight,
                bm25_weight=bm25_weight,
                candidate_pool_k=initial_top_k,
            )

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

        candidates = self._run_retriever(
            strategy=strategy,
            query=query,
            top_k=candidate_top_k,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
            candidate_pool_k=candidate_top_k,
        )
        return self._reranking_service.rerank(
            query=query,
            candidate_chunks=candidates,
            top_k=final_top_k,
        )

    def vector_search(self, query: str, top_k: int | None = None) -> list[RetrievalResult]:
        """Convenience method for dense vector retrieval."""
        return self.search(query=query, strategy="vector", top_k=top_k)
