"""Unit and persistence tests for ChromaDB VectorStore and VectorRetriever."""

from pathlib import Path

import pytest

from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.bm25_service import BM25Service, tokenize
from backend.app.services.chunking_service import ChunkData
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.reranking_service import RerankingService
from backend.app.services.retrieval_service import (
    BaseRetriever,
    BM25Retriever,
    HybridRetriever,
    InvalidStrategyError,
    RetrievalService,
    RRFHybridRetriever,
    VectorRetriever,
    min_max_normalize,
    reciprocal_rank_fusion,
)
from backend.app.services.vector_store import VectorStore


class _KeywordEmbeddingModel:
    """Deterministic 4D keyword-axis embedding model for retrieval tests."""

    def get_sentence_embedding_dimension(self) -> int:
        return 4

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            vec = [
                1.0 if "placement" in lowered or "eligibility" in lowered else 0.05,
                1.0 if "attendance" in lowered else 0.05,
                1.0 if "library" in lowered or "books" in lowered else 0.05,
                0.1,
            ]
            vectors.append(vec)
        return vectors


def _make_embedding_service() -> EmbeddingService:
    return EmbeddingService(model_name="keyword-test-model", model=_KeywordEmbeddingModel())


def test_vector_store_persists_across_restarts_and_preserves_metadata(
    tmp_path: Path,
) -> None:
    """Indexed PDF and TXT chunks must persist across VectorStore restarts."""
    chroma_dir = tmp_path / "chroma"
    embedder = _make_embedding_service()

    chunks = [
        ChunkData(
            chunk_id="doc_pdf_chunk_0000",
            document_id="doc_pdf",
            document_name="placement_policy.pdf",
            chunk_index=0,
            page_number=1,
            text="Placement eligibility requires a minimum 7.0 CGPA.",
        ),
        ChunkData(
            chunk_id="doc_pdf_chunk_0001",
            document_id="doc_pdf",
            document_name="placement_policy.pdf",
            chunk_index=1,
            page_number=2,
            text="Minimum 75 percent attendance is mandatory.",
        ),
        ChunkData(
            chunk_id="doc_txt_chunk_0000",
            document_id="doc_txt",
            document_name="campus_notes.txt",
            chunk_index=0,
            page_number=None,
            text="The central library issues up to five books per student.",
        ),
    ]
    embeddings = embedder.embed_documents([c.text for c in chunks])

    store_initial = VectorStore(persist_directory=chroma_dir, collection_name="test_chunks")
    store_initial.add_chunks(chunks, embeddings)
    assert store_initial.count() == 3

    # Simulate backend restart by creating a new VectorStore on the same directory.
    store_restarted = VectorStore(persist_directory=chroma_dir, collection_name="test_chunks")
    retriever = VectorRetriever(embedding_service=embedder, vector_store=store_restarted)
    assert isinstance(retriever, BaseRetriever)

    results = retriever.retrieve("What is the placement eligibility requirement?", top_k=3)
    assert len(results) == 3
    assert [r.rank for r in results] == [1, 2, 3]
    assert results[0].chunk_id == "doc_pdf_chunk_0000"
    assert results[0].document_id == "doc_pdf"
    assert results[0].document_name == "placement_policy.pdf"
    assert results[0].page_number == 1
    assert results[0].chunk_index == 0
    assert results[0].score_type == "cosine_similarity"
    assert results[0].score >= results[1].score >= results[2].score

    txt_hits = [r for r in results if r.document_id == "doc_txt"]
    assert len(txt_hits) == 1
    assert txt_hits[0].page_number is None


def test_vector_store_handles_empty_index_and_large_top_k(tmp_path: Path) -> None:
    """Empty index should return [] and top_k > count should return all available items."""
    chroma_dir = tmp_path / "chroma_empty"
    embedder = _make_embedding_service()
    store = VectorStore(persist_directory=chroma_dir, collection_name="empty_test")

    query_vec = embedder.embed_query("placement")
    assert store.search(query_vec, top_k=5) == []

    chunk = ChunkData(
        chunk_id="doc_1_chunk_0000",
        document_id="doc_1",
        document_name="single.txt",
        chunk_index=0,
        page_number=None,
        text="Placement eligibility details.",
    )
    store.add_chunks([chunk], embedder.embed_documents([chunk.text]))

    results = store.search(query_vec, top_k=10)
    assert len(results) == 1
    assert results[0].rank == 1


@pytest.mark.parametrize("bad_top_k", [0, -1, -10])
def test_vector_store_rejects_non_positive_top_k(tmp_path: Path, bad_top_k: int) -> None:
    """top_k <= 0 must raise ValueError."""
    store = VectorStore(persist_directory=tmp_path / "chroma_bad_k", collection_name="bad_k")
    with pytest.raises(ValueError, match="top_k must be > 0"):
        store.search([1.0, 0.0, 0.0, 0.0], top_k=bad_top_k)


def test_vector_store_delete_document_and_clear_index(tmp_path: Path) -> None:
    """Deleting a document must remove only its vectors; clear_index removes all."""
    embedder = _make_embedding_service()
    store = VectorStore(persist_directory=tmp_path / "chroma_del", collection_name="del_test")

    chunks = [
        ChunkData(
            chunk_id="doc_a_chunk_0000",
            document_id="doc_a",
            document_name="a.txt",
            chunk_index=0,
            page_number=None,
            text="Placement rules in document A.",
        ),
        ChunkData(
            chunk_id="doc_b_chunk_0000",
            document_id="doc_b",
            document_name="b.txt",
            chunk_index=0,
            page_number=None,
            text="Library hours in document B.",
        ),
    ]
    store.add_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))
    assert store.count() == 2

    store.delete_document("doc_a")
    assert store.count() == 1
    remaining = store.search(embedder.embed_query("library"), top_k=5)
    assert [r.document_id for r in remaining] == ["doc_b"]

    # Deleting a non-existent document_id should be safe.
    store.delete_document("doc_missing")
    assert store.count() == 1

    store.clear_index()
    assert store.count() == 0


def test_retrieval_service_dispatches_and_validates_strategy(tmp_path: Path) -> None:
    """RetrievalService should support registered strategies and reject unknown ones."""
    embedder = _make_embedding_service()
    store = VectorStore(persist_directory=tmp_path / "chroma_svc", collection_name="svc_test")
    service = RetrievalService(
        retrievers={"vector": VectorRetriever(embedding_service=embedder, vector_store=store)}
    )

    assert service.supported_strategies == ["vector"]
    assert service.vector_search("placement", top_k=3) == []

    with pytest.raises(InvalidStrategyError, match="Unsupported retrieval strategy"):
        service.search("placement", strategy="bm25", top_k=3)


class _StaticRetriever(BaseRetriever):
    """Stub retriever returning pre-built results for deterministic fusion tests."""

    def __init__(self, name: str, results: list[RetrievalResult]) -> None:
        self._name = name
        self._results = results

    @property
    def strategy_name(self) -> str:
        return self._name

    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        return self._results[:top_k]


class _ConstantRerankerModel:
    """Deterministic CrossEncoder stub scoring chunks by keyword map."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [
            5.0 if "library" in passage.lower() else 1.0
            for _query, passage in pairs
        ]


def test_bm25_tokenize_handles_case_punctuation_and_numbers() -> None:
    """Tokenization must lowercase, strip punctuation, and keep alphanumeric tokens."""
    assert tokenize("What is the 7.0 CGPA requirement? (BM25)") == [
        "what",
        "is",
        "the",
        "7",
        "0",
        "cgpa",
        "requirement",
        "bm25",
    ]
    assert tokenize("   --- !!! \n\t ") == []


def test_bm25_service_handles_empty_corpus_no_matches_and_single_chunk() -> None:
    """BM25Service must safely handle empty corpora, non-matching queries, and 1-chunk corpora."""
    bm25 = BM25Service()
    assert bm25.chunk_count == 0
    assert bm25.search_bm25("placement", top_k=5) == []

    chunk = ChunkData(
        chunk_id="single_chunk_0",
        document_id="doc_single",
        document_name="single.txt",
        chunk_index=0,
        page_number=None,
        text="Placement eligibility requires 7.0 CGPA.",
    )
    bm25.build_bm25_index([chunk])
    assert bm25.chunk_count == 1

    # Non-matching query and punctuation-only query must return [] safely.
    assert bm25.search_bm25("quantum astrophysics", top_k=5) == []
    assert bm25.search_bm25("???", top_k=5) == []

    # Single matching chunk must still be returned.
    hits = bm25.search_bm25("CGPA", top_k=5)
    assert len(hits) == 1
    assert hits[0].chunk_id == "single_chunk_0"
    assert hits[0].score_type == "bm25"
    assert hits[0].page_number is None


def test_bm25_service_ranks_exact_keywords_and_rebuilds_cleanly() -> None:
    """BM25Service should rank exact keyword matches highest and reflect rebuilds."""
    chunks = [
        ChunkData(
            chunk_id="c1",
            document_id="doc_1",
            document_name="policy.pdf",
            chunk_index=0,
            page_number=1,
            text="General campus orientation schedule for new students.",
        ),
        ChunkData(
            chunk_id="c2",
            document_id="doc_1",
            document_name="policy.pdf",
            chunk_index=1,
            page_number=2,
            text="Placement eligibility requires zero active backlogs and 7.5 CGPA.",
        ),
        ChunkData(
            chunk_id="c3",
            document_id="doc_2",
            document_name="library.txt",
            chunk_index=0,
            page_number=None,
            text="Library borrowing limit is five books for fourteen days.",
        ),
    ]
    bm25 = BM25Service()
    bm25.build_bm25_index(chunks)

    hits = bm25.search_bm25("active backlogs CGPA", top_k=2)
    assert len(hits) == 1
    assert hits[0].chunk_id == "c2"
    assert hits[0].document_name == "policy.pdf"
    assert hits[0].page_number == 2
    assert hits[0].rank == 1

    # Rebuild without doc_1 removes its chunks from BM25 results.
    bm25.build_bm25_index([chunks[2]])
    assert bm25.chunk_count == 1
    assert bm25.search_bm25("active backlogs CGPA", top_k=5) == []
    lib_hits = bm25.search_bm25("five books", top_k=5)
    assert [h.chunk_id for h in lib_hits] == ["c3"]
    assert lib_hits[0].page_number is None


def test_min_max_normalize_edge_cases() -> None:
    """Min-max normalization must handle empty, distinct, and identical score sets."""
    assert min_max_normalize({}) == {}

    distinct = min_max_normalize({"a": 2.0, "b": 6.0, "c": 10.0})
    assert distinct == {"a": 0.0, "b": 0.5, "c": 1.0}

    identical_positive = min_max_normalize({"a": 3.5, "b": 3.5})
    assert identical_positive == {"a": 1.0, "b": 1.0}

    identical_zero = min_max_normalize({"a": 0.0, "b": 0.0})
    assert identical_zero == {"a": 0.0, "b": 0.0}

    identical_negative = min_max_normalize({"a": -0.5, "b": -0.5})
    assert identical_negative == {"a": 0.0, "b": 0.0}


def test_hybrid_retriever_merges_normalizes_deduplicates_and_validates_weights() -> None:
    """HybridRetriever must normalize separately, deduplicate, and compute weighted scores."""
    dense_results = [
        RetrievalResult(
            chunk_id="c1",
            document_id="d1",
            document_name="policy.pdf",
            chunk_index=0,
            page_number=1,
            text="Placement policy overview.",
            rank=1,
            score=0.9,
            score_type="cosine_similarity",
        ),
        RetrievalResult(
            chunk_id="c2",
            document_id="d1",
            document_name="policy.pdf",
            chunk_index=1,
            page_number=2,
            text="Exact CGPA eligibility threshold is 7.0.",
            rank=2,
            score=0.5,
            score_type="cosine_similarity",
        ),
    ]
    bm25_results = [
        RetrievalResult(
            chunk_id="c2",
            document_id="d1",
            document_name="policy.pdf",
            chunk_index=1,
            page_number=2,
            text="Exact CGPA eligibility threshold is 7.0.",
            rank=1,
            score=4.0,
            score_type="bm25",
        ),
        RetrievalResult(
            chunk_id="c3",
            document_id="d2",
            document_name="notes.txt",
            chunk_index=0,
            page_number=None,
            text="CGPA verification form instructions.",
            rank=2,
            score=2.0,
            score_type="bm25",
        ),
    ]

    hybrid = HybridRetriever(
        vector_retriever=_StaticRetriever("vector", dense_results),
        bm25_retriever=_StaticRetriever("bm25", bm25_results),
        default_dense_weight=0.4,
        default_bm25_weight=0.6,
        candidate_pool_k=5,
    )

    results = hybrid.retrieve("CGPA eligibility", top_k=3)
    # Normalized dense: c1=1.0, c2=0.0, c3=0.0 (absent)
    # Normalized bm25:  c2=1.0, c3=0.0, c1=0.0 (absent)
    # Hybrid (0.4 / 0.6): c2=0.6, c1=0.4, c3=0.0
    assert [r.chunk_id for r in results] == ["c2", "c1", "c3"]
    assert [r.rank for r in results] == [1, 2, 3]
    assert results[0].score == pytest.approx(0.6)
    assert results[0].score_type == "hybrid_weighted_sum"
    assert results[0].dense_score == pytest.approx(0.5)
    assert results[0].bm25_score == pytest.approx(4.0)
    assert results[0].normalized_dense_score == pytest.approx(0.0)
    assert results[0].normalized_bm25_score == pytest.approx(1.0)

    assert results[1].score == pytest.approx(0.4)
    assert results[1].dense_score == pytest.approx(0.9)
    assert results[1].bm25_score is None
    assert results[1].normalized_bm25_score == 0.0

    assert results[2].dense_score is None
    assert results[2].normalized_dense_score == 0.0
    assert results[2].page_number is None

    with pytest.raises(ValueError, match="dense_weight"):
        hybrid.retrieve("CGPA", top_k=3, dense_weight=-0.1, bm25_weight=0.5)
    with pytest.raises(ValueError, match="bm25_weight"):
        hybrid.retrieve("CGPA", top_k=3, dense_weight=0.5, bm25_weight=-0.1)
    with pytest.raises(ValueError, match="must not both be zero"):
        hybrid.retrieve("CGPA", top_k=3, dense_weight=0.0, bm25_weight=0.0)


def test_retrieval_service_reranks_across_vector_bm25_and_hybrid(tmp_path: Path) -> None:
    """Reranking must work cleanly after vector, bm25, and hybrid strategies."""
    embedder = _make_embedding_service()
    store = VectorStore(persist_directory=tmp_path / "chroma_all", collection_name="all_strats")
    chunks = [
        ChunkData(
            chunk_id="c_place",
            document_id="doc_1",
            document_name="policy.pdf",
            chunk_index=0,
            page_number=1,
            text="Placement eligibility requires 7.0 CGPA.",
        ),
        ChunkData(
            chunk_id="c_lib",
            document_id="doc_2",
            document_name="library.txt",
            chunk_index=0,
            page_number=None,
            text="Library issues five books and placement guides.",
        ),
    ]
    store.add_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))

    bm25 = BM25Service()
    bm25.build_bm25_index(chunks)

    vector_ret = VectorRetriever(embedding_service=embedder, vector_store=store)
    bm25_ret = BM25Retriever(bm25_service=bm25)
    hybrid_ret = HybridRetriever(vector_retriever=vector_ret, bm25_retriever=bm25_ret)
    rrf_ret = RRFHybridRetriever(vector_retriever=vector_ret, bm25_retriever=bm25_ret)
    reranker = RerankingService(model_name="const-reranker", model=_ConstantRerankerModel())

    service = RetrievalService(
        retrievers={
            "vector": vector_ret,
            "bm25": bm25_ret,
            "hybrid": hybrid_ret,
            "rrf": rrf_ret,
        },
        reranking_service=reranker,
    )
    assert service.supported_strategies == ["bm25", "hybrid", "rrf", "vector"]

    for strategy in ("vector", "bm25", "hybrid", "rrf"):
        reranked = service.search(
            "placement",
            strategy=strategy,
            top_k=2,
            rerank=True,
            initial_top_k=2,
        )
        assert len(reranked) == 2
        assert reranked[0].chunk_id == "c_lib"
        assert reranked[0].reranked is True
        assert reranked[0].reranker_score == 5.0
        assert reranked[0].final_rank == 1
        assert reranked[0].original_rank is not None
        assert reranked[0].original_score is not None
        if strategy == "hybrid":
            assert reranked[0].normalized_dense_score is not None
            assert reranked[0].normalized_bm25_score is not None
            assert reranked[0].weighted_hybrid_score is not None
        if strategy == "rrf":
            assert reranked[0].original_score_type == "rrf"
            assert reranked[0].rrf_score == pytest.approx(reranked[0].original_score)
            assert reranked[0].vector_rank is not None
            assert reranked[0].bm25_rank is not None


def test_reciprocal_rank_fusion_math_dedup_missing_and_validation() -> None:
    """RRF must compute 1/(k+rank), deduplicate, handle missing/empty lists, and validate k."""
    assert reciprocal_rank_fusion({"vector": [], "bm25": []}, rrf_constant=60) == []
    assert reciprocal_rank_fusion([[], []], rrf_constant=60) == []

    with pytest.raises(ValueError, match="rrf_constant"):
        reciprocal_rank_fusion({"vector": []}, rrf_constant=0)
    with pytest.raises(ValueError, match="rrf_constant"):
        reciprocal_rank_fusion({"vector": []}, rrf_constant=-10)

    vector_list = [
        RetrievalResult(
            chunk_id="c1",
            document_id="d1",
            document_name="policy.pdf",
            chunk_index=0,
            page_number=1,
            text="Placement policy overview.",
            rank=1,
            score=0.92,
            score_type="cosine_similarity",
        ),
        RetrievalResult(
            chunk_id="c2",
            document_id="d1",
            document_name="policy.pdf",
            chunk_index=1,
            page_number=2,
            text="Minimum 7.0 CGPA requirement.",
            rank=2,
            score=0.75,
            score_type="cosine_similarity",
        ),
        # Duplicate inside the same list must be ignored rather than double-counted.
        RetrievalResult(
            chunk_id="c1",
            document_id="d1",
            document_name="policy.pdf",
            chunk_index=0,
            page_number=1,
            text="Placement policy overview.",
            rank=3,
            score=0.50,
            score_type="cosine_similarity",
        ),
    ]
    bm25_list = [
        RetrievalResult(
            chunk_id="c2",
            document_id="d1",
            document_name="policy.pdf",
            chunk_index=1,
            page_number=2,
            text="Minimum 7.0 CGPA requirement.",
            rank=1,
            score=5.4,
            score_type="bm25",
        ),
        RetrievalResult(
            chunk_id="c3",
            document_id="d2",
            document_name="notes.txt",
            chunk_index=0,
            page_number=None,
            text="Backlog verification notes.",
            rank=2,
            score=3.1,
            score_type="bm25",
        ),
    ]

    # With k=60:
    # c2 = 1/(60+2) + 1/(60+1) = 1/62 + 1/61
    # c1 = 1/(60+1) (only in vector)
    # c3 = 1/(60+2) (only in bm25)
    fused = reciprocal_rank_fusion({"vector": vector_list, "bm25": bm25_list}, rrf_constant=60)
    assert [item.chunk_id for item in fused] == ["c2", "c1", "c3"]
    assert [item.rank for item in fused] == [1, 2, 3]
    assert [item.final_rank for item in fused] == [1, 2, 3]
    assert all(item.score_type == "rrf" for item in fused)
    assert all(item.retrieval_strategy == "rrf" for item in fused)

    c2, c1, c3 = fused
    assert c2.rrf_score == pytest.approx((1.0 / 62.0) + (1.0 / 61.0))
    assert c2.score == pytest.approx(c2.rrf_score)
    assert c2.vector_rank == 2
    assert c2.bm25_rank == 1
    assert c2.vector_score == pytest.approx(0.75)
    assert c2.bm25_score == pytest.approx(5.4)
    assert c2.page_number == 2

    assert c1.rrf_score == pytest.approx(1.0 / 61.0)
    assert c1.vector_rank == 1
    assert c1.bm25_rank is None
    assert c1.vector_score == pytest.approx(0.92)
    assert c1.bm25_score is None

    assert c3.rrf_score == pytest.approx(1.0 / 62.0)
    assert c3.vector_rank is None
    assert c3.bm25_rank == 2
    assert c3.vector_score is None
    assert c3.bm25_score == pytest.approx(3.1)
    assert c3.document_name == "notes.txt"
    assert c3.page_number is None

    # Configurable rrf_constant=10 changes scores accurately and sequence input also works.
    fused_k10 = reciprocal_rank_fusion([vector_list, bm25_list], rrf_constant=10)
    assert fused_k10[0].chunk_id == "c2"
    assert fused_k10[0].rrf_score == pytest.approx((1.0 / 12.0) + (1.0 / 11.0))
    assert fused_k10[0].vector_rank == 2
    assert fused_k10[0].bm25_rank == 1


def test_rrf_hybrid_retriever_preserves_metadata_and_validates_constant() -> None:
    """RRFHybridRetriever must retrieve pools, validate rrf_constant, and slice top_k."""
    vec_res = [
        RetrievalResult(
            chunk_id="a",
            document_id="doc_a",
            document_name="a.txt",
            chunk_index=0,
            page_number=None,
            text="Alpha text.",
            rank=1,
            score=0.8,
            score_type="cosine_similarity",
        )
    ]
    bm25_res = [
        RetrievalResult(
            chunk_id="b",
            document_id="doc_b",
            document_name="b.pdf",
            chunk_index=1,
            page_number=4,
            text="Beta text.",
            rank=1,
            score=3.2,
            score_type="bm25",
        )
    ]
    retriever = RRFHybridRetriever(
        vector_retriever=_StaticRetriever("vector", vec_res),
        bm25_retriever=_StaticRetriever("bm25", bm25_res),
        default_rrf_constant=60,
        candidate_pool_k=5,
    )
    assert retriever.strategy_name == "rrf"

    top_one = retriever.retrieve("alpha beta", top_k=1)
    assert len(top_one) == 1
    assert top_one[0].chunk_id == "a"
    assert top_one[0].score_type == "rrf"

    with pytest.raises(ValueError, match="rrf_constant"):
        retriever.retrieve("alpha", top_k=2, rrf_constant=0)
    with pytest.raises(ValueError, match="Query must not be empty"):
        retriever.retrieve("   ", top_k=2)


def test_hybrid_and_rrf_handle_one_sided_empty_results_and_preserve_metadata() -> None:
    """Hybrid and RRF must handle empty results on one side and preserve all source metadata."""
    vec_only = [
        RetrievalResult(
            chunk_id="c_vec",
            document_id="doc_pdf",
            document_name="guide.pdf",
            chunk_index=2,
            page_number=7,
            text="Vector-only passage.",
            rank=1,
            score=0.88,
            score_type="cosine_similarity",
        )
    ]
    bm25_only = [
        RetrievalResult(
            chunk_id="c_bm25",
            document_id="doc_txt",
            document_name="notes.txt",
            chunk_index=0,
            page_number=None,
            text="BM25-only passage.",
            rank=1,
            score=4.2,
            score_type="bm25",
        )
    ]

    hybrid_vec_only = HybridRetriever(
        vector_retriever=_StaticRetriever("vector", vec_only),
        bm25_retriever=_StaticRetriever("bm25", []),
    ).retrieve("query", top_k=3)
    assert len(hybrid_vec_only) == 1
    assert hybrid_vec_only[0].chunk_id == "c_vec"
    assert hybrid_vec_only[0].document_id == "doc_pdf"
    assert hybrid_vec_only[0].document_name == "guide.pdf"
    assert hybrid_vec_only[0].page_number == 7
    assert hybrid_vec_only[0].bm25_score is None
    assert hybrid_vec_only[0].normalized_bm25_score == 0.0

    rrf_bm25_only = RRFHybridRetriever(
        vector_retriever=_StaticRetriever("vector", []),
        bm25_retriever=_StaticRetriever("bm25", bm25_only),
    ).retrieve("query", top_k=3)
    assert len(rrf_bm25_only) == 1
    assert rrf_bm25_only[0].chunk_id == "c_bm25"
    assert rrf_bm25_only[0].document_id == "doc_txt"
    assert rrf_bm25_only[0].document_name == "notes.txt"
    assert rrf_bm25_only[0].page_number is None
    assert rrf_bm25_only[0].vector_rank is None
    assert rrf_bm25_only[0].bm25_rank == 1
