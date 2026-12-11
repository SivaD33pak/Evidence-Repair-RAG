"""Unit and persistence tests for ChromaDB VectorStore and VectorRetriever."""

from pathlib import Path

import pytest

from backend.app.services.chunking_service import ChunkData
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.retrieval_service import (
    BaseRetriever,
    InvalidStrategyError,
    RetrievalService,
    VectorRetriever,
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
