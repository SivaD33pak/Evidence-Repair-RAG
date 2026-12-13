"""API and configuration tests covering Phase 0, Phase 1, and Phase 2."""

from collections.abc import Generator
from pathlib import Path

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.api.dependencies import (
    get_bm25_service,
    get_embedding_service,
    get_generation_service,
    get_reranking_service,
    get_retrieval_service,
    get_vector_store,
)
from backend.app.config import PROJECT_ROOT, Settings, get_settings
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.services.bm25_service import BM25Service
from backend.app.services.embedding_service import EmbeddingService
from backend.app.services.generation_service import GenerationService
from backend.app.services.reranking_service import RerankingService
from backend.app.services.vector_store import VectorStore


class _KeywordEmbeddingModel:
    """Deterministic lightweight embedding model for fast API tests."""

    def get_sentence_embedding_dimension(self) -> int:
        return 4

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            vectors.append(
                [
                    1.0 if "placement" in lowered or "cgpa" in lowered else 0.05,
                    1.0 if "attendance" in lowered else 0.05,
                    1.0 if "library" in lowered else 0.05,
                    0.1,
                ]
            )
        return vectors


class _KeywordRerankerModel:
    """Deterministic CrossEncoder stand-in for fast API reranking tests."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for _query, passage in pairs:
            lowered = passage.lower()
            if "library" in lowered:
                scores.append(4.5)
            elif "cgpa" in lowered or "placement" in lowered:
                scores.append(2.5)
            else:
                scores.append(0.1)
        return scores


def _make_pdf_bytes(pages: list[str]) -> bytes:
    """Generate an in-memory PDF document with one text block per page."""
    pdf = pymupdf.open()
    for page_text in pages:
        page = pdf.new_page()
        page.insert_text((72, 72), page_text)
    data = pdf.tobytes()
    pdf.close()
    return data


@pytest.fixture()
def api_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Create an isolated TestClient with temp SQLite, uploads, and ChromaDB."""
    upload_dir = tmp_path / "uploads"
    datasets_dir = tmp_path / "datasets"
    experiments_dir = tmp_path / "experiments"
    chroma_dir = tmp_path / "chroma"
    db_path = tmp_path / "test.db"

    test_settings = Settings(
        database_url=f"sqlite:///{db_path}",
        upload_directory=str(upload_dir),
        datasets_directory=str(datasets_dir),
        experiments_directory=str(experiments_dir),
        vector_database_path=str(chroma_dir),
        chroma_collection_name="test_api_collection",
        chunk_size=120,
        chunk_overlap=20,
        default_top_k=3,
    )
    test_settings.ensure_directories()

    test_engine = create_engine(
        test_settings.database_url,
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    fake_embedder = EmbeddingService(
        model_name="api-test-embedder",
        model=_KeywordEmbeddingModel(),
    )
    test_vector_store = VectorStore(
        persist_directory=chroma_dir,
        collection_name=test_settings.chroma_collection_name,
    )

    fake_reranker = RerankingService(
        model_name="api-test-reranker",
        model=_KeywordRerankerModel(),
        default_top_k=test_settings.final_top_k,
        max_candidates=test_settings.rerank_candidates,
    )
    test_bm25_service = BM25Service()

    def _override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_embedding_service] = lambda: fake_embedder
    app.dependency_overrides[get_vector_store] = lambda: test_vector_store
    app.dependency_overrides[get_bm25_service] = lambda: test_bm25_service
    app.dependency_overrides[get_reranking_service] = lambda: fake_reranker

    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()


def test_health_endpoint_returns_healthy(api_client: TestClient) -> None:
    """GET /health should return 200 OK and {"status": "healthy"}."""
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_default_settings_contain_required_keys() -> None:
    """Verify all required configuration attributes exist with valid defaults."""
    current = get_settings()
    assert current.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert current.chunk_size > 0
    assert 0 <= current.chunk_overlap < current.chunk_size
    assert current.default_top_k > 0
    assert current.vector_database_path
    assert current.upload_directory
    assert current.ollama_base_url
    assert current.ollama_model
    assert current.reranker_model
    assert current.dense_weight == 0.5
    assert current.bm25_weight == 0.5
    assert current.rrf_constant == 60


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap", "top_k"),
    [
        (0, 0, 5),
        (-10, 0, 5),
        (100, -1, 5),
        (100, 100, 5),
        (100, 150, 5),
        (100, 10, 0),
    ],
)
def test_invalid_configuration_raises_validation_error(
    chunk_size: int, chunk_overlap: int, top_k: int
) -> None:
    """Invalid chunk or top-K configuration values must fail loudly."""
    with pytest.raises(ValidationError):
        Settings(chunk_size=chunk_size, chunk_overlap=chunk_overlap, default_top_k=top_k)


@pytest.mark.parametrize(
    ("dense_weight", "bm25_weight"),
    [
        (-0.1, 0.5),
        (0.5, -0.1),
        (0.0, 0.0),
    ],
)
def test_invalid_hybrid_weight_settings_raise_validation_error(
    dense_weight: float, bm25_weight: float
) -> None:
    """Invalid default hybrid weights must fail validation at startup."""
    with pytest.raises(ValidationError):
        Settings(dense_weight=dense_weight, bm25_weight=bm25_weight)


@pytest.mark.parametrize("bad_rrf_constant", [0, -1, -60])
def test_invalid_rrf_constant_setting_raises_validation_error(bad_rrf_constant: int) -> None:
    """Non-positive RRF_CONSTANT must fail validation at startup."""
    with pytest.raises(ValidationError):
        Settings(rrf_constant=bad_rrf_constant)


def test_upload_list_chunks_vector_search_and_delete_txt(api_client: TestClient) -> None:
    """Full Phase 1-2 TXT flow: upload, list, inspect chunks, retrieve, and delete."""
    upload_res = api_client.post(
        "/documents/upload",
        files={
            "file": (
                "policy.txt",
                b"Placement eligibility requires a minimum 7.0 CGPA and zero active backlogs.",
                "text/plain",
            )
        },
    )
    assert upload_res.status_code == 201
    doc = upload_res.json()
    doc_id = doc["document_id"]
    assert doc["document_name"] == "policy.txt"
    assert doc["file_type"] == "txt"
    assert doc["chunk_count"] >= 1

    list_res = api_client.get("/documents")
    assert list_res.status_code == 200
    assert list_res.json()["total"] == 1

    get_res = api_client.get(f"/documents/{doc_id}")
    assert get_res.status_code == 200
    assert get_res.json()["document_id"] == doc_id

    chunks_res = api_client.get(f"/documents/{doc_id}/chunks")
    assert chunks_res.status_code == 200
    chunks_payload = chunks_res.json()
    assert chunks_payload["chunk_count"] == doc["chunk_count"]
    assert chunks_payload["chunks"][0]["page_number"] is None

    search_res = api_client.post(
        "/retrieval/vector",
        json={"query": "What is the placement eligibility CGPA?", "top_k": 3},
    )
    assert search_res.status_code == 200
    search_payload = search_res.json()
    assert search_payload["strategy"] == "vector"
    assert len(search_payload["results"]) == 1
    assert search_payload["results"][0]["document_id"] == doc_id
    assert search_payload["results"][0]["score_type"] == "cosine_similarity"

    del_res = api_client.delete(f"/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True

    after_delete_search = api_client.post(
        "/retrieval/vector",
        json={"query": "placement eligibility", "top_k": 3},
    )
    assert after_delete_search.status_code == 200
    assert after_delete_search.json()["results"] == []


def test_upload_pdf_preserves_page_numbers(api_client: TestClient) -> None:
    """Uploaded PDF should preserve 1-based page numbers on extracted chunks."""
    pdf_bytes = _make_pdf_bytes(["Page one placement details.", "Page two library rules."])
    upload_res = api_client.post(
        "/documents/upload",
        files={"file": ("handbook.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 201
    doc = upload_res.json()
    assert doc["file_type"] == "pdf"
    assert doc["page_count"] == 2

    chunks_res = api_client.get(f"/documents/{doc['document_id']}/chunks")
    assert chunks_res.status_code == 200
    pages = [c["page_number"] for c in chunks_res.json()["chunks"]]
    assert pages == [1, 2]


def test_rejects_unsupported_and_empty_uploads(api_client: TestClient) -> None:
    """Unsupported extensions and empty files must return clear 400 errors."""
    bad_ext = api_client.post(
        "/documents/upload",
        files={"file": ("script.py", b"print('hi')", "text/x-python")},
    )
    assert bad_ext.status_code == 400

    empty_file = api_client.post(
        "/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert empty_file.status_code == 400


def test_relative_cache_paths_anchor_to_project_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Relative model cache paths must resolve under PROJECT_ROOT regardless of CWD."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("SENTENCE_TRANSFORMERS_HOME", raising=False)
    monkeypatch.delenv("TORCH_HOME", raising=False)

    scoped = Settings(
        hf_home="./data/cache/huggingface",
        sentence_transformers_home="./data/cache/huggingface/hub",
        torch_home="./data/cache/torch",
    )
    scoped.apply_cache_environment()

    import os

    expected_hf = str((PROJECT_ROOT / "data/cache/huggingface").resolve())
    expected_st = str((PROJECT_ROOT / "data/cache/huggingface/hub").resolve())
    expected_torch = str((PROJECT_ROOT / "data/cache/torch").resolve())
    assert os.environ["HF_HOME"] == expected_hf
    assert os.environ["SENTENCE_TRANSFORMERS_HOME"] == expected_st
    assert os.environ["TORCH_HOME"] == expected_torch


def test_generation_endpoint_returns_grounded_answer_and_citations(
    api_client: TestClient,
) -> None:
    """POST /generation/answer should retrieve chunks, call Ollama, and format citations."""
    pdf_bytes = _make_pdf_bytes(
        [
            "Placement eligibility requires a minimum 7.0 CGPA and zero backlogs.",
            "Library borrowing limit is five books.",
        ]
    )
    upload_pdf = api_client.post(
        "/documents/upload",
        files={"file": ("placement_policy.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_pdf.status_code == 201

    upload_txt = api_client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"Campus library hours are 8 AM to 8 PM.", "text/plain")},
    )
    assert upload_txt.status_code == 201

    def _mock_ollama_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://localhost:11434/api/chat"
        return httpx.Response(
            200,
            json={
                "model": "llama3.2",
                "message": {
                    "role": "assistant",
                    "content": "Minimum 7.0 CGPA and zero backlogs are required.",
                },
            },
        )

    def _override_gen_service() -> GenerationService:
        retrieval_svc = get_retrieval_service(
            embedding_service=app.dependency_overrides[get_embedding_service](),
            vector_store=app.dependency_overrides[get_vector_store](),
            bm25_service=app.dependency_overrides[get_bm25_service](),
            reranking_service=app.dependency_overrides[get_reranking_service](),
        )
        return GenerationService(
            retrieval_service=retrieval_svc,
            ollama_base_url="http://localhost:11434",
            ollama_model="llama3.2",
            timeout_seconds=10.0,
            http_client=httpx.Client(transport=httpx.MockTransport(_mock_ollama_handler)),
        )

    app.dependency_overrides[get_generation_service] = _override_gen_service

    resp = api_client.post(
        "/generation/answer",
        json={"query": "What is the placement eligibility CGPA?", "top_k": 3},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Minimum 7.0 CGPA and zero backlogs are required."
    assert body["generation_model"] == "llama3.2"
    assert body["fallback_used"] is False
    assert body["error_message"] is None
    assert len(body["retrieval_results"]) == 3
    assert len(body["sources"]) == 3

    first_source = body["sources"][0]
    assert first_source["document_name"] == "placement_policy.pdf"
    assert first_source["page_number"] == 1
    assert first_source["citation_text"].startswith(
        f"Source: placement_policy.pdf, page 1, chunk {first_source['chunk_id']}"
    )

    txt_sources = [s for s in body["sources"] if s["document_name"] == "notes.txt"]
    assert len(txt_sources) == 1
    assert txt_sources[0]["page_number"] is None
    assert "page N/A" in txt_sources[0]["citation_text"]


def test_generation_endpoint_handles_ollama_connection_failure_fallback(
    api_client: TestClient,
) -> None:
    """Ollama connection errors must trigger transparent extractive fallback and preserve chunks."""
    upload_res = api_client.post(
        "/documents/upload",
        files={
            "file": (
                "policy.txt",
                b"Placement eligibility requires clearing all core courses.",
                "text/plain",
            )
        },
    )
    assert upload_res.status_code == 201

    def _failing_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    def _override_failing_gen() -> GenerationService:
        retrieval_svc = get_retrieval_service(
            embedding_service=app.dependency_overrides[get_embedding_service](),
            vector_store=app.dependency_overrides[get_vector_store](),
            bm25_service=app.dependency_overrides[get_bm25_service](),
            reranking_service=app.dependency_overrides[get_reranking_service](),
        )
        return GenerationService(
            retrieval_service=retrieval_svc,
            ollama_base_url="http://localhost:11434",
            ollama_model="llama3.2",
            timeout_seconds=5.0,
            http_client=httpx.Client(transport=httpx.MockTransport(_failing_handler)),
        )

    app.dependency_overrides[get_generation_service] = _override_failing_gen

    fallback_resp = api_client.post(
        "/generation/answer",
        json={"query": "What is the placement eligibility?", "top_k": 2},
    )
    assert fallback_resp.status_code == 200
    fallback_body = fallback_resp.json()
    assert fallback_body["fallback_used"] is True
    assert fallback_body["generation_model"] == "extractive_fallback"
    assert "Could not connect to Ollama" in fallback_body["error_message"]
    assert fallback_body["notice"]
    assert "[Extractive Fallback - Ollama Unavailable]" in fallback_body["answer"]
    assert len(fallback_body["retrieval_results"]) == 1
    assert len(fallback_body["sources"]) == 1

    no_fallback_resp = api_client.post(
        "/generation/answer",
        json={
            "query": "What is the placement eligibility?",
            "top_k": 2,
            "use_extractive_fallback": False,
        },
    )
    assert no_fallback_resp.status_code == 200
    no_fallback_body = no_fallback_resp.json()
    assert no_fallback_body["fallback_used"] is False
    assert no_fallback_body["generation_model"] == "unavailable"
    assert no_fallback_body["answer"] == ""
    assert "Could not connect to Ollama" in no_fallback_body["error_message"]
    assert len(no_fallback_body["retrieval_results"]) == 1


def test_generation_endpoint_empty_index_and_input_validation(
    api_client: TestClient,
) -> None:
    """Empty index should return clean unavailable status; bad inputs must return 400/422."""
    empty_resp = api_client.post(
        "/generation/answer",
        json={"query": "What is the placement policy?", "top_k": 3},
    )
    assert empty_resp.status_code == 200
    empty_body = empty_resp.json()
    assert empty_body["generation_model"] == "unavailable"
    assert empty_body["fallback_used"] is False
    assert empty_body["sources"] == []
    assert empty_body["retrieval_results"] == []

    blank_query_resp = api_client.post(
        "/generation/answer",
        json={"query": "   ", "top_k": 3},
    )
    assert blank_query_resp.status_code == 422

    bad_top_k_resp = api_client.post(
        "/generation/answer",
        json={"query": "Valid question?", "top_k": 0},
    )
    assert bad_top_k_resp.status_code == 422

    bad_strategy_resp = api_client.post(
        "/generation/answer",
        json={"query": "Valid question?", "top_k": 3, "strategy": "invalid_strategy"},
    )
    assert bad_strategy_resp.status_code == 400


def test_rerank_endpoint_reorders_preserves_metadata_and_toggles(
    api_client: TestClient,
) -> None:
    """POST /retrieval/rerank must support auto-retrieval, toggle off, and explicit candidates."""
    pdf_bytes = _make_pdf_bytes(
        [
            "Placement eligibility requires a minimum 7.0 CGPA.",
            "Library borrowing rules allow five books per student.",
        ]
    )
    assert (
        api_client.post(
            "/documents/upload",
            files={"file": ("campus_guide.pdf", pdf_bytes, "application/pdf")},
        ).status_code
        == 201
    )
    assert (
        api_client.post(
            "/documents/upload",
            files={"file": ("extra.txt", b"General hostel notice.", "text/plain")},
        ).status_code
        == 201
    )

    rerank_resp = api_client.post(
        "/retrieval/rerank",
        json={"query": "What is the placement CGPA?", "initial_top_k": 3, "top_k": 2},
    )
    assert rerank_resp.status_code == 200
    body = rerank_resp.json()
    assert body["reranked"] is True
    assert body["reranker_model"] == "api-test-reranker"
    assert body["initial_top_k"] == 3
    assert body["top_k"] == 2
    assert len(body["results"]) == 2
    # _KeywordRerankerModel scores 'library' (4.5) above 'placement/cgpa' (2.5), flipping order.
    assert "Library borrowing rules" in body["results"][0]["text"]
    assert body["results"][0]["rank"] == 1
    assert body["results"][0]["original_rank"] >= 1
    assert body["results"][0]["original_score"] is not None
    assert body["results"][0]["reranker_score"] == 4.5
    assert body["results"][0]["score_type"] == "cross_encoder_logit"
    assert body["results"][0]["reranked"] is True
    assert body["results"][0]["page_number"] == 2

    disabled_resp = api_client.post(
        "/retrieval/rerank",
        json={"query": "What is the placement CGPA?", "top_k": 3, "rerank": False},
    )
    assert disabled_resp.status_code == 200
    disabled_body = disabled_resp.json()
    assert disabled_body["reranked"] is False
    assert disabled_body["reranker_model"] is None
    assert all(r["reranked"] is False for r in disabled_body["results"])
    assert all(r["reranker_score"] is None for r in disabled_body["results"])

    explicit_resp = api_client.post(
        "/retrieval/rerank",
        json={
            "query": "library",
            "top_k": 2,
            "candidates": disabled_body["results"],
        },
    )
    assert explicit_resp.status_code == 200
    explicit_body = explicit_resp.json()
    assert explicit_body["reranked"] is True
    assert "Library borrowing rules" in explicit_body["results"][0]["text"]


def test_rerank_endpoint_validation_empty_index_and_generation_rerank(
    api_client: TestClient,
) -> None:
    """Empty index returns []; invalid params return 422/400; generation uses reranked context."""
    empty_resp = api_client.post(
        "/retrieval/rerank",
        json={"query": "placement", "initial_top_k": 5, "top_k": 2},
    )
    assert empty_resp.status_code == 200
    assert empty_resp.json()["results"] == []

    assert (
        api_client.post("/retrieval/rerank", json={"query": "   "}).status_code == 422
    )
    assert (
        api_client.post("/retrieval/rerank", json={"query": "ok", "top_k": 0}).status_code == 422
    )
    assert (
        api_client.post(
            "/retrieval/rerank",
            json={"query": "ok", "initial_top_k": 2, "top_k": 5},
        ).status_code
        == 400
    )

    pdf_bytes = _make_pdf_bytes(
        [
            "Placement eligibility requires a minimum 7.0 CGPA.",
            "Library borrowing limit is five books.",
        ]
    )
    assert (
        api_client.post(
            "/documents/upload",
            files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
        ).status_code
        == 201
    )

    def _mock_ollama(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"model": "llama3.2", "message": {"role": "assistant", "content": "Five books."}},
        )

    def _override_gen() -> GenerationService:
        retrieval_svc = get_retrieval_service(
            embedding_service=app.dependency_overrides[get_embedding_service](),
            vector_store=app.dependency_overrides[get_vector_store](),
            bm25_service=app.dependency_overrides[get_bm25_service](),
            reranking_service=app.dependency_overrides[get_reranking_service](),
        )
        return GenerationService(
            retrieval_service=retrieval_svc,
            http_client=httpx.Client(transport=httpx.MockTransport(_mock_ollama)),
        )

    app.dependency_overrides[get_generation_service] = _override_gen

    gen_resp = api_client.post(
        "/generation/answer",
        json={
            "query": "What is the placement CGPA?",
            "top_k": 1,
            "initial_top_k": 2,
            "rerank": True,
        },
    )
    assert gen_resp.status_code == 200
    gen_body = gen_resp.json()
    assert gen_body["reranked"] is True
    assert gen_body["reranker_model"] == "api-test-reranker"
    assert len(gen_body["retrieval_results"]) == 1
    assert "Library borrowing limit" in gen_body["retrieval_results"][0]["text"]
    assert gen_body["retrieval_results"][0]["reranked"] is True
    assert gen_body["sources"][0]["chunk_id"] == gen_body["retrieval_results"][0]["chunk_id"]


def test_unified_search_endpoint_across_vector_bm25_hybrid_and_rerank(
    api_client: TestClient,
) -> None:
    """POST /retrieval/search must support vector, bm25, hybrid, reranking, and deletion sync."""
    pdf_bytes = _make_pdf_bytes(
        [
            "Placement eligibility requires a minimum 7.0 CGPA.",
            "Library borrowing rules allow five books per student.",
        ]
    )
    upload_pdf = api_client.post(
        "/documents/upload",
        files={"file": ("campus_guide.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_pdf.status_code == 201
    pdf_doc_id = upload_pdf.json()["document_id"]

    upload_txt = api_client.post(
        "/documents/upload",
        files={
            "file": (
                "scholarship.txt",
                b"Merit scholarship deadline is October 15 every year.",
                "text/plain",
            )
        },
    )
    assert upload_txt.status_code == 201

    # 1. Vector strategy
    vec_resp = api_client.post(
        "/retrieval/search",
        json={"query": "placement CGPA", "strategy": "vector", "top_k": 2, "rerank": False},
    )
    assert vec_resp.status_code == 200
    vec_body = vec_resp.json()
    assert vec_body["strategy"] == "vector"
    assert vec_body["dense_weight"] is None
    assert vec_body["bm25_weight"] is None
    assert vec_body["reranked"] is False
    assert vec_body["results"][0]["score_type"] == "cosine_similarity"

    # 2. BM25 strategy on exact keyword match
    bm25_resp = api_client.post(
        "/retrieval/search",
        json={"query": "October 15 scholarship", "strategy": "bm25", "top_k": 2, "rerank": False},
    )
    assert bm25_resp.status_code == 200
    bm25_body = bm25_resp.json()
    assert bm25_body["strategy"] == "bm25"
    assert bm25_body["dense_weight"] is None
    assert bm25_body["bm25_weight"] is None
    assert len(bm25_body["results"]) == 1
    assert bm25_body["results"][0]["document_name"] == "scholarship.txt"
    assert bm25_body["results"][0]["page_number"] is None
    assert bm25_body["results"][0]["score_type"] == "bm25"

    # 3. Hybrid strategy without rerank
    hyb_resp = api_client.post(
        "/retrieval/search",
        json={
            "query": "placement CGPA",
            "strategy": "hybrid",
            "top_k": 3,
            "dense_weight": 0.4,
            "bm25_weight": 0.6,
            "rerank": False,
        },
    )
    assert hyb_resp.status_code == 200
    hyb_body = hyb_resp.json()
    assert hyb_body["strategy"] == "hybrid"
    assert hyb_body["dense_weight"] == 0.4
    assert hyb_body["bm25_weight"] == 0.6
    assert hyb_body["reranked"] is False
    assert hyb_body["results"][0]["score_type"] == "hybrid_weighted_sum"
    assert hyb_body["results"][0]["normalized_dense_score"] is not None
    assert hyb_body["results"][0]["normalized_bm25_score"] is not None

    # 4. Hybrid strategy with rerank=True
    hyb_rerank_resp = api_client.post(
        "/retrieval/search",
        json={
            "query": "placement CGPA",
            "strategy": "hybrid",
            "top_k": 2,
            "dense_weight": 0.5,
            "bm25_weight": 0.5,
            "rerank": True,
        },
    )
    assert hyb_rerank_resp.status_code == 200
    rr_body = hyb_rerank_resp.json()
    assert rr_body["reranked"] is True
    assert rr_body["reranker_model"] == "api-test-reranker"
    assert rr_body["results"][0]["reranked"] is True
    assert rr_body["results"][0]["original_score_type"] == "hybrid_weighted_sum"

    # 5. Deleting a document must remove its chunks from BM25 too
    assert api_client.delete(f"/documents/{pdf_doc_id}").status_code == 200
    after_del = api_client.post(
        "/retrieval/search",
        json={"query": "minimum 7.0 CGPA", "strategy": "bm25", "top_k": 5, "rerank": False},
    )
    assert after_del.status_code == 200
    assert after_del.json()["results"] == []


def test_search_endpoint_validation_and_generation_hybrid(api_client: TestClient) -> None:
    """Invalid weights/strategies must fail cleanly and /generation/answer supports hybrid."""
    assert (
        api_client.post(
            "/retrieval/search",
            json={"query": "ok", "strategy": "hybrid", "dense_weight": 0.0, "bm25_weight": 0.0},
        ).status_code
        == 422
    )
    assert (
        api_client.post(
            "/retrieval/search",
            json={"query": "ok", "strategy": "hybrid", "dense_weight": -0.5, "bm25_weight": 0.5},
        ).status_code
        == 422
    )
    assert (
        api_client.post(
            "/retrieval/search",
            json={"query": "ok", "strategy": "unknown_method"},
        ).status_code
        == 400
    )

    assert (
        api_client.post(
            "/documents/upload",
            files={"file": ("rules.txt", b"Hostel gate closes at 10 PM sharp.", "text/plain")},
        ).status_code
        == 201
    )

    def _mock_ollama(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"model": "llama3.2", "message": {"role": "assistant", "content": "10 PM."}},
        )

    def _override_gen() -> GenerationService:
        retrieval_svc = get_retrieval_service(
            embedding_service=app.dependency_overrides[get_embedding_service](),
            vector_store=app.dependency_overrides[get_vector_store](),
            bm25_service=app.dependency_overrides[get_bm25_service](),
            reranking_service=app.dependency_overrides[get_reranking_service](),
        )
        return GenerationService(
            retrieval_service=retrieval_svc,
            http_client=httpx.Client(transport=httpx.MockTransport(_mock_ollama)),
        )

    app.dependency_overrides[get_generation_service] = _override_gen

    gen_resp = api_client.post(
        "/generation/answer",
        json={
            "query": "When does the hostel gate close?",
            "strategy": "hybrid",
            "dense_weight": 0.3,
            "bm25_weight": 0.7,
            "top_k": 1,
            "rerank": False,
        },
    )
    assert gen_resp.status_code == 200
    body = gen_resp.json()
    assert body["answer"] == "10 PM."
    assert body["retrieval_results"][0]["score_type"] == "hybrid_weighted_sum"


def test_startup_hydrates_bm25_index_from_sqlite(tmp_path: Path) -> None:
    """Backend lifespan must rebuild the BM25 index from existing SQLite chunks on startup."""
    from backend.app.models.chunk import Chunk
    from backend.app.models.document import Document

    db_path = tmp_path / "startup.db"
    test_settings = Settings(
        database_url=f"sqlite:///{db_path}",
        upload_directory=str(tmp_path / "uploads"),
        vector_database_path=str(tmp_path / "chroma"),
        chroma_collection_name="startup_test",
    )
    test_settings.ensure_directories()

    engine = create_engine(test_settings.database_url, connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    with TestingSessionLocal() as db:
        db.add(
            Document(
                id="doc_seed",
                document_name="seed.txt",
                file_type="txt",
                file_path=str(tmp_path / "uploads" / "seed.txt"),
                file_size_bytes=42,
                page_count=None,
                chunk_count=1,
                ingestion_status="completed",
            )
        )
        db.add(
            Chunk(
                id="doc_seed_chunk_0000",
                document_id="doc_seed",
                document_name="seed.txt",
                chunk_index=0,
                page_number=None,
                text="Persisted startup keyword zymurgy policy.",
            )
        )
        db.commit()

    def _override_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    startup_bm25 = BM25Service()
    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_bm25_service] = lambda: startup_bm25

    try:
        with TestClient(app) as client:
            resp = client.post(
                "/retrieval/search",
                json={"query": "zymurgy", "strategy": "bm25", "top_k": 3, "rerank": False},
            )
            assert resp.status_code == 200
            results = resp.json()["results"]
            assert len(results) == 1
            assert results[0]["chunk_id"] == "doc_seed_chunk_0000"
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_dataset_crud_and_chunk_id_validation(api_client: TestClient) -> None:
    """Dataset and question endpoints must validate chunk existence and support CRUD."""
    upload = api_client.post(
        "/documents/upload",
        files={
            "file": (
                "policy.txt",
                b"Placement eligibility requires 7.0 CGPA. Library limit is five books.",
                "text/plain",
            )
        },
    )
    assert upload.status_code == 201
    doc_id = upload.json()["document_id"]
    chunks = api_client.get(f"/documents/{doc_id}/chunks").json()["chunks"]
    assert len(chunks) >= 1
    chunk_id = chunks[0]["chunk_id"]

    # Create dataset
    ds_resp = api_client.post(
        "/datasets",
        json={"dataset_name": "Campus Eval", "description": "Unit test dataset"},
    )
    assert ds_resp.status_code == 201
    dataset_id = ds_resp.json()["dataset_id"]
    assert ds_resp.json()["question_count"] == 0

    # Reject empty relevant_chunk_ids (422) and non-existent chunk IDs (400)
    assert (
        api_client.post(
            f"/datasets/{dataset_id}/questions",
            json={"question_text": "What CGPA?", "relevant_chunk_ids": []},
        ).status_code
        == 422
    )
    bad_chunk = api_client.post(
        f"/datasets/{dataset_id}/questions",
        json={"question_text": "What CGPA?", "relevant_chunk_ids": ["nonexistent_chunk"]},
    )
    assert bad_chunk.status_code == 400
    assert "nonexistent_chunk" in bad_chunk.json()["detail"]

    # Add valid question
    q_resp = api_client.post(
        f"/datasets/{dataset_id}/questions",
        json={
            "question_text": "What is the minimum placement CGPA?",
            "relevant_chunk_ids": [chunk_id, chunk_id],
        },
    )
    assert q_resp.status_code == 201
    question_id = q_resp.json()["question_id"]
    assert q_resp.json()["relevant_chunk_ids"] == [chunk_id]

    # Update question
    upd_resp = api_client.put(
        f"/datasets/{dataset_id}/questions/{question_id}",
        json={"question_text": "Updated placement CGPA question?"},
    )
    assert upd_resp.status_code == 200
    assert upd_resp.json()["question_text"] == "Updated placement CGPA question?"

    # List & Get dataset
    list_resp = api_client.get("/datasets")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1
    assert list_resp.json()["datasets"][0]["question_count"] == 1

    detail_resp = api_client.get(f"/datasets/{dataset_id}")
    assert detail_resp.status_code == 200
    assert len(detail_resp.json()["questions"]) == 1

    # Delete question
    del_resp = api_client.delete(f"/datasets/{dataset_id}/questions/{question_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert api_client.get(f"/datasets/{dataset_id}").json()["question_count"] == 0


def test_run_experiments_across_strategies_rerank_and_persistence(
    api_client: TestClient,
) -> None:
    """Experiments must run across vector, bm25, hybrid (+rerank) and record only used config."""
    pdf_bytes = _make_pdf_bytes(
        [
            "Placement eligibility requires a minimum 7.0 CGPA and zero backlogs.",
            "Library borrowing rules allow five books per undergraduate student.",
        ]
    )
    upload = api_client.post(
        "/documents/upload",
        files={"file": ("handbook.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201
    doc_id = upload.json()["document_id"]
    chunks = api_client.get(f"/documents/{doc_id}/chunks").json()["chunks"]
    placement_chunk_id = next(c["chunk_id"] for c in chunks if "7.0 CGPA" in c["text"])
    library_chunk_id = next(c["chunk_id"] for c in chunks if "five books" in c["text"])

    ds = api_client.post("/datasets", json={"dataset_name": "Handbook Eval"}).json()
    dataset_id = ds["dataset_id"]

    # Empty dataset cannot run an experiment
    assert (
        api_client.post(
            "/experiments/run",
            json={"dataset_id": dataset_id, "retrieval_strategy": "vector", "top_k": 2},
        ).status_code
        == 400
    )

    api_client.post(
        f"/datasets/{dataset_id}/questions",
        json={
            "question_text": "What is the minimum placement CGPA?",
            "relevant_chunk_ids": [placement_chunk_id],
        },
    )
    api_client.post(
        f"/datasets/{dataset_id}/questions",
        json={
            "question_text": "How many library books can students borrow?",
            "relevant_chunk_ids": [library_chunk_id],
        },
    )

    # 1. BM25 without reranking -> embedding_model, dense_weight, bm25_weight, reranker_model=None
    bm25_exp = api_client.post(
        "/experiments/run",
        json={
            "dataset_id": dataset_id,
            "retrieval_strategy": "bm25",
            "top_k": 2,
            "reranking_enabled": False,
        },
    )
    assert bm25_exp.status_code == 201
    bm25_body = bm25_exp.json()
    assert bm25_body["retrieval_strategy"] == "bm25"
    assert bm25_body["embedding_model"] is None
    assert bm25_body["dense_weight"] is None
    assert bm25_body["bm25_weight"] is None
    assert bm25_body["reranking_enabled"] is False
    assert bm25_body["reranker_model"] is None
    assert bm25_body["labeled_question_count"] == 2
    assert bm25_body["hit_rate_at_k"] == pytest.approx(1.0)
    assert bm25_body["avg_latency_ms"] >= 0.0
    assert Path(bm25_body["trace_file_path"]).exists()

    # 2. Vector without reranking -> embedding_model recorded, weights=None
    vec_exp = api_client.post(
        "/experiments/run",
        json={
            "dataset_id": dataset_id,
            "retrieval_strategy": "vector",
            "top_k": 2,
            "reranking_enabled": False,
        },
    )
    assert vec_exp.status_code == 201
    vec_body = vec_exp.json()
    assert vec_body["embedding_model"] == "api-test-embedder"
    assert vec_body["dense_weight"] is None
    assert vec_body["bm25_weight"] is None
    assert vec_body["reranker_model"] is None

    # 3. Hybrid with reranking -> weights, embedding_model, and reranker_model all recorded
    hyb_exp = api_client.post(
        "/experiments/run",
        json={
            "dataset_id": dataset_id,
            "retrieval_strategy": "hybrid",
            "top_k": 2,
            "dense_weight": 0.5,
            "bm25_weight": 0.5,
            "reranking_enabled": True,
        },
    )
    assert hyb_exp.status_code == 201
    hyb_body = hyb_exp.json()
    assert hyb_body["retrieval_strategy"] == "hybrid"
    assert hyb_body["embedding_model"] == "api-test-embedder"
    assert hyb_body["dense_weight"] == 0.5
    assert hyb_body["bm25_weight"] == 0.5
    assert hyb_body["reranking_enabled"] is True
    assert hyb_body["reranker_model"] == "api-test-reranker"
    assert len(hyb_body["question_results"]) == 2
    assert hyb_body["question_results"][0]["retrieved_chunks"][0]["reranked"] is True

    # List & get saved experiments
    list_exp = api_client.get("/experiments")
    assert list_exp.status_code == 200
    assert list_exp.json()["total"] == 3

    fetched = api_client.get(f"/experiments/{hyb_body['experiment_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["experiment_id"] == hyb_body["experiment_id"]
    assert len(fetched.json()["question_results"]) == 2


def test_rrf_search_rerank_and_generation_endpoints(api_client: TestClient) -> None:
    """POST /retrieval/search, /rerank, and /generation/answer must support strategy='rrf'."""
    pdf_bytes = _make_pdf_bytes(
        [
            "Placement eligibility requires a minimum 7.0 CGPA.",
            "Library borrowing rules allow five books per student.",
        ]
    )
    assert (
        api_client.post(
            "/documents/upload",
            files={"file": ("campus_guide.pdf", pdf_bytes, "application/pdf")},
        ).status_code
        == 201
    )
    assert (
        api_client.post(
            "/documents/upload",
            files={"file": ("notes.txt", b"Campus library opens at 8 AM.", "text/plain")},
        ).status_code
        == 201
    )

    # 1. Invalid rrf_constant must fail with 422
    assert (
        api_client.post(
            "/retrieval/search",
            json={"query": "placement CGPA", "strategy": "rrf", "rrf_constant": 0},
        ).status_code
        == 422
    )

    # 2. Existing weighted hybrid stays unchanged and reports rrf_constant=None
    weighted_resp = api_client.post(
        "/retrieval/search",
        json={"query": "placement CGPA", "strategy": "hybrid", "top_k": 2, "rerank": False},
    )
    assert weighted_resp.status_code == 200
    weighted_body = weighted_resp.json()
    assert weighted_body["rrf_constant"] is None
    assert weighted_body["results"][0]["score_type"] == "hybrid_weighted_sum"
    assert weighted_body["results"][0]["weighted_hybrid_score"] is not None

    # 3. RRF search without reranking
    rrf_resp = api_client.post(
        "/retrieval/search",
        json={
            "query": "placement CGPA",
            "strategy": "rrf",
            "top_k": 2,
            "rrf_constant": 25,
            "rerank": False,
        },
    )
    assert rrf_resp.status_code == 200
    rrf_body = rrf_resp.json()
    assert rrf_body["strategy"] == "rrf"
    assert rrf_body["rrf_constant"] == 25
    assert rrf_body["dense_weight"] is None
    assert rrf_body["bm25_weight"] is None
    assert rrf_body["reranked"] is False
    assert rrf_body["results"][0]["score_type"] == "rrf"
    assert rrf_body["results"][0]["retrieval_strategy"] == "rrf"
    assert rrf_body["results"][0]["rrf_score"] == rrf_body["results"][0]["score"]
    assert rrf_body["results"][0]["final_rank"] == 1
    assert rrf_body["results"][0]["vector_rank"] is not None
    assert rrf_body["results"][0]["bm25_rank"] is not None

    # 4. RRF followed by Cross-Encoder reranking via /retrieval/search and /retrieval/rerank
    rrf_rerank_resp = api_client.post(
        "/retrieval/search",
        json={"query": "placement CGPA", "strategy": "rrf", "top_k": 2, "rerank": True},
    )
    assert rrf_rerank_resp.status_code == 200
    rr_body = rrf_rerank_resp.json()
    assert rr_body["rrf_constant"] == 60
    assert rr_body["reranked"] is True
    assert rr_body["reranker_model"] == "api-test-reranker"
    assert "Library borrowing rules" in rr_body["results"][0]["text"]
    assert rr_body["results"][0]["original_score_type"] == "rrf"
    assert rr_body["results"][0]["rrf_score"] == rr_body["results"][0]["original_score"]
    assert rr_body["results"][0]["final_rank"] == 1

    rerank_endpoint_resp = api_client.post(
        "/retrieval/rerank",
        json={"query": "placement CGPA", "strategy": "rrf", "top_k": 2, "rrf_constant": 30},
    )
    assert rerank_endpoint_resp.status_code == 200
    assert rerank_endpoint_resp.json()["rrf_constant"] == 30
    assert rerank_endpoint_resp.json()["results"][0]["original_score_type"] == "rrf"

    # 5. Grounded generation works with strategy="rrf"
    def _mock_ollama(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"model": "llama3.2", "message": {"role": "assistant", "content": "7.0 CGPA."}},
        )

    def _override_gen() -> GenerationService:
        retrieval_svc = get_retrieval_service(
            embedding_service=app.dependency_overrides[get_embedding_service](),
            vector_store=app.dependency_overrides[get_vector_store](),
            bm25_service=app.dependency_overrides[get_bm25_service](),
            reranking_service=app.dependency_overrides[get_reranking_service](),
        )
        return GenerationService(
            retrieval_service=retrieval_svc,
            http_client=httpx.Client(transport=httpx.MockTransport(_mock_ollama)),
        )

    app.dependency_overrides[get_generation_service] = _override_gen
    gen_resp = api_client.post(
        "/generation/answer",
        json={
            "query": "What is the placement CGPA?",
            "strategy": "rrf",
            "rrf_constant": 40,
            "top_k": 2,
            "rerank": False,
        },
    )
    assert gen_resp.status_code == 200
    gen_body = gen_resp.json()
    assert gen_body["answer"] == "7.0 CGPA."
    assert gen_body["retrieval_results"][0]["score_type"] == "rrf"


def test_extended_dataset_fields_validation_and_rrf_experiments(
    api_client: TestClient,
) -> None:
    """Datasets and experiments must support Update 2 fields, unanswerable, and RRF."""
    from backend.app.services import dataset_service

    pdf_bytes = _make_pdf_bytes(
        [
            "Placement eligibility requires a minimum 7.0 CGPA and zero backlogs.",
            "Library borrowing limit is five books for undergraduate students.",
        ]
    )
    doc_a = api_client.post(
        "/documents/upload",
        files={"file": ("campus_a.pdf", pdf_bytes, "application/pdf")},
    )
    assert doc_a.status_code == 201
    doc_a_id = doc_a.json()["document_id"]
    chunks_a = api_client.get(f"/documents/{doc_a_id}/chunks").json()["chunks"]
    placement_cid = next(c["chunk_id"] for c in chunks_a if "7.0 CGPA" in c["text"])
    library_cid = next(c["chunk_id"] for c in chunks_a if "five books" in c["text"])

    doc_b = api_client.post(
        "/documents/upload",
        files={"file": ("campus_b.txt", b"Hostel gates close at 10 PM.", "text/plain")},
    )
    assert doc_b.status_code == 201
    doc_b_id = doc_b.json()["document_id"]
    chunk_b = api_client.get(f"/documents/{doc_b_id}/chunks").json()["chunks"][0]["chunk_id"]

    # Create dataset with optional document_collection_id
    ds = api_client.post(
        "/datasets",
        json={
            "dataset_name": "Extended Eval v2",
            "description": "Pre-Phase 9 enhanced schema test",
            "document_collection_id": "campus_collection_v1",
        },
    )
    assert ds.status_code == 201
    ds_body = ds.json()
    dataset_id = ds_body["dataset_id"]
    assert ds_body["document_collection_id"] == "campus_collection_v1"

    # Reject invalid enum values at API boundary (422)
    assert (
        api_client.post(
            f"/datasets/{dataset_id}/questions",
            json={
                "question_text": "Invalid answerability?",
                "relevant_chunk_ids": [placement_cid],
                "answerability": "maybe",
            },
        ).status_code
        == 422
    )
    assert (
        api_client.post(
            f"/datasets/{dataset_id}/questions",
            json={
                "question_text": "Invalid failure category?",
                "relevant_chunk_ids": [placement_cid],
                "failure_category": "hallucination",
            },
        ).status_code
        == 422
    )
    assert (
        api_client.post(
            f"/datasets/{dataset_id}/questions",
            json={
                "question_text": "Invalid question type?",
                "relevant_chunk_ids": [placement_cid],
                "question_type": "essay",
            },
        ).status_code
        == 422
    )

    # Reject invalid enums directly at service layer too
    override_db = next(app.dependency_overrides[get_db]())
    try:
        with pytest.raises(ValueError, match="Invalid answerability"):
            dataset_service.add_question(
                override_db,
                dataset_id,
                "Bad enum?",
                [placement_cid],
                answerability="invalid",
            )
    finally:
        override_db.close()

    # Reject empty chunks for answerable/partially_answerable, and nonexistent chunk IDs
    assert (
        api_client.post(
            f"/datasets/{dataset_id}/questions",
            json={
                "question_text": "Partial without chunks?",
                "relevant_chunk_ids": [],
                "answerability": "partially_answerable",
            },
        ).status_code
        == 422
    )
    assert (
        api_client.post(
            f"/datasets/{dataset_id}/questions",
            json={
                "question_text": "Unknown chunk ref?",
                "relevant_chunk_ids": ["missing_chunk_id"],
            },
        ).status_code
        == 400
    )

    # Reject chunk outside document_collection_id when collection ID matches a Document.id
    scoped_bad = api_client.post(
        f"/datasets/{dataset_id}/questions",
        json={
            "question_text": "Wrong doc scope?",
            "relevant_chunk_ids": [chunk_b],
            "document_collection_id": doc_a_id,
        },
    )
    assert scoped_bad.status_code == 400
    assert doc_a_id in scoped_bad.json()["detail"]

    # Add multi-chunk answerable question with all extended metadata
    q1 = api_client.post(
        f"/datasets/{dataset_id}/questions",
        json={
            "question_text": "What are placement CGPA and library borrowing rules?",
            "relevant_chunk_ids": [placement_cid, library_cid],
            "expected_answer": "Minimum 7.0 CGPA and up to five books.",
            "answerability": "partially_answerable",
            "failure_category": "multi_part_question",
            "question_type": "multi_part",
            "document_collection_id": doc_a_id,
        },
    )
    assert q1.status_code == 201
    q1_body = q1.json()
    assert q1_body["relevant_chunk_ids"] == [placement_cid, library_cid]
    assert q1_body["expected_answer"] == "Minimum 7.0 CGPA and up to five books."
    assert q1_body["answerability"] == "partially_answerable"
    assert q1_body["failure_category"] == "multi_part_question"
    assert q1_body["question_type"] == "multi_part"
    assert q1_body["document_collection_id"] == doc_a_id

    # Add unanswerable question cleanly with relevant_chunk_ids=[]
    q2 = api_client.post(
        f"/datasets/{dataset_id}/questions",
        json={
            "question_text": "What is the campus shuttle bus fare to the airport?",
            "relevant_chunk_ids": [],
            "answerability": "unanswerable",
            "failure_category": "potentially_unavailable",
            "question_type": "unanswerable",
        },
    )
    assert q2.status_code == 201
    q2_body = q2.json()
    assert q2_body["relevant_chunk_ids"] == []
    assert q2_body["answerability"] == "unanswerable"
    assert q2_body["document_collection_id"] == "campus_collection_v1"

    # Reject changing unanswerable -> answerable without providing relevant_chunk_ids
    assert (
        api_client.put(
            f"/datasets/{dataset_id}/questions/{q2_body['question_id']}",
            json={"answerability": "answerable"},
        ).status_code
        == 400
    )

    # Update q1 metadata and explicitly clear expected_answer with null
    q1_upd = api_client.put(
        f"/datasets/{dataset_id}/questions/{q1_body['question_id']}",
        json={
            "expected_answer": None,
            "failure_category": "keyword_mismatch",
            "question_type": "paraphrase",
        },
    )
    assert q1_upd.status_code == 200
    assert q1_upd.json()["expected_answer"] is None
    assert q1_upd.json()["failure_category"] == "keyword_mismatch"
    assert q1_upd.json()["question_type"] == "paraphrase"
    assert q1_upd.json()["answerability"] == "partially_answerable"

    # Run RRF experiment (with custom rrf_constant and reranking)
    rrf_exp = api_client.post(
        "/experiments/run",
        json={
            "dataset_id": dataset_id,
            "retrieval_strategy": "rrf",
            "top_k": 2,
            "rrf_constant": 45,
            "reranking_enabled": True,
        },
    )
    assert rrf_exp.status_code == 201
    rrf_body = rrf_exp.json()
    assert rrf_body["retrieval_strategy"] == "rrf"
    assert rrf_body["rrf_constant"] == 45
    assert rrf_body["embedding_model"] == "api-test-embedder"
    assert rrf_body["initial_top_k"] == 20
    assert rrf_body["dense_weight"] is None
    assert rrf_body["bm25_weight"] is None
    assert rrf_body["reranking_enabled"] is True
    assert rrf_body["reranker_model"] == "api-test-reranker"
    assert rrf_body["question_count"] == 2
    assert rrf_body["labeled_question_count"] == 1
    assert rrf_body["skipped_unlabeled_count"] == 1

    # Inspect per-question traces including unanswerable and nullable Phase 15 fields
    q_by_id = {item["question_id"]: item for item in rrf_body["question_results"]}
    eval_q1 = q_by_id[q1_body["question_id"]]
    assert eval_q1["status"] == "evaluated"
    assert eval_q1["retrieval_metrics"]["precision_at_k"] == eval_q1["precision_at_k"]
    assert eval_q1["answerability"] == "partially_answerable"
    assert eval_q1["failure_category"] == "keyword_mismatch"
    assert eval_q1["question_type"] == "paraphrase"
    assert eval_q1["generated_answer"] is None
    assert eval_q1["answer_correctness"] is None
    assert eval_q1["faithfulness"] is None
    assert eval_q1["citation_correctness"] is None
    assert eval_q1["abstention_result"] is None

    eval_q2 = q_by_id[q2_body["question_id"]]
    assert eval_q2["status"] == "skipped_unlabeled"
    assert eval_q2["precision_at_k"] is None
    assert eval_q2["recall_at_k"] is None
    assert len(eval_q2["retrieved_chunks"]) > 0
    assert eval_q2["answerability"] == "unanswerable"
    assert eval_q2["abstention_result"] is None

    # Non-RRF experiment leaves rrf_constant=None
    bm25_exp = api_client.post(
        "/experiments/run",
        json={
            "dataset_id": dataset_id,
            "retrieval_strategy": "bm25",
            "top_k": 2,
            "reranking_enabled": False,
        },
    )
    assert bm25_exp.status_code == 201
    assert bm25_exp.json()["rrf_constant"] is None


def test_legacy_sqlite_schema_migrates_without_data_loss(tmp_path: Path) -> None:
    """Existing pre-Update-2 SQLite databases must migrate cleanly and preserve rows."""
    import json
    import sqlite3

    from backend.app.database import ensure_schema_migrations

    legacy_db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_db_path)
    conn.executescript(
        """
        CREATE TABLE datasets (
            id VARCHAR(64) PRIMARY KEY,
            dataset_name VARCHAR(255) NOT NULL,
            description TEXT,
            created_at DATETIME NOT NULL
        );
        CREATE TABLE questions (
            id VARCHAR(64) PRIMARY KEY,
            dataset_id VARCHAR(64) NOT NULL,
            question_text TEXT NOT NULL,
            relevant_chunk_ids JSON NOT NULL,
            created_at DATETIME NOT NULL
        );
        CREATE TABLE experiments (
            id VARCHAR(64) PRIMARY KEY,
            dataset_id VARCHAR(64) NOT NULL,
            dataset_name VARCHAR(255) NOT NULL,
            retrieval_strategy VARCHAR(32) NOT NULL,
            embedding_model VARCHAR(255),
            chunk_size INTEGER NOT NULL,
            chunk_overlap INTEGER NOT NULL,
            top_k INTEGER NOT NULL,
            initial_top_k INTEGER,
            dense_weight FLOAT,
            bm25_weight FLOAT,
            reranking_enabled BOOLEAN NOT NULL,
            reranker_model VARCHAR(255),
            question_count INTEGER NOT NULL,
            labeled_question_count INTEGER NOT NULL,
            skipped_unlabeled_count INTEGER NOT NULL,
            avg_precision_at_k FLOAT NOT NULL,
            avg_recall_at_k FLOAT NOT NULL,
            mrr FLOAT NOT NULL,
            hit_rate_at_k FLOAT NOT NULL,
            avg_latency_ms FLOAT NOT NULL,
            trace_file_path VARCHAR(512),
            created_at DATETIME NOT NULL
        );
        CREATE TABLE experiment_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_id VARCHAR(64) NOT NULL,
            question_id VARCHAR(64) NOT NULL,
            question_text TEXT NOT NULL,
            relevant_chunk_ids JSON NOT NULL,
            retrieved_chunks JSON NOT NULL,
            status VARCHAR(32) NOT NULL,
            precision_at_k FLOAT,
            recall_at_k FLOAT,
            reciprocal_rank FLOAT,
            hit_at_k FLOAT,
            latency_ms FLOAT NOT NULL
        );
        """
    )
    now_iso = "2026-12-12 10:00:00"
    conn.execute(
        "INSERT INTO datasets (id, dataset_name, description, created_at) VALUES (?, ?, ?, ?)",
        ("ds_legacy", "Legacy Campus Eval", "Created before Update 2", now_iso),
    )
    conn.execute(
        "INSERT INTO questions (id, dataset_id, question_text, relevant_chunk_ids, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        ("q_legacy", "ds_legacy", "Legacy question?", json.dumps(["doc_1_chunk_0000"]), now_iso),
    )
    conn.execute(
        "INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            "exp_legacy",
            "ds_legacy",
            "Legacy Campus Eval",
            "vector",
            "sentence-transformers/all-MiniLM-L6-v2",
            500,
            50,
            3,
            None,
            None,
            None,
            0,
            None,
            1,
            1,
            0,
            0.3333,
            1.0,
            1.0,
            1.0,
            12.5,
            None,
            now_iso,
        ),
    )
    conn.execute(
        "INSERT INTO experiment_results "
        "(experiment_id, question_id, question_text, relevant_chunk_ids, retrieved_chunks, "
        "status, precision_at_k, recall_at_k, reciprocal_rank, hit_at_k, latency_ms) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "exp_legacy",
            "q_legacy",
            "Legacy question?",
            json.dumps(["doc_1_chunk_0000"]),
            json.dumps(
                [
                    {
                        "chunk_id": "doc_1_chunk_0000",
                        "document_id": "doc_1",
                        "document_name": "legacy.txt",
                        "chunk_index": 0,
                        "page_number": None,
                        "text": "Legacy chunk text",
                        "rank": 1,
                        "score": 0.9,
                        "score_type": "cosine_similarity",
                    }
                ]
            ),
            "evaluated",
            0.3333,
            1.0,
            1.0,
            1.0,
            12.5,
        ),
    )
    conn.commit()
    conn.close()

    legacy_engine = create_engine(
        f"sqlite:///{legacy_db_path}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=legacy_engine)
    ensure_schema_migrations(legacy_engine)
    # Second run must be safely idempotent
    ensure_schema_migrations(legacy_engine)

    LegacySessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=legacy_engine)

    def _override_legacy_db() -> Generator[Session, None, None]:
        db = LegacySessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_legacy_db
    try:
        with TestClient(app) as client:
            ds_resp = client.get("/datasets/ds_legacy")
            assert ds_resp.status_code == 200
            ds_json = ds_resp.json()
            assert ds_json["dataset_name"] == "Legacy Campus Eval"
            assert ds_json["document_collection_id"] is None
            q_json = ds_json["questions"][0]
            assert q_json["question_id"] == "q_legacy"
            assert q_json["expected_answer"] is None
            assert q_json["answerability"] == "answerable"
            assert q_json["failure_category"] == "none"
            assert q_json["question_type"] is None

            exp_resp = client.get("/experiments/exp_legacy")
            assert exp_resp.status_code == 200
            exp_json = exp_resp.json()
            assert exp_json["rrf_constant"] is None
            assert exp_json["avg_precision_at_k"] == pytest.approx(0.3333)
            q_res = exp_json["question_results"][0]
            assert q_res["expected_answer"] is None
            assert q_res["generated_answer"] is None
            assert q_res["answer_correctness"] is None
            assert q_res["abstention_result"] is None
    finally:
        app.dependency_overrides.clear()
        legacy_engine.dispose()


def test_phase8_upload_errors_traversal_404_and_disk_cleanup(api_client: TestClient) -> None:
    """Reject corrupt/blank/non-UTF-8 files, sanitize traversal names, return 404s, clean disk."""
    # Whitespace-only TXT, non-UTF-8 TXT, blank PDF, corrupt PDF -> 400
    assert (
        api_client.post(
            "/documents/upload",
            files={"file": ("blank.txt", b"   \n\t ", "text/plain")},
        ).status_code
        == 400
    )
    assert (
        api_client.post(
            "/documents/upload",
            files={"file": ("bad_utf8.txt", b"\xff\xfe\x00\x00", "text/plain")},
        ).status_code
        == 400
    )
    blank_pdf = pymupdf.open()
    blank_pdf.new_page()
    blank_pdf_bytes = blank_pdf.tobytes()
    blank_pdf.close()
    assert (
        api_client.post(
            "/documents/upload",
            files={"file": ("scan.pdf", blank_pdf_bytes, "application/pdf")},
        ).status_code
        == 400
    )
    assert (
        api_client.post(
            "/documents/upload",
            files={"file": ("broken.pdf", b"%PDF-broken", "application/pdf")},
        ).status_code
        == 400
    )

    # Path traversal filenames are sanitized safely inside upload_directory
    upload_dir = Path(app.dependency_overrides[get_settings]().upload_directory)
    traversal_resp = api_client.post(
        "/documents/upload",
        files={
            "file": (
                r"..\..\evil_folder\safe_policy.txt",
                b"Hostel quiet hours start at 10:30 PM.",
                "text/plain",
            )
        },
    )
    assert traversal_resp.status_code == 201
    doc_id = traversal_resp.json()["document_id"]
    assert traversal_resp.json()["document_name"] == "safe_policy.txt"
    stored_files = list(upload_dir.glob(f"{doc_id}_*"))
    assert len(stored_files) == 1

    # Deleting removes stored file from disk as well as DB/vectors/BM25
    assert api_client.delete(f"/documents/{doc_id}").status_code == 200
    assert not stored_files[0].exists()

    # 404 responses for missing documents, datasets, questions, and experiments
    assert api_client.get("/documents/doc_missing").status_code == 404
    assert api_client.get("/documents/doc_missing/chunks").status_code == 404
    assert api_client.delete("/documents/doc_missing").status_code == 404
    assert api_client.get("/datasets/ds_missing").status_code == 404
    assert (
        api_client.post(
            "/datasets/ds_missing/questions",
            json={"question_text": "Q?", "relevant_chunk_ids": [], "answerability": "unanswerable"},
        ).status_code
        == 404
    )
    assert api_client.get("/experiments/exp_missing").status_code == 404
    assert (
        api_client.post(
            "/experiments/run",
            json={"dataset_id": "ds_missing", "retrieval_strategy": "vector"},
        ).status_code
        == 404
    )


def test_phase8_503_model_and_database_error_handling(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Model/store failures and SQLAlchemyError must return structured 503 JSON responses."""
    from sqlalchemy.exc import OperationalError

    from backend.app.services.embedding_service import EmbeddingError
    from backend.app.services.reranking_service import RerankingError
    from backend.app.services.vector_store import VectorStoreError

    # Upload one valid doc first
    up = api_client.post(
        "/documents/upload",
        files={"file": ("rules.txt", b"Placement eligibility requires 7.0 CGPA.", "text/plain")},
    )
    assert up.status_code == 201

    # 1. EmbeddingError -> 503
    embedder = app.dependency_overrides[get_embedding_service]()
    monkeypatch.setattr(
        embedder,
        "embed_query",
        lambda _q: (_ for _ in ()).throw(EmbeddingError("embedder down")),
    )
    emb_err_resp = api_client.post(
        "/retrieval/search",
        json={"query": "placement", "strategy": "vector"},
    )
    assert emb_err_resp.status_code == 503
    assert "embedder down" in emb_err_resp.json()["detail"]

    # 2. VectorStoreError -> 503
    monkeypatch.undo()
    store = app.dependency_overrides[get_vector_store]()
    monkeypatch.setattr(
        store,
        "search",
        lambda **_kw: (_ for _ in ()).throw(VectorStoreError("chroma down")),
    )
    vec_err_resp = api_client.post(
        "/retrieval/vector",
        json={"query": "placement", "top_k": 2},
    )
    assert vec_err_resp.status_code == 503
    assert "chroma down" in vec_err_resp.json()["detail"]

    # 3. RerankingError -> 503
    monkeypatch.undo()
    reranker = app.dependency_overrides[get_reranking_service]()
    monkeypatch.setattr(
        reranker,
        "rerank",
        lambda **_kw: (_ for _ in ()).throw(RerankingError("reranker down")),
    )
    rr_err_resp = api_client.post(
        "/retrieval/rerank",
        json={"query": "placement", "strategy": "bm25", "rerank": True},
    )
    assert rr_err_resp.status_code == 503
    assert "reranker down" in rr_err_resp.json()["detail"]

    # 4. SQLAlchemyError -> 503 database_error
    monkeypatch.undo()
    from backend.app.services import document_service

    monkeypatch.setattr(
        document_service,
        "list_documents",
        lambda _db: (_ for _ in ()).throw(OperationalError("SELECT 1", {}, Exception("locked"))),
    )
    db_err_resp = api_client.get("/documents")
    assert db_err_resp.status_code == 503
    assert db_err_resp.json()["error"] == "database_error"


def test_phase8_experiment_error_cases_and_restart_persistence(tmp_path: Path) -> None:
    """Experiments reject empty corpus/unlabeled datasets and remain inspectable after restart."""
    db_path = tmp_path / "persist.db"
    upload_dir = tmp_path / "uploads"
    datasets_dir = tmp_path / "datasets"
    experiments_dir = tmp_path / "experiments"
    chroma_dir = tmp_path / "chroma"

    test_settings = Settings(
        database_url=f"sqlite:///{db_path}",
        upload_directory=str(upload_dir),
        datasets_directory=str(datasets_dir),
        experiments_directory=str(experiments_dir),
        vector_database_path=str(chroma_dir),
        chroma_collection_name="persist_test",
    )
    test_settings.ensure_directories()

    fake_embedder = EmbeddingService(model_name="persist-embedder", model=_KeywordEmbeddingModel())
    fake_reranker = RerankingService(model_name="persist-reranker", model=_KeywordRerankerModel())

    def _make_client() -> tuple[TestClient, object]:
        engine = create_engine(
            test_settings.database_url,
            connect_args={"check_same_thread": False},
        )
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        Base.metadata.create_all(bind=engine)
        store = VectorStore(
            persist_directory=chroma_dir,
            collection_name=test_settings.chroma_collection_name,
        )
        bm25 = BM25Service()

        def _db() -> Generator[Session, None, None]:
            session = SessionLocal()
            try:
                yield session
            finally:
                session.close()

        app.dependency_overrides[get_db] = _db
        app.dependency_overrides[get_settings] = lambda: test_settings
        app.dependency_overrides[get_embedding_service] = lambda: fake_embedder
        app.dependency_overrides[get_vector_store] = lambda: store
        app.dependency_overrides[get_bm25_service] = lambda: bm25
        app.dependency_overrides[get_reranking_service] = lambda: fake_reranker
        return TestClient(app), engine

    # Session 1: Create unanswerable-only dataset, reject empty corpus/unlabeled, then run valid exp
    client1, engine1 = _make_client()
    try:
        with client1:
            ds_id = client1.post("/datasets", json={"dataset_name": "Restart DS"}).json()[
                "dataset_id"
            ]
            client1.post(
                f"/datasets/{ds_id}/questions",
                json={
                    "question_text": "Unanswerable only?",
                    "relevant_chunk_ids": [],
                    "answerability": "unanswerable",
                },
            )
            # Empty corpus -> 400
            assert (
                client1.post(
                    "/experiments/run",
                    json={"dataset_id": ds_id, "retrieval_strategy": "vector"},
                ).status_code
                == 400
            )

            up = client1.post(
                "/documents/upload",
                files={"file": ("policy.txt", b"Placement requires 7.0 CGPA.", "text/plain")},
            )
            cid = client1.get(f"/documents/{up.json()['document_id']}/chunks").json()["chunks"][0][
                "chunk_id"
            ]

            # Unlabeled-only dataset -> 400
            assert (
                client1.post(
                    "/experiments/run",
                    json={"dataset_id": ds_id, "retrieval_strategy": "vector"},
                ).status_code
                == 400
            )

            # Add labeled question and run RRF experiment
            client1.post(
                f"/datasets/{ds_id}/questions",
                json={"question_text": "What CGPA?", "relevant_chunk_ids": [cid]},
            )
            exp_resp = client1.post(
                "/experiments/run",
                json={
                    "dataset_id": ds_id,
                    "retrieval_strategy": " RRF ",
                    "top_k": 2,
                    "rrf_constant": 50,
                },
            )
            assert exp_resp.status_code == 201
            exp_id = exp_resp.json()["experiment_id"]
    finally:
        app.dependency_overrides.clear()
        engine1.dispose()  # type: ignore[attr-defined]

    # Session 2 (simulated restart): Experiment & traces must remain inspectable
    client2, engine2 = _make_client()
    try:
        with client2:
            listed = client2.get("/experiments")
            assert listed.status_code == 200
            assert listed.json()["total"] == 1
            detail = client2.get(f"/experiments/{exp_id}")
            assert detail.status_code == 200
            assert detail.json()["rrf_constant"] == 50
            assert len(detail.json()["question_results"]) == 2
    finally:
        app.dependency_overrides.clear()
        engine2.dispose()  # type: ignore[attr-defined]


