"""API tests for Phase 9 ``POST /agentic/inspect`` and Mode A non-regression."""

import json
from collections.abc import Generator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.api.dependencies import (
    get_bm25_service,
    get_embedding_service,
    get_evidence_inspector,
    get_failure_diagnoser,
    get_reranking_service,
    get_vector_store,
)
from backend.app.config import Settings, get_settings
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.services.bm25_service import BM25Service
from backend.app.services.embedding_service import EmbeddingError, EmbeddingService
from backend.app.services.evidence_inspector import EvidenceInspector
from backend.app.services.failure_diagnoser import FailureDiagnoser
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
    """Deterministic CrossEncoder stand-in for API tests."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [
            4.0 if ("cgpa" in p.lower() or "attendance" in p.lower()) else -3.0
            for _q, p in pairs
        ]


@pytest.fixture()
def agentic_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Isolated TestClient with temp SQLite, ChromaDB, and deterministic models."""
    test_settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'agentic_test.db'}",
        upload_directory=str(tmp_path / "uploads"),
        datasets_directory=str(tmp_path / "datasets"),
        experiments_directory=str(tmp_path / "experiments"),
        vector_database_path=str(tmp_path / "chroma"),
        chroma_collection_name="test_agentic_collection",
        chunk_size=200,
        chunk_overlap=20,
        default_top_k=3,
    )
    test_settings.ensure_directories()

    engine = create_engine(
        test_settings.database_url,
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    embedder = EmbeddingService(model_name="test-embedder", model=_KeywordEmbeddingModel())
    vector_store = VectorStore(
        persist_directory=tmp_path / "chroma",
        collection_name=test_settings.chroma_collection_name,
    )
    reranker = RerankingService(
        model_name="test-reranker",
        model=_KeywordRerankerModel(),
        default_top_k=test_settings.final_top_k,
        max_candidates=test_settings.rerank_candidates,
    )
    bm25 = BM25Service()

    def _override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_embedding_service] = lambda: embedder
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_bm25_service] = lambda: bm25
    app.dependency_overrides[get_reranking_service] = lambda: reranker

    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def _upload_sample_doc(client: TestClient) -> None:
    content = (
        b"Placement eligibility requires a minimum cumulative CGPA of 7.0 "
        b"with zero active backlogs and 85 percent workshop attendance."
    )
    resp = client.post(
        "/documents/upload",
        files={"file": ("placement.txt", content, "text/plain")},
    )
    assert resp.status_code == 201


def test_agentic_inspect_empty_index_returns_insufficient(agentic_client: TestClient) -> None:
    """POST /agentic/inspect on an empty corpus should return is_sufficient=False."""
    resp = agentic_client.post(
        "/agentic/inspect",
        json={"query": "What is the minimum CGPA?", "top_k": 5},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["retrieved_chunks"] == []
    assert data["inspection_result"]["is_sufficient"] is False
    assert data["inspection_result"]["relevance_score"] == 0.0


def test_agentic_inspect_minimal_payload_and_strategies(agentic_client: TestClient) -> None:
    """POST /agentic/inspect should support minimal input and optional strategy/rerank."""
    _upload_sample_doc(agentic_client)

    resp = agentic_client.post(
        "/agentic/inspect",
        json={"query": "What minimum CGPA and workshop attendance are required?", "top_k": 5},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["strategy"] == "hybrid"
    assert body["inspection_result"]["is_sufficient"] is True
    assert body["inspection_result"]["inspection_method"] == "heuristic"
    assert len(body["retrieved_chunks"]) == 1
    assert body["inspection_result"]["supporting_chunk_ids"] == [
        body["retrieved_chunks"][0]["chunk_id"]
    ]

    # Test RRF + rerank option
    rrf_resp = agentic_client.post(
        "/agentic/inspect",
        json={
            "query": "What minimum CGPA is required?",
            "top_k": 3,
            "strategy": "rrf",
            "rerank": True,
        },
    )
    assert rrf_resp.status_code == 200
    assert rrf_resp.json()["reranked"] is True
    assert rrf_resp.json()["inspection_result"]["is_sufficient"] is True


def test_agentic_inspect_with_mocked_llm_and_fallback(agentic_client: TestClient) -> None:
    """POST /agentic/inspect should support llm/combined override and fall back cleanly."""
    _upload_sample_doc(agentic_client)

    def _ok_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "is_sufficient": True,
                            "relevance_score": 0.9,
                            "coverage_score": 0.9,
                            "completeness_score": 0.9,
                            "missing_aspects": [],
                            "supporting_chunk_ids": [],
                            "has_contradictions": False,
                            "contradiction_notes": [],
                            "explanation": "Verified via Ollama.",
                        }
                    )
                }
            },
        )

    app.dependency_overrides[get_evidence_inspector] = lambda: EvidenceInspector(
        inspection_mode="combined",
        http_client=httpx.Client(transport=httpx.MockTransport(_ok_handler)),
    )
    combined_resp = agentic_client.post(
        "/agentic/inspect",
        json={"query": "What minimum CGPA is required?", "top_k": 5},
    )
    assert combined_resp.status_code == 200
    assert combined_resp.json()["inspection_result"]["inspection_method"] == "combined"

    # Now simulate Ollama outage -> fallback to heuristic
    app.dependency_overrides[get_evidence_inspector] = lambda: EvidenceInspector(
        inspection_mode="llm",
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _r: (_ for _ in ()).throw(httpx.ConnectError("down"))
            )
        ),
    )
    fb_resp = agentic_client.post(
        "/agentic/inspect",
        json={"query": "What minimum CGPA is required?", "top_k": 5},
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json()["inspection_result"]["inspection_method"] == "heuristic"
    assert fb_resp.json()["inspection_result"]["fallback_used"] is True


def test_agentic_inspect_validation_and_service_errors(agentic_client: TestClient) -> None:
    """Invalid requests return 400/422 and retrieval failures return 503."""
    assert agentic_client.post("/agentic/inspect", json={"query": "   "}).status_code == 422
    assert (
        agentic_client.post("/agentic/inspect", json={"query": "hi", "top_k": 0}).status_code
        == 422
    )
    assert (
        agentic_client.post(
            "/agentic/inspect", json={"query": "hi", "inspection_mode": "invalid"}
        ).status_code
        == 422
    )
    assert (
        agentic_client.post(
            "/agentic/inspect",
            json={"query": "hi", "dense_weight": 0.0, "bm25_weight": 0.0},
        ).status_code
        == 422
    )
    assert (
        agentic_client.post(
            "/agentic/inspect", json={"query": "hi", "strategy": "unknown_strat"}
        ).status_code
        == 400
    )

    class _FailingEmbedder:
        def embed_query(self, _q: str) -> list[float]:
            raise EmbeddingError("embedder down")

    app.dependency_overrides[get_embedding_service] = lambda: _FailingEmbedder()
    err_resp = agentic_client.post(
        "/agentic/inspect",
        json={"query": "What is CGPA?", "strategy": "vector"},
    )
    assert err_resp.status_code == 503


def test_standard_rag_endpoints_remain_unaffected(agentic_client: TestClient) -> None:
    """Mode A (/retrieval/search and /generation/answer) must continue working unchanged."""
    _upload_sample_doc(agentic_client)

    search_resp = agentic_client.post(
        "/retrieval/search",
        json={"query": "What is the minimum CGPA?", "strategy": "hybrid", "top_k": 3},
    )
    assert search_resp.status_code == 200
    assert len(search_resp.json()["results"]) == 1

    gen_resp = agentic_client.post(
        "/generation/answer",
        json={"query": "What is the minimum CGPA?", "top_k": 3, "use_extractive_fallback": True},
    )
    assert gen_resp.status_code == 200
    assert "answer" in gen_resp.json()


def test_agentic_diagnose_empty_index_returns_potentially_unavailable(
    agentic_client: TestClient,
) -> None:
    """POST /agentic/diagnose on an empty corpus diagnoses potentially_unavailable."""
    resp = agentic_client.post(
        "/agentic/diagnose",
        json={"query": "What is the campus swimming pool timing?", "top_k": 5},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["original_chunk_ids"] == []
    assert body["retrieved_chunks"] == []
    assert body["inspection_result"]["is_sufficient"] is False
    assert body["primary_failure"] == "potentially_unavailable"
    assert "broader_retrieval" in body["recommended_actions"]
    assert body["diagnosis_method"] == "rule_based"


def test_agentic_diagnose_multipart_and_cross_strategy_probes(
    agentic_client: TestClient,
) -> None:
    """POST /agentic/diagnose diagnoses multi_part_question and preserves original_chunk_ids."""
    _upload_sample_doc(agentic_client)

    resp = agentic_client.post(
        "/agentic/diagnose",
        json={
            "query": "What minimum CGPA is required and what is the hostel curfew?",
            "top_k": 5,
            "strategy": "hybrid",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["primary_failure"] == "multi_part_question"
    assert "query_decomposition" in body["recommended_actions"]
    assert body["original_chunk_ids"] == [c["chunk_id"] for c in body["retrieved_chunks"]]
    assert body["diagnostic_signals"]["cross_strategy_probed"] is True


def test_agentic_diagnose_with_mocked_llm_and_fallback(agentic_client: TestClient) -> None:
    """POST /agentic/diagnose supports combined LLM mode and falls back on Ollama outage."""
    _upload_sample_doc(agentic_client)

    def _ok_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "primary_failure": "keyword_mismatch",
                            "secondary_failures": [],
                            "recommended_actions": ["query_rewriting"],
                            "referenced_chunk_ids": [],
                            "explanation": "Vocabulary differs from indexed text.",
                        }
                    )
                }
            },
        )

    app.dependency_overrides[get_failure_diagnoser] = lambda: FailureDiagnoser(
        diagnosis_mode="combined",
        diagnosis_policy="llm_first",
        http_client=httpx.Client(transport=httpx.MockTransport(_ok_handler)),
    )
    combined_resp = agentic_client.post(
        "/agentic/diagnose",
        json={"query": "What is the hostel curfew timing?", "top_k": 5},
    )
    assert combined_resp.status_code == 200
    assert combined_resp.json()["diagnosis_method"] == "combined"
    assert combined_resp.json()["primary_failure"] == "keyword_mismatch"

    app.dependency_overrides[get_failure_diagnoser] = lambda: FailureDiagnoser(
        diagnosis_mode="llm_assisted",
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _r: (_ for _ in ()).throw(httpx.ConnectError("down"))
            )
        ),
    )
    fb_resp = agentic_client.post(
        "/agentic/diagnose",
        json={"query": "What is the hostel curfew timing?", "top_k": 5},
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json()["diagnosis_method"] == "rule_based"
    assert fb_resp.json()["diagnostic_signals"]["fallback_used"] is True


def test_agentic_diagnose_validation_and_service_errors(agentic_client: TestClient) -> None:
    """POST /agentic/diagnose rejects invalid inputs (400/422) and surfaces 503 on failures."""
    assert agentic_client.post("/agentic/diagnose", json={"query": "   "}).status_code == 422
    assert (
        agentic_client.post("/agentic/diagnose", json={"query": "hi", "top_k": 0}).status_code
        == 422
    )
    assert (
        agentic_client.post(
            "/agentic/diagnose", json={"query": "hi", "diagnosis_mode": "invalid"}
        ).status_code
        == 422
    )
    assert (
        agentic_client.post(
            "/agentic/diagnose", json={"query": "hi", "diagnosis_policy": "invalid"}
        ).status_code
        == 422
    )
    assert (
        agentic_client.post(
            "/agentic/diagnose", json={"query": "hi", "strategy": "unknown_strat"}
        ).status_code
        == 400
    )

    class _FailingEmbedder:
        def embed_query(self, _q: str) -> list[float]:
            raise EmbeddingError("embedder down")

    app.dependency_overrides[get_embedding_service] = lambda: _FailingEmbedder()
    err_resp = agentic_client.post(
        "/agentic/diagnose",
        json={"query": "What is CGPA?", "strategy": "vector"},
    )
    assert err_resp.status_code == 503
