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


def test_repair_execute_endpoint_happy_paths_and_validation(
    agentic_client: TestClient,
) -> None:
    """POST /repair/execute runs validated repairs (strategy_switch, adjacent, expansion)."""
    upload = agentic_client.post(
        "/documents/upload",
        files={
            "file": (
                "campus_rules.txt",
                (
                    b"Placement eligibility requires a minimum CGPA of 7.5. "
                    b"Students must also maintain 80% attendance in labs. "
                    b"Library books can be borrowed for 14 days with a student ID."
                ),
                "text/plain",
            )
        },
    )
    assert upload.status_code == 201
    doc_id = upload.json()["document_id"]
    chunks_resp = agentic_client.get(f"/documents/{doc_id}/chunks")
    assert chunks_resp.status_code == 200
    doc_chunks = chunks_resp.json()["chunks"]
    assert len(doc_chunks) >= 1
    first_chunk_id = doc_chunks[0]["chunk_id"]

    # 1. strategy_switch -> rrf
    rrf_resp = agentic_client.post(
        "/repair/execute",
        json={
            "query": "What is the minimum CGPA and attendance?",
            "action_name": "strategy_switch",
            "strategy": "hybrid",
            "top_k": 3,
            "action_parameters": {"previous_strategy": "hybrid", "target_strategy": "rrf"},
        },
    )
    assert rrf_resp.status_code == 200
    rrf_data = rrf_resp.json()
    assert rrf_data["success"] is True
    assert rrf_data["action_name"] == "strategy_switch"
    assert rrf_data["ranking_and_score_info"]["target_strategy"] == "rrf"
    assert rrf_data["retrieved_chunks"][0]["score_type"] == "rrf"

    # 2. adjacent_chunk_retrieval via previous_chunk_ids
    adj_resp = agentic_client.post(
        "/repair/execute",
        json={
            "query": "What is the minimum CGPA?",
            "action_name": "adjacent_chunk_retrieval",
            "previous_chunk_ids": [first_chunk_id],
        },
    )
    assert adj_resp.status_code == 200
    assert adj_resp.json()["success"] is True
    assert first_chunk_id in adj_resp.json()["original_chunk_ids"]

    # 3. Invalid action_name -> 422
    bad_action = agentic_client.post(
        "/repair/execute",
        json={"query": "What is CGPA?", "action_name": "unsupported_action"},
    )
    assert bad_action.status_code == 422

    # 4. Unknown previous_chunk_ids -> 400
    bad_chunk = agentic_client.post(
        "/repair/execute",
        json={
            "query": "What is CGPA?",
            "action_name": "adjacent_chunk_retrieval",
            "previous_chunk_ids": ["non_existent_chunk_id"],
        },
    )
    assert bad_chunk.status_code == 400

    # 5. Invalid strategy_switch target -> 400
    bad_strat = agentic_client.post(
        "/repair/execute",
        json={
            "query": "What is CGPA?",
            "action_name": "strategy_switch",
            "action_parameters": {"target_strategy": "unknown_strategy"},
        },
    )
    assert bad_strat.status_code == 400

    # 6. Mode A non-regression check
    mode_a = agentic_client.post(
        "/retrieval/search",
        json={"query": "minimum CGPA", "strategy": "rrf", "top_k": 2},
    )
    assert mode_a.status_code == 200


def test_agentic_answer_and_workflow_trace_persistence(agentic_client: TestClient) -> None:
    """POST /agentic/answer persists full workflow, steps, and attempts reloadable via GET."""
    _upload_sample_doc(agentic_client)

    # 1. Happy path: sufficient initial evidence skips repair
    happy = agentic_client.post(
        "/agentic/answer",
        json={
            "query": "What minimum CGPA and workshop attendance are required?",
            "retrieval_strategy": "hybrid",
            "top_k": 3,
            "enable_reranking": False,
            "enable_repair": True,
        },
    )
    assert happy.status_code == 200
    happy_body = happy.json()
    wf_id = happy_body["workflow_id"]
    assert happy_body["workflow_status"] == "completed"
    assert happy_body["repair_attempts"] == []
    assert happy_body["inspection_result"]["is_sufficient"] is True
    assert len(happy_body["initial_evidence"]) == 1
    assert len(happy_body["accepted_evidence"]) == 1
    assert len(happy_body["citations"]) == 1
    assert happy_body["budget_summary"]["repair_attempts_used"] == 0

    # 2. Repair disabled on insufficient evidence -> honest abstention
    abstain = agentic_client.post(
        "/agentic/answer",
        json={
            "query": "What is the campus swimming pool timing?",
            "retrieval_strategy": "hybrid",
            "top_k": 3,
            "enable_repair": False,
        },
    )
    assert abstain.status_code == 200
    abstain_body = abstain.json()
    assert abstain_body["workflow_status"] == "abstained"
    assert abstain_body["abstention_reason"] is not None
    assert abstain_body["repair_attempts"] == []

    # 3. Validation errors -> 400 / 422
    assert agentic_client.post("/agentic/answer", json={"query": "  "}).status_code == 422
    assert (
        agentic_client.post(
            "/agentic/answer",
            json={"query": "What is CGPA?", "retrieval_strategy": "bad_strat"},
        ).status_code
        == 400
    )

    # 4. Reload persisted workflows & trace from SQLite
    list_resp = agentic_client.get("/agentic/workflows")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 2
    listed_ids = {item["workflow_id"] for item in list_resp.json()["workflows"]}
    assert listed_ids == {wf_id, abstain_body["workflow_id"]}

    detail_resp = agentic_client.get(f"/agentic/workflows/{wf_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["workflow_id"] == wf_id
    assert detail["workflow_status"] == "completed"
    assert detail["final_answer"] == happy_body["final_answer"]
    assert len(detail["initial_retrieval"]) == 1

    trace_resp = agentic_client.get(f"/agentic/workflows/{wf_id}/trace")
    assert trace_resp.status_code == 200
    trace = trace_resp.json()
    assert [step["step_name"] for step in trace["steps"]] == [
        "create_workflow",
        "initial_retrieval",
        "inspect_evidence",
        "generate_answer",
    ]

    assert agentic_client.get("/agentic/workflows/wf_does_not_exist").status_code == 404
    assert agentic_client.get("/agentic/workflows/wf_does_not_exist/trace").status_code == 404

    # 5. Mode A remains intact
    mode_a_gen = agentic_client.post(
        "/generation/answer",
        json={"query": "What is the minimum CGPA?", "top_k": 3, "use_extractive_fallback": True},
    )
    assert mode_a_gen.status_code == 200
    assert "answer" in mode_a_gen.json()


def test_agentic_answer_repair_path_and_trace_serialization(
    agentic_client: TestClient,
) -> None:
    """POST /agentic/answer executes repair and serializes repair_attempts in detail & trace."""
    r1 = agentic_client.post(
        "/documents/upload",
        files={
            "file": (
                "placement.txt",
                b"Placement eligibility requires a minimum cumulative CGPA of 7.5.",
                "text/plain",
            )
        },
    )
    assert r1.status_code == 201
    r2 = agentic_client.post(
        "/documents/upload",
        files={
            "file": (
                "library.txt",
                b"Library borrowing period for books is 14 days with a valid student ID.",
                "text/plain",
            )
        },
    )
    assert r2.status_code == 201

    resp = agentic_client.post(
        "/agentic/answer",
        json={
            "query": "What is the minimum CGPA and what is the library borrowing period?",
            "retrieval_strategy": "hybrid",
            "top_k": 1,
            "enable_reranking": False,
            "enable_repair": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    wf_id = body["workflow_id"]
    assert body["workflow_status"] == "completed"
    assert len(body["initial_evidence"]) == 1
    assert len(body["accepted_evidence"]) == 2
    assert len(body["repair_attempts"]) == 1
    assert body["repair_attempts"][0]["accepted"] is True
    assert body["repair_attempts"][0]["repair_plan"]["selected_action"] == "query_decomposition"
    assert body["inspection_result"]["is_sufficient"] is True

    detail_resp = agentic_client.get(f"/agentic/workflows/{wf_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert len(detail["repair_attempts"]) == 1
    assert detail["repair_attempts"][0]["accepted"] is True
    assert detail["repair_attempts"][0]["repair_plan"]["selected_action"] == "query_decomposition"

    trace_resp = agentic_client.get(f"/agentic/workflows/{wf_id}/trace")
    assert trace_resp.status_code == 200
    trace = trace_resp.json()
    assert len(trace["repair_attempts"]) == 1
    assert body["stop_reason"] == "evidence_sufficient"
    assert body["verification_results"][0]["is_preliminary"] is False
    assert body["verification_results"][0]["outcome"] == "improvement"
    assert "coverage" in body["verification_results"][0]["dimension_breakdown"]
    step_names = [s["step_name"] for s in trace["steps"]]
    assert "diagnose_failure" in step_names
    assert "plan_repair" in step_names
    assert "budget_check" in step_names
    assert "execute_repair" in step_names
    assert "verify_evidence" in step_names
    assert step_names[-1] == "generate_answer"

    # Verify full Phase 14 budget_summary contract in API response & persisted trace
    budget = body["budget_summary"]
    assert "initial_budget" in budget
    assert "consumed_budget" in budget
    assert "remaining_budget" in budget
    assert budget["repair_attempts"] == 1
    assert budget["decomposition_calls"] == 1
    assert budget["retrieval_calls"] >= 2
    assert budget["llm_calls"] >= 1
    assert budget["tokens_available"] is False
    assert budget["input_tokens"] is None
    assert budget["output_tokens"] is None
    assert budget["total_duration"] >= 0.0
    assert budget["estimated_internal_cost"] > 0.0
    assert trace["budget_summary"]["estimated_internal_cost"] == budget["estimated_internal_cost"]


def test_agentic_answer_budget_exhausted_api_response(agentic_client: TestClient) -> None:
    """Tight candidate budget stops repair via POST /agentic/answer with budget_exhausted."""
    _upload_sample_doc(agentic_client)

    tight_settings = Settings(
        max_repair_attempts=3,
        max_llm_calls=6,
        max_candidate_chunks=1,
        agentic_cross_strategy_probes=False,
    )
    prev_override = app.dependency_overrides.get(get_settings)
    app.dependency_overrides[get_settings] = lambda: tight_settings
    try:
        resp = agentic_client.post(
            "/agentic/answer",
            json={
                "query": "What is the minimum CGPA and what is the campus bus schedule?",
                "retrieval_strategy": "hybrid",
                "top_k": 1,
                "enable_repair": True,
            },
        )
    finally:
        if prev_override is not None:
            app.dependency_overrides[get_settings] = prev_override

    assert resp.status_code == 200
    body = resp.json()
    assert body["workflow_status"] == "budget_exhausted"
    assert body["stop_reason"] == "budget_exhausted"
    assert body["abstention_reason"] == "budget_exhausted"
    assert body["budget_summary"]["initial_budget"]["max_candidate_chunks"] == 1
    assert body["budget_summary"]["remaining_budget"]["candidate_chunks"] == 0
