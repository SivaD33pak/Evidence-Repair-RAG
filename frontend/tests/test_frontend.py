"""Automated tests for the Phase 7 Streamlit dashboard and HTTP API client."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from frontend.components.api_client import BackendAPIError, RagApiClient, resolve_backend_url
from frontend.components.charts import (
    build_latency_comparison_chart,
    build_metric_comparison_chart,
    build_rank_vs_relevance_chart,
    build_rerank_shift_chart,
)

FRONTEND_DIR = Path(__file__).resolve().parents[1]


def test_frontend_has_zero_backend_imports() -> None:
    """Verify no module inside frontend/ imports directly from backend.*."""
    violations: list[str] = []
    for py_file in FRONTEND_DIR.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "backend" or alias.name.startswith("backend."):
                        violations.append(f"{py_file}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "backend" or mod.startswith("backend."):
                    violations.append(f"{py_file}: from {mod} import ...")

    assert violations == []


def test_resolve_backend_url_prefers_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """BACKEND_URL environment variable must override default localhost URL."""
    monkeypatch.setenv("BACKEND_URL", "http://backend:8000/")
    assert resolve_backend_url() == "http://backend:8000"


def test_api_client_parses_fastapi_errors_and_payloads() -> None:
    """RagApiClient must surface HTTP 400/422 details and connection errors clearly."""

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/retrieval/search":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("strategy") == "hybrid" and body.get("dense_weight") == 0.0:
                return httpx.Response(
                    422,
                    json={
                        "error": "validation_error",
                        "detail": [
                            {"loc": ["body"], "msg": "Value error, weights must not both be zero."}
                        ],
                    },
                )
            return httpx.Response(200, json={"query": body["query"], "results": []})
        if request.url.path == "/documents/upload":
            return httpx.Response(
                400,
                json={"error": "http_error", "detail": "Unsupported file type '.csv'."},
            )
        return httpx.Response(404, json={"error": "http_error", "detail": "Not found"})

    mock_http = httpx.Client(transport=httpx.MockTransport(_handler))
    client = RagApiClient(base_url="http://testserver:8000", http_client=mock_http)

    assert client.health_check() == {"status": "healthy"}
    assert client.search(query="test", strategy="vector", top_k=3)["results"] == []

    with pytest.raises(BackendAPIError) as bad_weights_exc:
        client.search(
            query="test",
            strategy="hybrid",
            dense_weight=0.0,
            bm25_weight=0.0,
        )
    assert bad_weights_exc.value.status_code == 422
    assert "weights must not both be zero" in bad_weights_exc.value.message

    with pytest.raises(BackendAPIError) as bad_upload_exc:
        client.upload_document("data.csv", b"a,b,c")
    assert bad_upload_exc.value.status_code == 400
    assert "Unsupported file type" in bad_upload_exc.value.message


def test_api_client_handles_connection_failure() -> None:
    """Connection failures must raise BackendAPIError with is_connection_error=True."""

    def _fail(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    mock_http = httpx.Client(transport=httpx.MockTransport(_fail))
    client = RagApiClient(base_url="http://127.0.0.1:59999", http_client=mock_http)

    with pytest.raises(BackendAPIError) as exc_info:
        client.health_check()
    assert exc_info.value.is_connection_error is True
    assert "Cannot reach FastAPI backend" in exc_info.value.message


def test_chart_builders_handle_empty_and_real_data() -> None:
    """Charts must return None on empty data and valid Altair charts on real data."""
    assert build_metric_comparison_chart([]) is None
    assert build_latency_comparison_chart([]) is None
    assert build_rerank_shift_chart([]) is None
    assert build_rank_vs_relevance_chart([], []) is None

    sample_exps = [
        {
            "experiment_id": "exp_111111",
            "retrieval_strategy": "hybrid",
            "top_k": 3,
            "reranking_enabled": True,
            "avg_precision_at_k": 0.3333,
            "avg_recall_at_k": 1.0,
            "mrr": 1.0,
            "hit_rate_at_k": 1.0,
            "avg_latency_ms": 120.5,
        }
    ]
    assert build_metric_comparison_chart(sample_exps) is not None
    assert build_latency_comparison_chart(sample_exps) is not None

    sample_chunks = [
        {
            "chunk_id": "c1",
            "document_name": "policy.txt",
            "rank": 1,
            "original_rank": 3,
            "score": 4.2,
            "score_type": "cross_encoder_logit",
            "reranked": True,
        }
    ]
    assert build_rerank_shift_chart(sample_chunks) is not None
    assert build_rank_vs_relevance_chart(sample_chunks, ["c1"]) is not None


def test_all_four_pages_render_without_exception_via_mock_client() -> None:
    """Smoke-test all 4 Streamlit pages using AppTest and a mocked RagApiClient."""

    class _FakeClient:
        base_url = "http://localhost:8000"

        def health_check(self):
            return {"status": "healthy"}

        def list_documents(self):
            return {
                "documents": [
                    {
                        "document_id": "doc_1",
                        "document_name": "demo.txt",
                        "file_type": "txt",
                        "file_size_bytes": 100,
                        "page_count": None,
                        "chunk_count": 1,
                        "ingestion_status": "completed",
                        "created_at": "2026-12-12T10:00:00Z",
                    }
                ],
                "total": 1,
            }

        def get_document_chunks(self, _doc_id: str):
            return {
                "document_id": "doc_1",
                "document_name": "demo.txt",
                "chunk_count": 1,
                "chunks": [
                    {
                        "chunk_id": "doc_1_chunk_0000",
                        "document_id": "doc_1",
                        "document_name": "demo.txt",
                        "chunk_index": 0,
                        "page_number": None,
                        "text": "Minimum CGPA is 7.0.",
                    }
                ],
            }

        def list_datasets(self):
            return {
                "datasets": [
                    {
                        "dataset_id": "ds_1",
                        "dataset_name": "Demo Eval",
                        "description": "Test",
                        "question_count": 1,
                        "created_at": "2026-12-12T10:00:00Z",
                    }
                ],
                "total": 1,
            }

        def get_dataset(self, _ds_id: str):
            return {
                "dataset_id": "ds_1",
                "dataset_name": "Demo Eval",
                "description": "Test",
                "question_count": 1,
                "created_at": "2026-12-12T10:00:00Z",
                "questions": [
                    {
                        "question_id": "q_1",
                        "dataset_id": "ds_1",
                        "question_text": "What is min CGPA?",
                        "relevant_chunk_ids": ["doc_1_chunk_0000"],
                        "created_at": "2026-12-12T10:00:00Z",
                    }
                ],
            }

        def list_experiments(self):
            return {
                "experiments": [
                    {
                        "experiment_id": "exp_1",
                        "dataset_id": "ds_1",
                        "dataset_name": "Demo Eval",
                        "retrieval_strategy": "bm25",
                        "embedding_model": None,
                        "chunk_size": 500,
                        "chunk_overlap": 50,
                        "top_k": 3,
                        "initial_top_k": None,
                        "dense_weight": None,
                        "bm25_weight": None,
                        "reranking_enabled": False,
                        "reranker_model": None,
                        "question_count": 1,
                        "labeled_question_count": 1,
                        "skipped_unlabeled_count": 0,
                        "avg_precision_at_k": 0.3333,
                        "avg_recall_at_k": 1.0,
                        "mrr": 1.0,
                        "hit_rate_at_k": 1.0,
                        "avg_latency_ms": 0.5,
                        "created_at": "2026-12-12T10:00:00Z",
                    }
                ],
                "total": 1,
            }

        def get_experiment(self, _exp_id: str):
            summary = self.list_experiments()["experiments"][0]
            return {
                **summary,
                "trace_file_path": None,
                "question_results": [
                    {
                        "question_id": "q_1",
                        "question_text": "What is min CGPA?",
                        "status": "evaluated",
                        "relevant_chunk_ids": ["doc_1_chunk_0000"],
                        "retrieved_chunk_ids": ["doc_1_chunk_0000"],
                        "retrieved_chunks": [
                            {
                                "chunk_id": "doc_1_chunk_0000",
                                "document_id": "doc_1",
                                "document_name": "demo.txt",
                                "chunk_index": 0,
                                "page_number": None,
                                "text": "Minimum CGPA is 7.0.",
                                "rank": 1,
                                "score": 2.5,
                                "score_type": "bm25",
                                "reranked": False,
                            }
                        ],
                        "precision_at_k": 0.3333,
                        "recall_at_k": 1.0,
                        "reciprocal_rank": 1.0,
                        "hit_at_k": 1.0,
                        "latency_ms": 0.5,
                    }
                ],
            }

    import streamlit as st

    fake_client = _FakeClient()
    st.cache_data.clear()
    page_files = [
        FRONTEND_DIR / "pages" / "documents.py",
        FRONTEND_DIR / "pages" / "search.py",
        FRONTEND_DIR / "pages" / "evaluation.py",
        FRONTEND_DIR / "pages" / "experiments.py",
    ]
    with patch("frontend.components.ui_helpers.RagApiClient", return_value=fake_client):
        for page_path in page_files:
            at = AppTest.from_file(str(page_path))
            at.run(timeout=15)
            assert not at.exception, f"Page {page_path.name} raised: {at.exception}"
    st.cache_data.clear()
