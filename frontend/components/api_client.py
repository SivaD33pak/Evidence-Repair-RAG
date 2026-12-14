"""Centralized HTTP API client for communicating with the FastAPI backend.

This module intentionally has zero imports from ``backend/`` so the Streamlit UI
remains completely decoupled from backend services and evaluation logic.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_backend_url(explicit_url: str | None = None) -> str:
    """Resolve the FastAPI base URL from argument, environment, or `.env`."""
    if explicit_url and explicit_url.strip():
        return explicit_url.strip().rstrip("/")

    load_dotenv(_PROJECT_ROOT / ".env", override=False)
    env_url = os.getenv("BACKEND_URL", DEFAULT_BACKEND_URL).strip()
    resolved = (env_url or DEFAULT_BACKEND_URL).rstrip("/")
    # On Windows, `localhost` tries IPv6 `::1` first (~2s timeout) before `127.0.0.1`.
    if os.name == "nt" and resolved.startswith("http://localhost:"):
        resolved = resolved.replace("http://localhost:", "http://127.0.0.1:", 1)
    return resolved


class BackendAPIError(Exception):
    """Raised when the FastAPI backend returns an error or cannot be reached."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        is_connection_error: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.is_connection_error = is_connection_error


def _extract_error_detail(response: httpx.Response) -> str:
    """Extract a readable error message from FastAPI JSON or text error payloads."""
    try:
        payload = response.json()
    except ValueError:
        body = response.text.strip()
        return body or f"HTTP {response.status_code} {response.reason_phrase}"

    if isinstance(payload, dict) and "detail" in payload:
        detail = payload["detail"]
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
        if isinstance(detail, list):
            parts: list[str] = []
            for item in detail:
                if isinstance(item, dict):
                    loc = ".".join(str(x) for x in item.get("loc", []) if x != "body")
                    msg = str(item.get("msg", "Validation error"))
                    parts.append(f"{loc}: {msg}" if loc else msg)
                else:
                    parts.append(str(item))
            if parts:
                return "; ".join(parts)
        return str(detail)

    return f"HTTP {response.status_code}: {payload}"


class RagApiClient:
    """Typed HTTP wrapper around all FastAPI endpoints used by the dashboard."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 30.0,
        long_timeout: float = 135.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = resolve_backend_url(base_url)
        self.timeout = timeout
        self.long_timeout = long_timeout
        self._http_client = http_client

    def _request(
        self,
        method: str,
        path: str,
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Execute an HTTP request against the backend and return parsed JSON."""
        url = f"{self.base_url}{path}"
        effective_timeout = self.timeout if timeout is None else timeout

        try:
            if self._http_client is not None:
                response = self._http_client.request(
                    method, url, timeout=effective_timeout, **kwargs
                )
            else:
                with httpx.Client(timeout=effective_timeout) as client:
                    response = client.request(method, url, **kwargs)
        except httpx.TimeoutException as exc:
            raise BackendAPIError(
                f"Request to {url} timed out after {effective_timeout:g}s.",
                is_connection_error=True,
            ) from exc
        except httpx.RequestError as exc:
            raise BackendAPIError(
                f"Cannot reach FastAPI backend at {self.base_url}: {exc}",
                is_connection_error=True,
            ) from exc

        if response.status_code >= 400:
            detail = _extract_error_detail(response)
            raise BackendAPIError(
                f"Backend returned HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise BackendAPIError(
                f"Backend returned non-JSON response from {path}.",
                status_code=response.status_code,
            ) from exc

        if not isinstance(data, dict):
            raise BackendAPIError(
                f"Unexpected response payload type from {path}.",
                status_code=response.status_code,
            )
        return data

    # --- Health ---
    def health_check(self) -> dict[str, Any]:
        """Check backend health (`GET /health`)."""
        return self._request("GET", "/health", timeout=3.0)

    # --- Documents ---
    def list_documents(self) -> dict[str, Any]:
        """List all ingested documents (`GET /documents`)."""
        return self._request("GET", "/documents")

    def upload_document(
        self,
        filename: str,
        content: bytes,
        content_type: str | None = None,
    ) -> dict[str, Any]:
        """Upload a single document (`POST /documents/upload`)."""
        mime = content_type or "application/octet-stream"
        return self._request(
            "POST",
            "/documents/upload",
            files={"file": (filename, content, mime)},
            timeout=self.long_timeout,
        )

    def get_document_chunks(self, document_id: str) -> dict[str, Any]:
        """Fetch all extracted chunks for a document (`GET /documents/{id}/chunks`)."""
        return self._request("GET", f"/documents/{document_id}/chunks")

    def delete_document(self, document_id: str) -> dict[str, Any]:
        """Delete a document and its indexed chunks/vectors (`DELETE /documents/{id}`)."""
        return self._request("DELETE", f"/documents/{document_id}")

    # --- Retrieval & Generation ---
    def search(
        self,
        *,
        query: str,
        strategy: str = "hybrid",
        top_k: int = 5,
        rerank: bool = False,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
        rrf_constant: int | None = None,
        initial_top_k: int | None = None,
    ) -> dict[str, Any]:
        """Execute unified retrieval search (`POST /retrieval/search`)."""
        payload: dict[str, Any] = {
            "query": query,
            "strategy": strategy,
            "top_k": top_k,
            "rerank": rerank,
        }
        if strategy == "hybrid":
            if dense_weight is not None:
                payload["dense_weight"] = dense_weight
            if bm25_weight is not None:
                payload["bm25_weight"] = bm25_weight
        if strategy == "rrf" and rrf_constant is not None:
            payload["rrf_constant"] = rrf_constant
        if initial_top_k is not None:
            payload["initial_top_k"] = initial_top_k
        return self._request("POST", "/retrieval/search", json=payload)

    def generate_answer(
        self,
        *,
        query: str,
        strategy: str = "hybrid",
        top_k: int = 5,
        rerank: bool = False,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
        rrf_constant: int | None = None,
        initial_top_k: int | None = None,
        use_extractive_fallback: bool = True,
    ) -> dict[str, Any]:
        """Retrieve context and generate an answer (`POST /generation/answer`)."""
        payload: dict[str, Any] = {
            "query": query,
            "strategy": strategy,
            "top_k": top_k,
            "rerank": rerank,
            "use_extractive_fallback": use_extractive_fallback,
        }
        if strategy == "hybrid":
            if dense_weight is not None:
                payload["dense_weight"] = dense_weight
            if bm25_weight is not None:
                payload["bm25_weight"] = bm25_weight
        if strategy == "rrf" and rrf_constant is not None:
            payload["rrf_constant"] = rrf_constant
        if initial_top_k is not None:
            payload["initial_top_k"] = initial_top_k
        return self._request(
            "POST",
            "/generation/answer",
            json=payload,
            timeout=self.long_timeout,
        )

    # --- Datasets ---
    def list_datasets(self) -> dict[str, Any]:
        """List all evaluation datasets (`GET /datasets`)."""
        return self._request("GET", "/datasets")

    def create_dataset(
        self,
        *,
        dataset_name: str,
        description: str | None = None,
        document_collection_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a new evaluation dataset (`POST /datasets`)."""
        payload: dict[str, Any] = {"dataset_name": dataset_name}
        if description is not None and description.strip():
            payload["description"] = description.strip()
        if document_collection_id is not None and document_collection_id.strip():
            payload["document_collection_id"] = document_collection_id.strip()
        return self._request("POST", "/datasets", json=payload)

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        """Fetch dataset details and labeled questions (`GET /datasets/{id}`)."""
        return self._request("GET", f"/datasets/{dataset_id}")

    def add_question(
        self,
        *,
        dataset_id: str,
        question_text: str,
        relevant_chunk_ids: list[str],
        expected_answer: str | None = None,
        answerability: str = "answerable",
        failure_category: str = "none",
        question_type: str | None = None,
        document_collection_id: str | None = None,
    ) -> dict[str, Any]:
        """Add a labeled question to a dataset (`POST /datasets/{id}/questions`)."""
        payload: dict[str, Any] = {
            "question_text": question_text,
            "relevant_chunk_ids": relevant_chunk_ids,
            "answerability": answerability,
            "failure_category": failure_category,
        }
        if expected_answer is not None and expected_answer.strip():
            payload["expected_answer"] = expected_answer.strip()
        if question_type is not None:
            payload["question_type"] = question_type
        if document_collection_id is not None and document_collection_id.strip():
            payload["document_collection_id"] = document_collection_id.strip()
        return self._request(
            "POST",
            f"/datasets/{dataset_id}/questions",
            json=payload,
        )

    def update_question(
        self,
        dataset_id: str,
        question_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Update an existing dataset question (`PUT /datasets/{id}/questions/{qid}`)."""
        return self._request(
            "PUT",
            f"/datasets/{dataset_id}/questions/{question_id}",
            json=payload,
        )

    def delete_question(self, dataset_id: str, question_id: str) -> dict[str, Any]:
        """Delete a question from a dataset (`DELETE /datasets/{id}/questions/{qid}`)."""
        return self._request("DELETE", f"/datasets/{dataset_id}/questions/{question_id}")

    # --- Experiments ---
    def run_experiment(
        self,
        *,
        dataset_id: str,
        retrieval_strategy: str = "hybrid",
        top_k: int = 5,
        reranking_enabled: bool = False,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
        rrf_constant: int | None = None,
        initial_top_k: int | None = None,
    ) -> dict[str, Any]:
        """Run a retrieval evaluation experiment (`POST /experiments/run`)."""
        payload: dict[str, Any] = {
            "dataset_id": dataset_id,
            "retrieval_strategy": retrieval_strategy,
            "top_k": top_k,
            "reranking_enabled": reranking_enabled,
        }
        if retrieval_strategy == "hybrid":
            if dense_weight is not None:
                payload["dense_weight"] = dense_weight
            if bm25_weight is not None:
                payload["bm25_weight"] = bm25_weight
        if retrieval_strategy == "rrf" and rrf_constant is not None:
            payload["rrf_constant"] = rrf_constant
        if initial_top_k is not None:
            payload["initial_top_k"] = initial_top_k
        return self._request(
            "POST",
            "/experiments/run",
            json=payload,
            timeout=self.long_timeout,
        )

    def list_experiments(self) -> dict[str, Any]:
        """List saved evaluation experiments (`GET /experiments`)."""
        return self._request("GET", "/experiments")

    def get_experiment(self, experiment_id: str) -> dict[str, Any]:
        """Fetch full experiment config, metrics, and traces (`GET /experiments/{id}`)."""
        return self._request("GET", f"/experiments/{experiment_id}")

    # --- Agentic Workflows (Phases 9-14) ---
    def run_agentic_answer(
        self,
        *,
        query: str,
        retrieval_strategy: str = "hybrid",
        top_k: int = 5,
        enable_reranking: bool = False,
        enable_repair: bool = True,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
        rrf_constant: int | None = None,
        inspection_mode: str | None = None,
        diagnosis_mode: str | None = None,
        planner_mode: str | None = None,
        use_extractive_fallback: bool = True,
    ) -> dict[str, Any]:
        """Execute full Evidence-Repair RAG workflow (`POST /agentic/answer`)."""
        payload: dict[str, Any] = {
            "query": query,
            "retrieval_strategy": retrieval_strategy,
            "top_k": top_k,
            "enable_reranking": enable_reranking,
            "enable_repair": enable_repair,
            "use_extractive_fallback": use_extractive_fallback,
        }
        if retrieval_strategy == "hybrid":
            if dense_weight is not None:
                payload["dense_weight"] = dense_weight
            if bm25_weight is not None:
                payload["bm25_weight"] = bm25_weight
        if retrieval_strategy == "rrf" and rrf_constant is not None:
            payload["rrf_constant"] = rrf_constant
        if inspection_mode:
            payload["inspection_mode"] = inspection_mode
        if diagnosis_mode:
            payload["diagnosis_mode"] = diagnosis_mode
        if planner_mode:
            payload["planner_mode"] = planner_mode
        return self._request(
            "POST",
            "/agentic/answer",
            json=payload,
            timeout=self.long_timeout,
        )

    def list_workflows(
        self,
        *,
        limit: int = 50,
        workflow_status: str | None = None,
    ) -> dict[str, Any]:
        """List stored workflows (`GET /agentic/workflows`)."""
        params: dict[str, Any] = {"limit": limit}
        if workflow_status:
            params["workflow_status"] = workflow_status
        return self._request("GET", "/agentic/workflows", params=params)

    def get_workflow(self, workflow_id: str) -> dict[str, Any]:
        """Fetch full workflow detail (`GET /agentic/workflows/{id}`)."""
        return self._request("GET", f"/agentic/workflows/{workflow_id}")

    def get_workflow_trace(self, workflow_id: str) -> dict[str, Any]:
        """Fetch chronological workflow steps (`GET /agentic/workflows/{id}/trace`)."""
        return self._request("GET", f"/agentic/workflows/{workflow_id}/trace")

    # --- Phase 15 Agentic Experiments & Comparisons ---
    def run_agentic_experiment(
        self,
        *,
        dataset_id: str,
        system_type: str = "evidence_repair",
        split_name: str = "unspecified",
        retrieval_strategy: str = "hybrid",
        top_k: int = 3,
        reranking_enabled: bool = False,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
        rrf_constant: int | None = None,
        use_extractive_fallback: bool = True,
        enable_llm_judge: bool = False,
    ) -> dict[str, Any]:
        """Run Fixed / Always-On / Evidence-Repair / Ablation (`POST /experiments/agentic/run`)."""
        payload: dict[str, Any] = {
            "dataset_id": dataset_id,
            "system_type": system_type,
            "split_name": split_name,
            "retrieval_strategy": retrieval_strategy,
            "top_k": top_k,
            "reranking_enabled": reranking_enabled,
            "use_extractive_fallback": use_extractive_fallback,
            "enable_llm_judge": enable_llm_judge,
        }
        if retrieval_strategy == "hybrid":
            if dense_weight is not None:
                payload["dense_weight"] = dense_weight
            if bm25_weight is not None:
                payload["bm25_weight"] = bm25_weight
        if retrieval_strategy == "rrf" and rrf_constant is not None:
            payload["rrf_constant"] = rrf_constant
        return self._request(
            "POST",
            "/experiments/agentic/run",
            json=payload,
            timeout=self.long_timeout,
        )

    def list_agentic_experiments(self) -> dict[str, Any]:
        """List saved Phase 15 experiments (`GET /experiments/agentic`)."""
        return self._request("GET", "/experiments/agentic")

    def get_agentic_experiment(self, experiment_id: str) -> dict[str, Any]:
        """Fetch full Phase 15 experiment (`GET /experiments/agentic/{id}`)."""
        return self._request("GET", f"/experiments/agentic/{experiment_id}")

    def compare_agentic_experiments(
        self,
        experiment_ids: list[str],
        *,
        baseline_id: str | None = None,
    ) -> dict[str, Any]:
        """Run paired comparisons (`GET /experiments/agentic/compare`)."""
        params: list[tuple[str, str]] = [("ids", eid) for eid in experiment_ids]
        if baseline_id:
            params.append(("baseline_id", baseline_id))
        return self._request("GET", "/experiments/agentic/compare", params=params)

    def submit_agentic_human_grades(
        self,
        experiment_id: str,
        *,
        reviewer: str,
        grades: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Submit human grading annotations (`POST /experiments/agentic/{id}/grades`)."""
        return self._request(
            "POST",
            f"/experiments/agentic/{experiment_id}/grades",
            json={"reviewer": reviewer, "grades": grades},
        )
