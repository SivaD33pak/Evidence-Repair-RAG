"""Shared Streamlit UI rendering helpers for citations, chunks, caching, and errors."""

from __future__ import annotations

from typing import Any

import httpx
import streamlit as st

from frontend.components.api_client import BackendAPIError, RagApiClient, resolve_backend_url


@st.cache_resource
def _get_shared_http_client() -> httpx.Client:
    """Reuse one keep-alive httpx.Client across Streamlit reruns."""
    return httpx.Client()


def get_api_client() -> RagApiClient:
    """Return a RagApiClient backed by a shared HTTP connection pool."""
    return RagApiClient(http_client=_get_shared_http_client())


def clear_frontend_caches() -> None:
    """Clear cached GET responses after mutating backend state or manual refresh."""
    st.cache_data.clear()


@st.cache_data(ttl=10, show_spinner=False)
def cached_health_check(base_url: str) -> dict[str, Any]:
    """Cached wrapper around `GET /health`."""
    return get_api_client().health_check()


@st.cache_data(ttl=30, show_spinner=False)
def cached_list_documents(base_url: str) -> dict[str, Any]:
    """Cached wrapper around `GET /documents`."""
    return get_api_client().list_documents()


@st.cache_data(ttl=60, show_spinner=False)
def cached_get_document_chunks(base_url: str, document_id: str) -> dict[str, Any]:
    """Cached wrapper around `GET /documents/{document_id}/chunks`."""
    return get_api_client().get_document_chunks(document_id)


@st.cache_data(ttl=30, show_spinner=False)
def cached_list_datasets(base_url: str) -> dict[str, Any]:
    """Cached wrapper around `GET /datasets`."""
    return get_api_client().list_datasets()


@st.cache_data(ttl=30, show_spinner=False)
def cached_get_dataset(base_url: str, dataset_id: str) -> dict[str, Any]:
    """Cached wrapper around `GET /datasets/{dataset_id}`."""
    return get_api_client().get_dataset(dataset_id)


@st.cache_data(ttl=30, show_spinner=False)
def cached_list_experiments(base_url: str) -> dict[str, Any]:
    """Cached wrapper around `GET /experiments`."""
    return get_api_client().list_experiments()


@st.cache_data(ttl=60, show_spinner=False)
def cached_get_experiment(base_url: str, experiment_id: str) -> dict[str, Any]:
    """Cached wrapper around `GET /experiments/{experiment_id}`."""
    return get_api_client().get_experiment(experiment_id)


@st.cache_data(ttl=15, show_spinner=False)
def cached_list_workflows(base_url: str) -> dict[str, Any]:
    """Cached wrapper around `GET /agentic/workflows`."""
    return get_api_client().list_workflows()


@st.cache_data(ttl=30, show_spinner=False)
def cached_get_workflow(base_url: str, workflow_id: str) -> dict[str, Any]:
    """Cached wrapper around `GET /agentic/workflows/{workflow_id}`."""
    return get_api_client().get_workflow(workflow_id)


@st.cache_data(ttl=30, show_spinner=False)
def cached_get_workflow_trace(base_url: str, workflow_id: str) -> dict[str, Any]:
    """Cached wrapper around `GET /agentic/workflows/{workflow_id}/trace`."""
    return get_api_client().get_workflow_trace(workflow_id)


@st.cache_data(ttl=20, show_spinner=False)
def cached_list_agentic_experiments(base_url: str) -> dict[str, Any]:
    """Cached wrapper around `GET /experiments/agentic`."""
    return get_api_client().list_agentic_experiments()


@st.cache_data(ttl=30, show_spinner=False)
def cached_get_agentic_experiment(base_url: str, experiment_id: str) -> dict[str, Any]:
    """Cached wrapper around `GET /experiments/agentic/{experiment_id}`."""
    return get_api_client().get_agentic_experiment(experiment_id)


def current_backend_url() -> str:
    """Return resolved backend URL for cache keys."""
    return resolve_backend_url()


def format_optional(value: Any, *, precision: int | None = None) -> str:
    """Render None values honestly as '—', formatting floats when requested."""
    if value is None:
        return "—"
    if precision is not None and isinstance(value, (int, float)):
        return f"{float(value):.{precision}f}"
    return str(value)


def render_api_error(exc: BackendAPIError) -> None:
    """Display an actionable error banner for backend HTTP or connection failures."""
    if exc.is_connection_error:
        st.error(
            f"{exc.message}\n\n"
            "Make sure the FastAPI backend is running:\n"
            "`uvicorn backend.app.main:app --reload`"
        )
    else:
        st.error(exc.message)


def render_retrieval_passage_card(
    result: dict[str, Any],
    *,
    relevant_chunk_ids: set[str] | None = None,
    expanded: bool = False,
) -> None:
    """Render a retrieved passage with full metadata, scores, and optional relevance badge."""
    rank = result.get("rank", "?")
    doc_name = result.get("document_name", "unknown")
    page_num = result.get("page_number")
    page_label = f"page {page_num}" if page_num is not None else "page N/A"
    chunk_id = str(result.get("chunk_id", ""))
    score = result.get("score")
    score_type = result.get("score_type", "score")
    score_str = format_optional(score, precision=4)

    prefix = ""
    if relevant_chunk_ids is not None:
        prefix = "[RELEVANT] " if chunk_id in relevant_chunk_ids else "[NOT RELEVANT] "

    rerank_tag = ""
    if result.get("reranked") and result.get("original_rank") is not None:
        orig_rank = result["original_rank"]
        delta = int(orig_rank) - int(rank)
        shift = f"+{delta}" if delta > 0 else str(delta)
        rerank_tag = f" | orig #{orig_rank} ({shift})"

    header = (
        f"{prefix}#{rank} — {doc_name} ({page_label}) | "
        f"{score_type}: {score_str}{rerank_tag}"
    )

    with st.expander(header, expanded=expanded):
        meta_cols = st.columns(4)
        meta_cols[0].caption(f"Chunk ID: `{chunk_id}`")
        meta_cols[1].caption(f"Document ID: `{result.get('document_id', '—')}`")
        meta_cols[2].caption(f"Chunk Index: `{format_optional(result.get('chunk_index'))}`")
        meta_cols[3].caption(f"Page: `{page_num if page_num is not None else 'N/A'}`")

        if result.get("reranked"):
            final_rank = result.get("final_rank") or rank
            st.caption(
                "Reranking Trace — "
                f"Initial Rank: `{format_optional(result.get('original_rank'))}` | "
                f"Final Rank: `{final_rank}` | "
                f"Initial Score ({result.get('original_score_type') or 'score'}): "
                f"`{format_optional(result.get('original_score'), precision=4)}` | "
                f"Reranker Score: `{format_optional(result.get('reranker_score'), precision=4)}`"
            )

        vector_score = (
            result.get("vector_score")
            if result.get("vector_score") is not None
            else result.get("dense_score")
        )
        has_fusion_fields = any(
            result.get(field) is not None
            for field in (
                "rrf_score",
                "weighted_hybrid_score",
                "vector_rank",
                "bm25_rank",
                "dense_score",
                "vector_score",
                "bm25_score",
            )
        )
        if has_fusion_fields:
            final_rank = result.get("final_rank") or rank
            fusion_parts = [
                f"final_rank: `{final_rank}`",
                f"vector_rank: `{format_optional(result.get('vector_rank'))}`",
                f"bm25_rank: `{format_optional(result.get('bm25_rank'))}`",
                f"vector_score: `{format_optional(vector_score, precision=4)}`",
                f"bm25_score: `{format_optional(result.get('bm25_score'), precision=4)}`",
            ]
            if result.get("rrf_score") is not None:
                fusion_parts.append(
                    f"rrf_score: `{format_optional(result.get('rrf_score'), precision=6)}`"
                )
            if result.get("weighted_hybrid_score") is not None:
                fusion_parts.append(
                    "weighted_hybrid_score: "
                    f"`{format_optional(result.get('weighted_hybrid_score'), precision=4)}`"
                )
            elif result.get("normalized_dense_score") is not None:
                fusion_parts.append(
                    f"norm (dense/bm25): "
                    f"`{format_optional(result.get('normalized_dense_score'), precision=4)}` / "
                    f"`{format_optional(result.get('normalized_bm25_score'), precision=4)}`"
                )
            st.caption("Rank & Fusion Trace — " + " | ".join(fusion_parts))

        st.text(result.get("text", ""))


def render_citations(
    sources: list[dict[str, Any]],
    retrieval_results: list[dict[str, Any]],
) -> None:
    """Display formatted source citations with expandable underlying chunk text."""
    if not sources:
        st.info("No source citations returned.")
        return

    chunks_by_id = {str(item.get("chunk_id")): item for item in retrieval_results}
    for idx, src in enumerate(sources, start=1):
        citation_text = src.get("citation_text") or (
            f"Source: {src.get('document_name', 'unknown')}, "
            f"page {src.get('page_number') if src.get('page_number') is not None else 'N/A'}, "
            f"chunk {src.get('chunk_id', '')}"
        )
        matched_chunk = chunks_by_id.get(str(src.get("chunk_id")))
        with st.expander(f"[{idx}] {citation_text}", expanded=False):
            if matched_chunk:
                st.caption(
                    f"Rank #{matched_chunk.get('rank')} | "
                    f"{matched_chunk.get('score_type')}: "
                    f"{format_optional(matched_chunk.get('score'), precision=4)}"
                )
                st.text(matched_chunk.get("text", ""))
            else:
                st.caption("Cited chunk text was not present in retrieval_results.")
