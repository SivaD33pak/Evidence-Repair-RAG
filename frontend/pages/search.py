"""Page 2 — Search: retrieval strategies, reranking, and grounded RAG answers."""

from __future__ import annotations

from typing import Any

import streamlit as st

from frontend.components.api_client import BackendAPIError
from frontend.components.charts import build_rerank_shift_chart
from frontend.components.ui_helpers import (
    format_optional,
    get_api_client,
    render_api_error,
    render_citations,
    render_retrieval_passage_card,
)


def _render_generation_section(gen_data: dict[str, Any]) -> None:
    """Render generated answer, Ollama fallback warnings, and source citations."""
    st.subheader("Generated Answer")

    gen_model = gen_data.get("generation_model", "unknown")
    fallback_used = bool(gen_data.get("fallback_used"))
    notice = gen_data.get("notice")
    error_message = gen_data.get("error_message")

    if fallback_used or gen_model == "unavailable":
        warning_lines = [f"Model status: `{gen_model}`"]
        if notice:
            warning_lines.append(notice)
        if error_message:
            warning_lines.append(f"Details: `{error_message}`")
        st.warning("\n\n".join(warning_lines))
    else:
        st.caption(f"Generation model: `{gen_model}`")

    answer_text = gen_data.get("answer", "")
    if answer_text:
        st.markdown(answer_text)
    else:
        st.info("No answer text was returned.")

    st.markdown("**Source Citations**")
    render_citations(
        sources=gen_data.get("sources", []),
        retrieval_results=gen_data.get("retrieval_results", []),
    )


def render() -> None:
    """Render the Search & Grounded Answer page."""
    st.title("Search & Answer")
    st.caption(
        "Retrieve passages using vector, BM25, weighted hybrid, or RRF hybrid search, "
        "optionally rerank with a cross-encoder, and generate cited answers."
    )

    client = get_api_client()

    query = st.text_input(
        "Question",
        placeholder="e.g., What is the minimum CGPA required for Tier-1 placement?",
        key="search_query",
    )

    strategy_labels = {
        "hybrid": "Weighted Hybrid (hybrid)",
        "rrf": "RRF Hybrid (rrf)",
        "vector": "Vector (vector)",
        "bm25": "BM25 (bm25)",
    }
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        strategy = st.selectbox(
            "Retrieval Strategy",
            options=["hybrid", "rrf", "vector", "bm25"],
            format_func=lambda item: strategy_labels.get(item, item),
            index=0,
        )
    with col2:
        top_k = int(st.number_input("top_k", min_value=1, max_value=50, value=5, step=1))
    with col3:
        rerank = st.checkbox("Cross-Encoder Reranking", value=False)

    dense_weight: float | None = None
    bm25_weight: float | None = None
    rrf_constant: int | None = None
    if strategy == "hybrid":
        w_col1, w_col2 = st.columns(2)
        with w_col1:
            dense_weight = float(
                st.number_input(
                    "dense_weight",
                    min_value=0.0,
                    max_value=10.0,
                    value=0.5,
                    step=0.1,
                )
            )
        with w_col2:
            bm25_weight = float(
                st.number_input(
                    "bm25_weight",
                    min_value=0.0,
                    max_value=10.0,
                    value=0.5,
                    step=0.1,
                )
            )
    elif strategy == "rrf":
        rrf_constant = int(
            st.number_input(
                "rrf_constant",
                min_value=0,
                max_value=1000,
                value=60,
                step=1,
            )
        )

    with st.expander("Advanced Options", expanded=False):
        override_initial = st.checkbox("Override initial_top_k candidate pool", value=False)
        initial_top_k: int | None = None
        if override_initial:
            initial_top_k = int(
                st.number_input(
                    "initial_top_k",
                    min_value=1,
                    max_value=200,
                    value=max(20, top_k),
                    step=1,
                )
            )
        use_extractive_fallback = st.checkbox(
            "Use extractive fallback if Ollama is unavailable",
            value=True,
        )

    btn_col1, btn_col2 = st.columns(2)
    run_search = btn_col1.button("Search Passages", use_container_width=True)
    run_generate = btn_col2.button(
        "Search & Generate Answer",
        type="primary",
        use_container_width=True,
    )

    if run_search:
        try:
            search_resp = client.search(
                query=query,
                strategy=strategy,
                top_k=top_k,
                rerank=rerank,
                dense_weight=dense_weight,
                bm25_weight=bm25_weight,
                rrf_constant=rrf_constant,
                initial_top_k=initial_top_k,
            )
            st.session_state["search_last_retrieval"] = search_resp
            st.session_state.pop("search_last_generation", None)
        except BackendAPIError as exc:
            render_api_error(exc)

    if run_generate:
        try:
            gen_resp = client.generate_answer(
                query=query,
                strategy=strategy,
                top_k=top_k,
                rerank=rerank,
                dense_weight=dense_weight,
                bm25_weight=bm25_weight,
                rrf_constant=rrf_constant,
                initial_top_k=initial_top_k,
                use_extractive_fallback=use_extractive_fallback,
            )
            st.session_state["search_last_generation"] = gen_resp
            st.session_state["search_last_retrieval"] = {
                "query": gen_resp.get("query"),
                "strategy": strategy,
                "top_k": top_k,
                "dense_weight": dense_weight if strategy == "hybrid" else None,
                "bm25_weight": bm25_weight if strategy == "hybrid" else None,
                "rrf_constant": rrf_constant if strategy == "rrf" else None,
                "reranked": gen_resp.get("reranked", False),
                "reranker_model": gen_resp.get("reranker_model"),
                "results": gen_resp.get("retrieval_results", []),
            }
        except BackendAPIError as exc:
            render_api_error(exc)

    gen_data = st.session_state.get("search_last_generation")
    if gen_data:
        st.divider()
        _render_generation_section(gen_data)

    retrieval_data = st.session_state.get("search_last_retrieval")
    if retrieval_data:
        st.divider()
        st.subheader("Retrieved Passages")
        results = retrieval_data.get("results", [])

        meta_parts = [
            f"Strategy: `{retrieval_data.get('strategy')}`",
            f"top_k: `{retrieval_data.get('top_k')}`",
            f"Reranked: `{retrieval_data.get('reranked')}`",
        ]
        if retrieval_data.get("reranker_model"):
            meta_parts.append(f"Reranker: `{retrieval_data['reranker_model']}`")
        if retrieval_data.get("strategy") == "hybrid":
            meta_parts.append(
                f"Weights (dense/bm25): "
                f"`{format_optional(retrieval_data.get('dense_weight'))}` / "
                f"`{format_optional(retrieval_data.get('bm25_weight'))}`"
            )
        if retrieval_data.get("strategy") == "rrf":
            meta_parts.append(
                f"rrf_constant: `{format_optional(retrieval_data.get('rrf_constant'))}`"
            )
        st.caption(" | ".join(meta_parts))

        if not results:
            st.info("No matching passages were retrieved.")
            return

        rerank_chart = build_rerank_shift_chart(results)
        if rerank_chart is not None:
            st.markdown("**Initial Rank vs. Reranked Rank**")
            st.altair_chart(rerank_chart, use_container_width=True)

        for item in results:
            render_retrieval_passage_card(item, expanded=(item.get("rank") == 1))


render()
