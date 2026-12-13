"""Page 3 — Evaluation: datasets, chunk-level relevance labeling, and experiment runs."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from frontend.components.api_client import BackendAPIError
from frontend.components.charts import build_rank_vs_relevance_chart
from frontend.components.ui_helpers import (
    cached_get_dataset,
    cached_get_document_chunks,
    cached_list_datasets,
    cached_list_documents,
    clear_frontend_caches,
    current_backend_url,
    format_optional,
    get_api_client,
    render_api_error,
    render_retrieval_passage_card,
)


def _resolve_chunk_lookup(
    base_url: str,
    chunk_ids: list[str],
    documents: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Best-effort lookup of chunk metadata/text from ingested documents via HTTP."""
    doc_ids = {doc["document_id"] for doc in documents if doc.get("document_id")}
    target_doc_ids: set[str] = set()
    for cid in chunk_ids:
        for doc_id in doc_ids:
            if cid.startswith(f"{doc_id}_"):
                target_doc_ids.add(doc_id)

    lookup: dict[str, dict[str, Any]] = {}
    for doc_id in sorted(target_doc_ids):
        try:
            payload = cached_get_document_chunks(base_url, doc_id)
            for chunk in payload.get("chunks", []):
                lookup[str(chunk["chunk_id"])] = chunk
        except BackendAPIError:
            continue
    return lookup


def _render_experiment_results(
    base_url: str,
    exp: dict[str, Any],
    documents: list[dict[str, Any]],
) -> None:
    """Render aggregate metrics, question table, and failed retrieval inspector."""
    st.subheader(f"Experiment Results — `{exp['experiment_id']}`")

    m_cols = st.columns(5)
    m_cols[0].metric("Precision@K", f"{exp['avg_precision_at_k']:.4f}")
    m_cols[1].metric("Recall@K", f"{exp['avg_recall_at_k']:.4f}")
    m_cols[2].metric("MRR", f"{exp['mrr']:.4f}")
    m_cols[3].metric("Hit Rate@K", f"{exp['hit_rate_at_k']:.4f}")
    m_cols[4].metric("Avg Latency", f"{exp['avg_latency_ms']:.2f} ms")

    st.caption(
        f"Dataset: `{exp['dataset_name']}` (`{exp['dataset_id']}`) | "
        f"Strategy: `{exp['retrieval_strategy']}` | top_k: `{exp['top_k']}` | "
        f"Reranked: `{exp['reranking_enabled']}` | "
        f"Labeled: `{exp['labeled_question_count']}` | "
        f"Skipped unlabeled: `{exp['skipped_unlabeled_count']}`"
    )

    question_results = exp.get("question_results", [])
    if not question_results:
        st.info("No question-level results returned.")
        return

    table_rows = [
        {
            "question_id": q["question_id"],
            "question_text": q["question_text"],
            "status": q["status"],
            "precision_at_k": format_optional(q.get("precision_at_k"), precision=4),
            "recall_at_k": format_optional(q.get("recall_at_k"), precision=4),
            "reciprocal_rank": format_optional(q.get("reciprocal_rank"), precision=4),
            "hit_at_k": format_optional(q.get("hit_at_k"), precision=4),
            "latency_ms": round(float(q["latency_ms"]), 2),
        }
        for q in question_results
    ]
    st.markdown("**Question-Level Results**")
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    failed = [
        q
        for q in question_results
        if q.get("status") == "evaluated"
        and (
            float(q.get("hit_at_k") or 0.0) == 0.0
            or float(q.get("recall_at_k") or 0.0) < 1.0
        )
    ]
    st.markdown("**Failed Retrieval Examples (`Hit@K == 0` or `Recall@K < 1.0`)**")
    if not failed:
        st.success("All labeled questions achieved Hit@K = 1.0 and Recall@K = 1.0.")
        return

    st.warning(f"{len(failed)} question(s) missed one or more relevant chunks.")
    all_expected_ids = [cid for q in failed for cid in q.get("relevant_chunk_ids", [])]
    expected_lookup = _resolve_chunk_lookup(base_url, all_expected_ids, documents)

    for q in failed:
        title = (
            f"{q['question_text']} "
            f"(Hit@K={format_optional(q.get('hit_at_k'), precision=2)}, "
            f"Recall@K={format_optional(q.get('recall_at_k'), precision=2)})"
        )
        with st.expander(title, expanded=True):
            expected_ids = q.get("relevant_chunk_ids", [])
            retrieved_chunks = q.get("retrieved_chunks", [])
            left_col, right_col = st.columns(2)

            with left_col:
                st.markdown("**Expected Relevant Chunks**")
                for cid in expected_ids:
                    chunk_info = expected_lookup.get(cid)
                    if chunk_info:
                        page_num = chunk_info.get("page_number")
                        page_str = f"page {page_num}" if page_num is not None else "page N/A"
                        st.caption(
                            f"`{cid}` — {chunk_info.get('document_name')} ({page_str})"
                        )
                        st.text(chunk_info.get("text", ""))
                    else:
                        st.caption(f"`{cid}` (source document not currently ingested)")

            with right_col:
                st.markdown("**Actually Retrieved Chunks**")
                if not retrieved_chunks:
                    st.info("No chunks were retrieved.")
                else:
                    relevant_set = set(expected_ids)
                    for item in retrieved_chunks:
                        render_retrieval_passage_card(
                            item,
                            relevant_chunk_ids=relevant_set,
                            expanded=False,
                        )

            chart = build_rank_vs_relevance_chart(retrieved_chunks, expected_ids)
            if chart is not None:
                st.altair_chart(chart, use_container_width=True)


def render() -> None:
    """Render the Evaluation dataset & experiment runner page."""
    st.title("Evaluation")
    st.caption(
        "Create labeled evaluation datasets, select ground-truth chunks, "
        "run retrieval experiments, and inspect failure cases."
    )

    client = get_api_client()
    base_url = current_backend_url()

    try:
        datasets_payload = cached_list_datasets(base_url)
        docs_payload = cached_list_documents(base_url)
    except BackendAPIError as exc:
        render_api_error(exc)
        return

    datasets = datasets_payload.get("datasets", [])
    documents = docs_payload.get("documents", [])

    # --- 1. Create Dataset ---
    with st.expander("Create New Evaluation Dataset", expanded=(len(datasets) == 0)):
        with st.form("create_dataset_form", clear_on_submit=True):
            new_name = st.text_input("Dataset Name", placeholder="e.g., Campus Policy Eval v1")
            new_desc = st.text_area("Description (optional)", height=68)
            create_submitted = st.form_submit_button("Create Dataset", type="primary")
        if create_submitted:
            try:
                created = client.create_dataset(dataset_name=new_name, description=new_desc)
                clear_frontend_caches()
                st.success(
                    f"Created dataset `{created['dataset_name']}` (`{created['dataset_id']}`)."
                )
                st.rerun()
            except BackendAPIError as exc:
                render_api_error(exc)

    if not datasets:
        st.info("Create an evaluation dataset above to add questions and run experiments.")
        return

    # --- 2. Select Dataset & Inspect Questions ---
    ds_by_id = {ds["dataset_id"]: ds for ds in datasets}
    selected_ds_id = st.selectbox(
        "Active Dataset",
        options=list(ds_by_id.keys()),
        format_func=lambda ds_id: (
            f"{ds_by_id[ds_id]['dataset_name']} "
            f"({ds_id}, {ds_by_id[ds_id]['question_count']} questions)"
        ),
    )

    try:
        ds_detail = cached_get_dataset(base_url, selected_ds_id)
    except BackendAPIError as exc:
        render_api_error(exc)
        return

    if ds_detail.get("description"):
        st.caption(ds_detail["description"])

    questions = ds_detail.get("questions", [])
    with st.expander(f"Dataset Questions ({len(questions)})", expanded=False):
        if not questions:
            st.info("This dataset has no questions yet.")
        else:
            q_df = pd.DataFrame(
                [
                    {
                        "question_id": q["question_id"],
                        "question_text": q["question_text"],
                        "relevant_chunk_ids": ", ".join(q.get("relevant_chunk_ids", [])),
                        "created_at": q["created_at"],
                    }
                    for q in questions
                ]
            )
            st.dataframe(q_df, use_container_width=True, hide_index=True)

            q_by_id = {q["question_id"]: q["question_text"] for q in questions}
            del_q_id = st.selectbox(
                "Select question to delete",
                options=[q["question_id"] for q in questions],
                format_func=lambda qid: f"{q_by_id.get(qid, '')[:70]} ({qid})",
            )
            if st.button("Delete Selected Question"):
                try:
                    client.delete_question(selected_ds_id, del_q_id)
                    clear_frontend_caches()
                    st.success(f"Deleted question `{del_q_id}`.")
                    st.rerun()
                except BackendAPIError as exc:
                    render_api_error(exc)

    st.divider()

    # --- 3. Add Labeled Question (Document/Chunk Browser) ---
    st.subheader("Add Labeled Question")
    bucket_key = f"selected_relevant_chunks_{selected_ds_id}"
    if bucket_key not in st.session_state:
        st.session_state[bucket_key] = {}

    if not documents:
        st.info("Upload documents on the Documents page before labeling relevant chunks.")
    else:
        doc_by_id = {doc["document_id"]: doc for doc in documents}
        browse_doc_id = st.selectbox(
            "Browse chunks from document",
            options=list(doc_by_id.keys()),
            format_func=lambda doc_id: (
                f"{doc_by_id[doc_id]['document_name']} ({doc_by_id[doc_id]['chunk_count']} chunks)"
            ),
            key="eval_browse_doc",
        )
        try:
            doc_chunks = cached_get_document_chunks(base_url, browse_doc_id).get("chunks", [])
        except BackendAPIError as exc:
            render_api_error(exc)
            doc_chunks = []

        selected_bucket: dict[str, str] = st.session_state[bucket_key]
        for chunk in doc_chunks:
            cid = str(chunk["chunk_id"])
            page_num = chunk.get("page_number")
            page_label = f"page {page_num}" if page_num is not None else "page N/A"
            preview = chunk.get("text", "").replace("\n", " ")[:140]
            checked = st.checkbox(
                f"`{cid}` | chunk #{chunk.get('chunk_index')} ({page_label}) — {preview}",
                value=(cid in selected_bucket),
                key=f"chk_{selected_ds_id}_{cid}",
            )
            if checked:
                selected_bucket[cid] = f"{chunk.get('document_name')} ({page_label})"
            else:
                selected_bucket.pop(cid, None)

        if selected_bucket:
            st.caption(
                "Selected `relevant_chunk_ids`: "
                + ", ".join(f"`{cid}`" for cid in selected_bucket)
            )
            if st.button("Clear Selected Chunks"):
                st.session_state[bucket_key] = {}
                st.rerun()

        question_text = st.text_input(
            "Question Text",
            placeholder="Enter an evaluation question answered by the selected chunk(s)...",
            key="eval_new_question_text",
        )
        if st.button("Add Question to Dataset"):
            try:
                added = client.add_question(
                    dataset_id=selected_ds_id,
                    question_text=question_text,
                    relevant_chunk_ids=list(selected_bucket.keys()),
                )
                clear_frontend_caches()
                st.success(f"Added question `{added['question_id']}` to `{selected_ds_id}`.")
                st.session_state[bucket_key] = {}
                st.rerun()
            except BackendAPIError as exc:
                render_api_error(exc)

    st.divider()

    # --- 4. Run Evaluation Experiment ---
    st.subheader("Run Evaluation Experiment")
    cfg_col1, cfg_col2, cfg_col3 = st.columns([2, 1, 1])
    with cfg_col1:
        strategy = st.selectbox(
            "Retrieval Strategy",
            options=["hybrid", "vector", "bm25"],
            key="eval_strategy",
        )
    with cfg_col2:
        top_k = int(
            st.number_input("top_k", min_value=1, max_value=50, value=5, step=1, key="eval_top_k")
        )
    with cfg_col3:
        reranking_enabled = st.checkbox(
            "Enable Reranking",
            value=False,
            key="eval_rerank",
        )

    dense_weight: float | None = None
    bm25_weight: float | None = None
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
                    key="eval_dense_w",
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
                    key="eval_bm25_w",
                )
            )

    with st.expander("Advanced Experiment Options", expanded=False):
        override_initial = st.checkbox(
            "Override initial_top_k",
            value=False,
            key="eval_override_initial",
        )
        initial_top_k: int | None = None
        if override_initial:
            initial_top_k = int(
                st.number_input(
                    "initial_top_k",
                    min_value=1,
                    max_value=200,
                    value=max(20, top_k),
                    step=1,
                    key="eval_initial_k",
                )
            )

    if st.button("Run Experiment", type="primary"):
        try:
            exp_result = client.run_experiment(
                dataset_id=selected_ds_id,
                retrieval_strategy=strategy,
                top_k=top_k,
                reranking_enabled=reranking_enabled,
                dense_weight=dense_weight,
                bm25_weight=bm25_weight,
                initial_top_k=initial_top_k,
            )
            clear_frontend_caches()
            st.session_state["eval_last_experiment"] = exp_result
            st.success(f"Completed experiment `{exp_result['experiment_id']}`.")
        except BackendAPIError as exc:
            render_api_error(exc)

    last_exp = st.session_state.get("eval_last_experiment")
    if last_exp:
        st.divider()
        _render_experiment_results(base_url, last_exp, documents)


render()
