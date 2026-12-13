"""Page 4 — Experiments: side-by-side comparison, charts, and trace inspection."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from frontend.components.api_client import BackendAPIError
from frontend.components.charts import (
    build_latency_comparison_chart,
    build_metric_comparison_chart,
    build_rank_vs_relevance_chart,
    build_rerank_shift_chart,
    experiment_label,
    strategy_display_name,
)
from frontend.components.ui_helpers import (
    cached_get_experiment,
    cached_list_experiments,
    current_backend_url,
    format_optional,
    render_api_error,
    render_retrieval_passage_card,
)


def _format_experiment_option(exp: dict[str, Any]) -> str:
    """Format an experiment summary for selection widgets."""
    return (
        f"{exp['experiment_id']} | {exp['retrieval_strategy']} | "
        f"k={exp['top_k']} | rerank={exp['reranking_enabled']} | "
        f"{exp['dataset_name']}"
    )


def render() -> None:
    """Render the Experiments comparison and trace inspection page."""
    st.title("Experiments")
    st.caption(
        "Compare saved evaluation experiments side by side across configurations, "
        "retrieval metrics, latency, and question-level traces."
    )

    base_url = current_backend_url()

    try:
        list_payload = cached_list_experiments(base_url)
    except BackendAPIError as exc:
        render_api_error(exc)
        return

    experiments = list_payload.get("experiments", [])
    if not experiments:
        st.info("No experiments saved yet. Run an experiment on the Evaluation page first.")
        return

    exp_by_id = {exp["experiment_id"]: exp for exp in experiments}
    default_ids = list(exp_by_id.keys())[: min(4, len(exp_by_id))]

    selected_ids = st.multiselect(
        "Select experiments to compare (choose 2 or more for side-by-side comparison)",
        options=list(exp_by_id.keys()),
        default=default_ids,
        format_func=lambda eid: _format_experiment_option(exp_by_id[eid]),
    )

    if not selected_ids:
        st.info("Select at least one experiment above to inspect.")
        return

    if len(selected_ids) == 1 and len(experiments) >= 2:
        st.info("Tip: select 2 or more experiments to compare them side by side.")

    detailed_experiments: list[dict[str, Any]] = []
    for eid in selected_ids:
        try:
            detailed_experiments.append(cached_get_experiment(base_url, eid))
        except BackendAPIError as exc:
            render_api_error(exc)
            return

    # --- 1. Configuration Comparison Table ---
    st.subheader("Configuration Comparison")
    config_rows = [
        {
            "experiment_id": exp["experiment_id"],
            "cohort": strategy_display_name(exp),
            "dataset": f"{exp['dataset_name']} ({exp['dataset_id']})",
            "strategy": exp["retrieval_strategy"],
            "top_k": exp["top_k"],
            "initial_top_k": format_optional(exp.get("initial_top_k")),
            "dense_weight": format_optional(exp.get("dense_weight")),
            "bm25_weight": format_optional(exp.get("bm25_weight")),
            "rrf_constant": format_optional(exp.get("rrf_constant")),
            "reranking_enabled": exp["reranking_enabled"],
            "reranker_model": format_optional(exp.get("reranker_model")),
            "embedding_model": format_optional(exp.get("embedding_model")),
            "chunk_size": exp["chunk_size"],
            "chunk_overlap": exp["chunk_overlap"],
            "created_at": exp["created_at"],
        }
        for exp in detailed_experiments
    ]
    st.dataframe(pd.DataFrame(config_rows), use_container_width=True, hide_index=True)

    # --- 2. Metrics & Latency Comparison ---
    st.subheader("Retrieval Metrics & Latency Comparison")
    metric_rows = [
        {
            "experiment_id": exp["experiment_id"],
            "label": experiment_label(exp),
            "labeled_questions": exp["labeled_question_count"],
            "skipped_unlabeled": exp["skipped_unlabeled_count"],
            "Precision@K": round(float(exp["avg_precision_at_k"]), 4),
            "Recall@K": round(float(exp["avg_recall_at_k"]), 4),
            "MRR": round(float(exp["mrr"]), 4),
            "Hit Rate@K": round(float(exp["hit_rate_at_k"]), 4),
            "Avg Latency (ms)": round(float(exp["avg_latency_ms"]), 2),
        }
        for exp in detailed_experiments
    ]
    st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.markdown("**Metric Comparison**")
        metric_chart = build_metric_comparison_chart(detailed_experiments)
        if metric_chart is not None:
            st.altair_chart(metric_chart, use_container_width=True)
    with chart_col2:
        st.markdown("**Average Latency (ms)**")
        latency_chart = build_latency_comparison_chart(detailed_experiments)
        if latency_chart is not None:
            st.altair_chart(latency_chart, use_container_width=True)

    st.divider()

    # --- 3. Question-Level Trace Inspector ---
    st.subheader("Question-Level Trace Inspector")
    chosen_exp = st.selectbox(
        "Inspect traces for experiment",
        options=detailed_experiments,
        format_func=_format_experiment_option,
    )

    question_results = chosen_exp.get("question_results", [])
    if not question_results:
        st.info("No question traces stored for this experiment.")
        return

    q_table = pd.DataFrame(
        [
            {
                "question_id": q["question_id"],
                "question_text": q["question_text"],
                "status": q["status"],
                "answerability": format_optional(q.get("answerability")),
                "question_type": format_optional(q.get("question_type")),
                "failure_category": format_optional(q.get("failure_category")),
                "Precision@K": format_optional(q.get("precision_at_k"), precision=4),
                "Recall@K": format_optional(q.get("recall_at_k"), precision=4),
                "RR": format_optional(q.get("reciprocal_rank"), precision=4),
                "Hit@K": format_optional(q.get("hit_at_k"), precision=4),
                "Latency (ms)": round(float(q["latency_ms"]), 2),
            }
            for q in question_results
        ]
    )
    st.dataframe(q_table, use_container_width=True, hide_index=True)

    selected_q = st.selectbox(
        "Select question to inspect retrieved chunks",
        options=question_results,
        format_func=lambda q: f"{q['question_text']} ({q['question_id']})",
    )

    if not selected_q:
        return

    # Side-by-side metrics for the same question_id across all selected experiments
    if len(detailed_experiments) > 1:
        cross_rows: list[dict[str, Any]] = []
        target_qid = selected_q["question_id"]
        for exp in detailed_experiments:
            match = next(
                (q for q in exp.get("question_results", []) if q["question_id"] == target_qid),
                None,
            )
            if match is not None:
                cross_rows.append(
                    {
                        "experiment": experiment_label(exp),
                        "Precision@K": format_optional(match.get("precision_at_k"), precision=4),
                        "Recall@K": format_optional(match.get("recall_at_k"), precision=4),
                        "RR": format_optional(match.get("reciprocal_rank"), precision=4),
                        "Hit@K": format_optional(match.get("hit_at_k"), precision=4),
                        "Latency (ms)": round(float(match["latency_ms"]), 2),
                    }
                )
        if cross_rows:
            st.markdown("**Selected Question Across Compared Experiments**")
            st.dataframe(pd.DataFrame(cross_rows), use_container_width=True, hide_index=True)

    relevant_ids = selected_q.get("relevant_chunk_ids", [])
    retrieved_chunks = selected_q.get("retrieved_chunks", [])
    st.caption(
        f"Answerability: `{format_optional(selected_q.get('answerability'))}` | "
        f"Question Type: `{format_optional(selected_q.get('question_type'))}` | "
        f"Failure Category: `{format_optional(selected_q.get('failure_category'))}`"
    )
    if selected_q.get("expected_answer"):
        st.caption(f"Expected Answer: {selected_q['expected_answer']}")
    st.caption(
        "Expected `relevant_chunk_ids`: "
        + (", ".join(f"`{cid}`" for cid in relevant_ids) if relevant_ids else "None (unlabeled)")
    )

    viz_col1, viz_col2 = st.columns(2)
    with viz_col1:
        rel_chart = build_rank_vs_relevance_chart(retrieved_chunks, relevant_ids)
        if rel_chart is not None:
            st.markdown("**Retrieved Rank vs. Relevance**")
            st.altair_chart(rel_chart, use_container_width=True)
    with viz_col2:
        rerank_chart = build_rerank_shift_chart(retrieved_chunks)
        if rerank_chart is not None:
            st.markdown("**Initial Rank vs. Reranked Rank**")
            st.altair_chart(rerank_chart, use_container_width=True)

    st.markdown("**Retrieved Chunks**")
    if not retrieved_chunks:
        st.info("No retrieved chunks recorded for this question.")
    else:
        relevant_set = set(relevant_ids)
        for item in retrieved_chunks:
            render_retrieval_passage_card(
                item,
                relevant_chunk_ids=relevant_set,
                expanded=(item.get("rank") == 1),
            )


render()
