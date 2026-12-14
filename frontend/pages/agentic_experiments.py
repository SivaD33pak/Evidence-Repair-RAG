"""Page 7 — Agentic Experiments: Fixed vs Always-On vs Evidence-Repair comparison & grading."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from frontend.components.api_client import BackendAPIError
from frontend.components.charts import build_agentic_system_comparison_chart
from frontend.components.ui_helpers import (
    cached_get_agentic_experiment,
    cached_list_agentic_experiments,
    cached_list_datasets,
    clear_frontend_caches,
    current_backend_url,
    format_optional,
    get_api_client,
    render_api_error,
)


def render() -> None:
    """Render the Agentic Experiment Comparison page."""
    st.title("Agentic Experiment Comparison")
    st.caption(
        "Compare Fixed RAG, Always-On Iterative RAG, and Evidence-Repair RAG side by side "
        "across retrieval, answer-quality, reliability, efficiency, and paired statistics."
    )

    client = get_api_client()
    base_url = current_backend_url()

    try:
        ds_payload = cached_list_datasets(base_url)
        exp_payload = cached_list_agentic_experiments(base_url)
    except BackendAPIError as exc:
        render_api_error(exc)
        return

    datasets = ds_payload.get("datasets", [])
    experiments = exp_payload.get("experiments", [])

    # --- 1. Run Experiment ---
    with st.expander("Run New Agentic Experiment", expanded=(len(experiments) == 0)):
        if not datasets:
            st.warning("Create or seed an evaluation dataset first.")
        else:
            ds_by_id = {d["dataset_id"]: d for d in datasets}
            with st.form("run_agentic_exp_form"):
                c1, c2, c3 = st.columns(3)
                ds_id = c1.selectbox(
                    "Dataset",
                    options=list(ds_by_id.keys()),
                    format_func=lambda x: f"{ds_by_id[x]['dataset_name']} ({x})",
                )
                sys_type = c2.selectbox(
                    "System Type",
                    options=[
                        "fixed_rag",
                        "always_on_iterative",
                        "evidence_repair",
                    ],
                )
                split_name = c3.selectbox(
                    "Split",
                    options=["validation", "held_out_test", "demo", "unspecified"],
                )
                c4, c5, c6 = st.columns(3)
                strategy = c4.selectbox("Strategy", ["hybrid", "rrf", "vector", "bm25"])
                top_k = int(c5.number_input("top_k", min_value=1, max_value=20, value=3))
                rerank = c6.checkbox("Reranking Enabled", value=False)
                submitted = st.form_submit_button("Run Experiment", type="primary")
            if submitted:
                try:
                    created = client.run_agentic_experiment(
                        dataset_id=ds_id,
                        system_type=sys_type,
                        split_name=split_name,
                        retrieval_strategy=strategy,
                        top_k=top_k,
                        reranking_enabled=rerank,
                    )
                    clear_frontend_caches()
                    st.success(
                        f"Completed `{created['system_type']}` ({created['experiment_id']})."
                    )
                    st.rerun()
                except BackendAPIError as exc:
                    render_api_error(exc)

    if not experiments:
        st.info("No agentic experiments saved yet.")
        return

    exp_by_id = {e["experiment_id"]: e for e in experiments}
    default_ids = list(exp_by_id.keys())[: min(3, len(exp_by_id))]
    selected_ids = st.multiselect(
        "Select experiments to compare",
        options=list(exp_by_id.keys()),
        default=default_ids,
        format_func=lambda eid: (
            f"{eid} | {exp_by_id[eid]['system_type']} | "
            f"{exp_by_id[eid]['split_name']} | {exp_by_id[eid]['dataset_name']}"
        ),
    )
    if not selected_ids:
        return

    selected_exps = [exp_by_id[eid] for eid in selected_ids]

    # --- 2. Aggregate Comparison Table & Chart ---
    rows: list[dict[str, Any]] = []
    for exp in selected_exps:
        agg = exp.get("aggregate_metrics") or {}
        rel = exp.get("reliability_metrics") or {}
        eff = exp.get("efficiency_metrics") or {}
        rows.append(
            {
                "experiment_id": exp["experiment_id"],
                "system_type": exp["system_type"],
                "n": agg.get("question_count", 0),
                "Recall@K": format_optional(agg.get("avg_recall_at_k"), precision=4),
                "MRR": format_optional(agg.get("mrr"), precision=4),
                "Coverage": format_optional(agg.get("evidence_coverage"), precision=4),
                "Ans Correctness": format_optional(agg.get("answer_correctness"), precision=4),
                "Faithfulness": format_optional(agg.get("faithfulness"), precision=4),
                "Abstention": format_optional(agg.get("appropriate_abstention"), precision=4),
                "Failure Recovery": format_optional(rel.get("failure_recovery_rate"), precision=4),
                "Unsupported Rate": format_optional(
                    rel.get("unsupported_answer_rate"), precision=4
                ),
                "Avg Latency (ms)": format_optional(eff.get("avg_latency_ms"), precision=1),
                "Avg Internal Cost": format_optional(
                    eff.get("avg_estimated_internal_cost"), precision=3
                ),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    chart = build_agentic_system_comparison_chart(selected_exps)
    if chart is not None:
        st.altair_chart(chart, use_container_width=True)

    # --- 3. Paired Statistical Comparison ---
    if len(selected_ids) >= 2:
        st.subheader("Paired Comparison on Identical Questions")
        baseline_id = st.selectbox(
            "Baseline Experiment",
            options=selected_ids,
            format_func=lambda eid: f"{exp_by_id[eid]['system_type']} ({eid})",
        )
        try:
            comp = client.compare_agentic_experiments(selected_ids, baseline_id=baseline_id)
            for pc in comp.get("paired_comparisons", []):
                st.markdown(
                    f"**{pc['baseline_system_type']} -> {pc['candidate_system_type']}** "
                    f"(shared `n={pc['shared_question_count']}`)"
                )
                m_df = pd.DataFrame(pc.get("metrics", []))
                if not m_df.empty:
                    st.dataframe(m_df, use_container_width=True, hide_index=True)
        except BackendAPIError as exc:
            render_api_error(exc)

    # --- 4. Question-Level Trace & Human Grading ---
    st.subheader("Question-Level Results & Human Grading Rubric")
    inspect_eid = st.selectbox(
        "Inspect experiment details",
        options=selected_ids,
        format_func=lambda eid: f"{exp_by_id[eid]['system_type']} ({eid})",
    )
    try:
        detail = cached_get_agentic_experiment(base_url, inspect_eid)
    except BackendAPIError as exc:
        render_api_error(exc)
        return

    q_rows = detail.get("question_results", [])
    if not q_rows:
        return

    q_df = pd.DataFrame(
        [
            {
                "question_id": q["question_id"],
                "category": format_optional(q.get("benchmark_category")),
                "workflow_id": format_optional(q.get("workflow_id")),
                "repair_triggered": q.get("repair_triggered"),
                "repair_succeeded": format_optional(q.get("repair_succeeded")),
                "Recall@K": format_optional(
                    (q.get("final_retrieval_metrics") or {}).get("recall_at_k"), precision=4
                ),
                "Coverage": format_optional(
                    (q.get("final_retrieval_metrics") or {}).get("evidence_coverage"), precision=4
                ),
                "Correctness": format_optional(q.get("answer_correctness"), precision=4),
                "Faithfulness": format_optional(q.get("faithfulness"), precision=4),
                "Abstained": q.get("abstained"),
                "Latency (ms)": round(float(q.get("latency_ms", 0.0)), 1),
            }
            for q in q_rows
        ]
    )
    st.dataframe(q_df, use_container_width=True, hide_index=True)

    chosen_q = st.selectbox(
        "Grade or inspect question",
        options=q_rows,
        format_func=lambda q: f"{q['question_id']} — {q['question_text'][:80]}",
    )
    if chosen_q:
        if chosen_q.get("workflow_id"):
            st.caption(f"Linked Workflow Trace ID: `{chosen_q['workflow_id']}`")
            if st.button("Open in Workflow Trace"):
                st.session_state["selected_workflow_id"] = chosen_q["workflow_id"]
                st.info(
                    "Selected workflow ID saved — switch to the Workflow Trace page in the sidebar."
                )
        st.write(f"**Generated Answer:** {chosen_q.get('generated_answer') or '—'}")
        st.write(f"**Expected Answer:** {chosen_q.get('expected_answer') or '—'}")

        with st.form("human_grade_form"):
            reviewer = st.text_input("Reviewer", value="human_reviewer")
            g1, g2, g3 = st.columns(3)
            h_corr = g1.slider("Human Correctness", 0.0, 1.0, 1.0, 0.1)
            h_faith = g2.slider("Human Faithfulness", 0.0, 1.0, 1.0, 0.1)
            h_comp = g3.slider("Human Completeness", 0.0, 1.0, 1.0, 0.1)
            notes = st.text_input("Rubric Notes (optional)")
            if st.form_submit_button("Save Human Grade"):
                try:
                    client.submit_agentic_human_grades(
                        inspect_eid,
                        reviewer=reviewer,
                        grades=[
                            {
                                "question_id": chosen_q["question_id"],
                                "correctness": h_corr,
                                "faithfulness": h_faith,
                                "completeness": h_comp,
                                "notes": notes or None,
                            }
                        ],
                    )
                    clear_frontend_caches()
                    st.success("Saved human grade annotation.")
                except BackendAPIError as exc:
                    render_api_error(exc)


render()
