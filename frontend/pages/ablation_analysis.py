"""Page 8 — Ablation Analysis: Full Evidence-Repair RAG vs Ablations 1-5."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from frontend.components.api_client import BackendAPIError
from frontend.components.charts import build_ablation_delta_chart
from frontend.components.ui_helpers import (
    cached_list_agentic_experiments,
    cached_list_datasets,
    clear_frontend_caches,
    current_backend_url,
    format_optional,
    get_api_client,
    render_api_error,
)

ABLATION_TYPES = [
    "ablation_no_inspector",
    "ablation_no_diagnoser",
    "ablation_no_planner",
    "ablation_no_verifier",
    "ablation_no_budget",
]


def render() -> None:
    """Render the Ablation Analysis page."""
    st.title("Ablation Analysis")
    st.caption(
        "Measure the genuine contribution of each component by comparing Full Evidence-Repair RAG "
        "against Ablations 1–5 (Inspector, Diagnoser, Planner, Verifier, Budget Controller)."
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

    with st.expander("Run an Ablation Experiment", expanded=False):
        if not datasets:
            st.warning("No datasets available.")
        else:
            ds_by_id = {d["dataset_id"]: d for d in datasets}
            with st.form("run_ablation_form"):
                c1, c2, c3 = st.columns(3)
                ds_id = c1.selectbox(
                    "Dataset",
                    options=list(ds_by_id.keys()),
                    format_func=lambda x: f"{ds_by_id[x]['dataset_name']} ({x})",
                )
                ab_type = c2.selectbox("Ablation Configuration", options=ABLATION_TYPES)
                strategy = c3.selectbox("Strategy", ["hybrid", "rrf", "vector", "bm25"])
                top_k = int(st.number_input("top_k", min_value=1, max_value=20, value=3))
                if st.form_submit_button("Run Ablation", type="primary"):
                    try:
                        created = client.run_agentic_experiment(
                            dataset_id=ds_id,
                            system_type=ab_type,
                            split_name="held_out_test",
                            retrieval_strategy=strategy,
                            top_k=top_k,
                        )
                        clear_frontend_caches()
                        st.success(
                            f"Completed `{created['system_type']}` ({created['experiment_id']})."
                        )
                        st.rerun()
                    except BackendAPIError as exc:
                        render_api_error(exc)

    full_runs = [e for e in experiments if e["system_type"] == "evidence_repair"]
    ab_runs = [e for e in experiments if str(e["system_type"]).startswith("ablation_")]

    if not full_runs or not ab_runs:
        st.info(
            "Run or seed at least one `evidence_repair` experiment and one `ablation_*` "
            "experiment to inspect ablation deltas."
        )
        return

    full_by_id = {e["experiment_id"]: e for e in full_runs}
    ab_by_id = {e["experiment_id"]: e for e in ab_runs}

    selected_full_id = st.selectbox(
        "Full Evidence-Repair Baseline",
        options=list(full_by_id.keys()),
        format_func=lambda eid: (
            f"{eid} | {full_by_id[eid]['dataset_name']} ({full_by_id[eid]['split_name']})"
        ),
    )
    selected_ab_ids = st.multiselect(
        "Select Ablation Runs",
        options=list(ab_by_id.keys()),
        default=list(ab_by_id.keys())[:5],
        format_func=lambda eid: (
            f"{eid} | {ab_by_id[eid].get('ablation_component') or ab_by_id[eid]['system_type']} | "
            f"{ab_by_id[eid]['dataset_name']}"
        ),
    )

    if not selected_ab_ids:
        return

    full_exp = full_by_id[selected_full_id]
    selected_abs = [ab_by_id[eid] for eid in selected_ab_ids]

    chart = build_ablation_delta_chart(full_exp, selected_abs)
    if chart is not None:
        st.altair_chart(chart, use_container_width=True)

    rows: list[dict[str, Any]] = []
    for item in [full_exp] + selected_abs:
        agg = item.get("aggregate_metrics") or {}
        rel = item.get("reliability_metrics") or {}
        eff = item.get("efficiency_metrics") or {}
        rows.append(
            {
                "experiment_id": item["experiment_id"],
                "removed_component": item.get("ablation_component") or "None (Full)",
                "n": agg.get("question_count", 0),
                "Recall@K": format_optional(agg.get("avg_recall_at_k"), precision=4),
                "MRR": format_optional(agg.get("mrr"), precision=4),
                "Coverage": format_optional(agg.get("evidence_coverage"), precision=4),
                "Ans Correctness": format_optional(agg.get("answer_correctness"), precision=4),
                "Abstention": format_optional(agg.get("appropriate_abstention"), precision=4),
                "Recovery": format_optional(rel.get("failure_recovery_rate"), precision=4),
                "Avg Latency (ms)": format_optional(eff.get("avg_latency_ms"), precision=1),
                "Avg Internal Cost": format_optional(
                    eff.get("avg_estimated_internal_cost"), precision=3
                ),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


render()
