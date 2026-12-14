"""Streamlit dashboard entry point for Evidence-Repair RAG (Phases 0-7)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure repo root is on sys.path when launched via `streamlit run frontend/app.py`.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from frontend.components.api_client import BackendAPIError  # noqa: E402
from frontend.components.ui_helpers import (  # noqa: E402
    cached_health_check,
    clear_frontend_caches,
    current_backend_url,
)

_PAGES_DIR = Path(__file__).resolve().parent / "pages"


def _render_sidebar_health() -> None:
    """Display backend target URL and live `/health` status in the sidebar."""
    base_url = current_backend_url()
    with st.sidebar:
        st.caption(f"Backend URL: `{base_url}`")
        if st.button("Refresh Health", use_container_width=True):
            clear_frontend_caches()
            st.rerun()

        try:
            health = cached_health_check(base_url)
            if health.get("status") == "healthy":
                st.success("Backend: Healthy")
            else:
                st.warning(f"Backend status: {health}")
        except BackendAPIError as exc:
            st.error("Backend: Unreachable")
            st.caption(exc.message)
            st.code("uvicorn backend.app.main:app --reload", language="bash")

        st.divider()
        st.caption(
            "Evidence-Repair RAG Dashboard (Phases 0–15). "
            "Communicates with FastAPI exclusively via HTTP."
        )


def main() -> None:
    """Configure Streamlit navigation across the 4 required dashboard pages."""
    st.set_page_config(
        page_title="Evidence-Repair RAG",
        page_icon=":material/analytics:",
        layout="wide",
    )

    _render_sidebar_health()

    pages = {
        "Standard RAG (Phases 0–8)": [
            st.Page(
                str(_PAGES_DIR / "documents.py"),
                title="Documents",
                icon=":material/description:",
                default=True,
            ),
            st.Page(
                str(_PAGES_DIR / "search.py"),
                title="Search",
                icon=":material/search:",
            ),
            st.Page(
                str(_PAGES_DIR / "evaluation.py"),
                title="Evaluation",
                icon=":material/fact_check:",
            ),
            st.Page(
                str(_PAGES_DIR / "experiments.py"),
                title="Experiments",
                icon=":material/analytics:",
            ),
        ],
        "Agentic Evidence-Repair (Phases 9–15)": [
            st.Page(
                str(_PAGES_DIR / "agentic_search.py"),
                title="Agentic Search",
                icon=":material/psychology:",
            ),
            st.Page(
                str(_PAGES_DIR / "workflow_trace.py"),
                title="Workflow Trace",
                icon=":material/account_tree:",
            ),
            st.Page(
                str(_PAGES_DIR / "agentic_experiments.py"),
                title="Agentic Experiments",
                icon=":material/science:",
            ),
            st.Page(
                str(_PAGES_DIR / "ablation_analysis.py"),
                title="Ablation Analysis",
                icon=":material/layers_clear:",
            ),
            st.Page(
                str(_PAGES_DIR / "budget_analysis.py"),
                title="Budget Analysis",
                icon=":material/speed:",
            ),
        ],
    }

    navigation = st.navigation(pages)
    navigation.run()


if __name__ == "__main__":
    main()
