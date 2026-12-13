"""Page 1 — Documents: upload, inspect chunks, and delete documents via FastAPI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.components.api_client import BackendAPIError
from frontend.components.ui_helpers import (
    cached_get_document_chunks,
    cached_list_documents,
    clear_frontend_caches,
    current_backend_url,
    get_api_client,
    render_api_error,
)


def render() -> None:
    """Render the Documents management page."""
    st.title("Documents")
    st.caption(
        "Upload PDF or TXT documents, inspect extracted chunks, and manage indexed documents."
    )

    client = get_api_client()

    # --- 1. Upload Section ---
    st.subheader("Upload Documents")
    st.caption("Supported formats: `.pdf` (text-based) and `.txt` (UTF-8).")
    uploaded_files = st.file_uploader(
        "Select one or more files",
        accept_multiple_files=True,
        key="doc_uploader",
    )

    if st.button("Upload & Ingest", type="primary", disabled=not uploaded_files):
        uploaded_any = False
        for uploaded in uploaded_files:
            try:
                result = client.upload_document(
                    filename=uploaded.name,
                    content=uploaded.getvalue(),
                    content_type=uploaded.type,
                )
                uploaded_any = True
                st.success(
                    f"Ingested `{result['document_name']}` "
                    f"(ID: `{result['document_id']}`, "
                    f"chunks: {result['chunk_count']}, "
                    f"status: {result['ingestion_status']})."
                )
            except BackendAPIError as exc:
                st.error(f"Failed to ingest `{uploaded.name}`: {exc.message}")
        if uploaded_any:
            clear_frontend_caches()

    st.divider()

    # --- 2. Document List ---
    st.subheader("Ingested Documents")
    base_url = current_backend_url()
    try:
        docs_payload = cached_list_documents(base_url)
    except BackendAPIError as exc:
        render_api_error(exc)
        return

    documents = docs_payload.get("documents", [])
    if not documents:
        st.info("No documents ingested yet. Upload a PDF or TXT file above to get started.")
        return

    total_chunks = sum(int(doc.get("chunk_count", 0)) for doc in documents)
    col_a, col_b = st.columns(2)
    col_a.metric("Total Documents", len(documents))
    col_b.metric("Total Indexed Chunks", total_chunks)

    docs_df = pd.DataFrame(documents)[
        [
            "document_id",
            "document_name",
            "file_type",
            "file_size_bytes",
            "page_count",
            "chunk_count",
            "ingestion_status",
            "created_at",
        ]
    ]
    st.dataframe(docs_df, use_container_width=True, hide_index=True)

    st.divider()

    # --- 3. Chunk Inspector & Deletion ---
    doc_options = {doc["document_id"]: doc for doc in documents}
    selected_doc_id = st.selectbox(
        "Select a document to inspect chunks or delete",
        options=list(doc_options.keys()),
        format_func=lambda doc_id: (
            f"{doc_options[doc_id]['document_name']} "
            f"({doc_id}, {doc_options[doc_id]['chunk_count']} chunks)"
        ),
    )

    if not selected_doc_id:
        return

    selected_doc = doc_options[selected_doc_id]

    st.subheader(f"Chunks — {selected_doc['document_name']}")
    try:
        chunks_payload = cached_get_document_chunks(base_url, selected_doc_id)
        chunks = chunks_payload.get("chunks", [])
    except BackendAPIError as exc:
        render_api_error(exc)
        chunks = []

    filter_text = st.text_input("Filter chunks by text", placeholder="Type keyword to filter...")
    if filter_text.strip():
        needle = filter_text.strip().lower()
        visible_chunks = [c for c in chunks if needle in c.get("text", "").lower()]
    else:
        visible_chunks = chunks

    st.caption(f"Showing {len(visible_chunks)} of {len(chunks)} chunk(s).")
    for chunk in visible_chunks:
        page_num = chunk.get("page_number")
        page_label = f"page {page_num}" if page_num is not None else "page N/A"
        title = (
            f"Chunk #{chunk.get('chunk_index')} | {page_label} | `{chunk.get('chunk_id')}`"
        )
        with st.expander(title, expanded=False):
            st.text(chunk.get("text", ""))

    st.divider()
    st.subheader("Delete Document")
    st.warning(
        "Deleting a document permanently removes its stored file, SQLite chunks, "
        "ChromaDB vectors, and BM25 entries. Any evaluation dataset questions referencing "
        "its chunk IDs will no longer match active chunks."
    )
    confirm_delete = st.checkbox(
        f"Confirm deletion of `{selected_doc['document_name']}` (`{selected_doc_id}`)",
        key=f"confirm_del_{selected_doc_id}",
    )
    if st.button(
        "Delete Selected Document",
        type="secondary",
        disabled=not confirm_delete,
    ):
        try:
            del_resp = client.delete_document(selected_doc_id)
            clear_frontend_caches()
            st.success(del_resp.get("message", f"Deleted `{selected_doc_id}`."))
            st.rerun()
        except BackendAPIError as exc:
            render_api_error(exc)


render()
