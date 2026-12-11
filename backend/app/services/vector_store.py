"""Persistent ChromaDB vector store for chunk embeddings and metadata."""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import chromadb

from backend.app.config import get_settings
from backend.app.schemas.retrieval import RetrievalResult

logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """Raised when ChromaDB vector persistence or querying fails."""


class ChunkRecordLike(Protocol):
    """Minimal chunk contract required for vector indexing."""

    chunk_id: str
    document_id: str
    document_name: str
    chunk_index: int
    page_number: int | None
    text: str


class VectorStore:
    """Manages persistent chunk vectors and metadata in ChromaDB.

    Similarity calculation:
    The collection is configured with ``hnsw:space = "cosine"``, so ChromaDB returns
    cosine distance (``1.0 - cosine_similarity``). Search results convert distance to
    higher-is-better similarity via ``score = 1.0 - distance`` and label
    ``score_type = "cosine_similarity"``.
    """

    def __init__(
        self,
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
    ) -> None:
        settings = get_settings()
        resolved_dir = Path(
            settings.vector_database_path if persist_directory is None else persist_directory
        )
        resolved_collection = (
            settings.chroma_collection_name if collection_name is None else collection_name
        )

        try:
            resolved_dir.mkdir(parents=True, exist_ok=True)
            self.persist_directory = resolved_dir
            self.collection_name = resolved_collection
            self._client = chromadb.PersistentClient(path=str(resolved_dir))
            self._collection = self._client.get_or_create_collection(
                name=resolved_collection,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to initialize ChromaDB at '{resolved_dir}': {exc}"
            ) from exc

    def count(self) -> int:
        """Return the total number of indexed chunk vectors."""
        try:
            return int(self._collection.count())
        except Exception as exc:
            raise VectorStoreError(f"Failed to count vector store entries: {exc}") from exc

    def add_chunks(
        self,
        chunks: Sequence[ChunkRecordLike],
        embeddings: list[list[float]],
    ) -> None:
        """Upsert chunk texts, source metadata, and embeddings into ChromaDB."""
        if not chunks:
            raise ValueError("Cannot add an empty chunk sequence to the vector store.")
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, str | int]] = []

        for chunk in chunks:
            metadata: dict[str, str | int] = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "document_name": chunk.document_name,
                "chunk_index": int(chunk.chunk_index),
            }
            # ChromaDB metadata values cannot be None; omit page_number for TXT chunks.
            if chunk.page_number is not None:
                metadata["page_number"] = int(chunk.page_number)

            ids.append(chunk.chunk_id)
            documents.append(chunk.text)
            metadatas.append(metadata)

        try:
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to upsert chunks into ChromaDB: {exc}") from exc

    def search(self, query_embedding: list[float], top_k: int) -> list[RetrievalResult]:
        """Search the vector store and return ranked RetrievalResult items."""
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}.")
        if not query_embedding:
            raise ValueError("query_embedding must not be empty.")

        total = self.count()
        if total == 0:
            return []

        n_results = min(top_k, total)
        try:
            raw = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB vector search failed: {exc}") from exc

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        distances_list = (raw.get("distances") or [[]])[0]

        results: list[RetrievalResult] = []
        for rank_idx, (chunk_id, text, meta, distance) in enumerate(
            zip(ids_list, docs_list, metas_list, distances_list, strict=False),
            start=1,
        ):
            metadata = meta or {}
            page_val = metadata.get("page_number")
            chunk_idx_val = metadata.get("chunk_index")
            similarity_score = 1.0 - float(distance)

            results.append(
                RetrievalResult(
                    chunk_id=str(metadata.get("chunk_id", chunk_id)),
                    document_id=str(metadata.get("document_id", "")),
                    document_name=str(metadata.get("document_name", "")),
                    chunk_index=int(chunk_idx_val) if chunk_idx_val is not None else None,
                    page_number=int(page_val) if page_val is not None else None,
                    text=str(text),
                    rank=rank_idx,
                    score=similarity_score,
                    score_type="cosine_similarity",
                )
            )

        return results

    def delete_document(self, document_id: str) -> None:
        """Delete all vectors belonging to a specific document_id."""
        if not document_id or not document_id.strip():
            raise ValueError("document_id must not be empty.")

        if self.count() == 0:
            return

        try:
            self._collection.delete(where={"document_id": document_id})
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete vectors for document '{document_id}': {exc}"
            ) from exc

    def clear_index(self) -> None:
        """Remove all vectors from the ChromaDB collection."""
        try:
            self._client.delete_collection(name=self.collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to clear ChromaDB collection: {exc}") from exc
