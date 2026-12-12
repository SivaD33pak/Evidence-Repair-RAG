"""BM25 keyword retrieval service backed by rank-bm25 (BM25Okapi)."""

import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rank_bm25 import BM25Okapi

from backend.app.schemas.retrieval import RetrievalResult

_TOKEN_PATTERN = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    """Tokenize text consistently into lowercase alphanumeric terms."""
    if not text:
        return []
    return _TOKEN_PATTERN.findall(text.lower())


@dataclass(frozen=True)
class _IndexedChunk:
    """Immutable chunk metadata and token set stored inside the BM25 index."""

    chunk_id: str
    document_id: str
    document_name: str
    chunk_index: int | None
    page_number: int | None
    text: str
    token_set: frozenset[str]


@dataclass(frozen=True)
class _BM25IndexSnapshot:
    """Atomic in-memory snapshot of the BM25 corpus and indexed chunk metadata."""

    bm25: BM25Okapi | None
    chunks: tuple[_IndexedChunk, ...]


def _extract_chunk_id(chunk: Any) -> str:
    """Resolve chunk_id from either a ChunkData/schema object or SQLAlchemy Chunk."""
    chunk_id = getattr(chunk, "chunk_id", None) or getattr(chunk, "id", None)
    if not chunk_id or not str(chunk_id).strip():
        raise ValueError("Indexed chunk is missing a valid chunk_id or id.")
    return str(chunk_id)


class BM25Service:
    """Manages an in-memory BM25Okapi index synchronized with ingested SQLite chunks."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snapshot = _BM25IndexSnapshot(bm25=None, chunks=())

    @property
    def chunk_count(self) -> int:
        """Return the number of chunks currently indexed in BM25."""
        with self._lock:
            return len(self._snapshot.chunks)

    def build_bm25_index(self, chunks: Sequence[Any]) -> None:
        """Build or rebuild the BM25Okapi index from the supplied chunk records."""
        if not chunks:
            with self._lock:
                self._snapshot = _BM25IndexSnapshot(bm25=None, chunks=())
            return

        indexed_chunks: list[_IndexedChunk] = []
        tokenized_corpus: list[list[str]] = []
        total_tokens = 0

        for chunk in chunks:
            text = str(chunk.text)
            tokens = tokenize(text)
            total_tokens += len(tokens)
            tokenized_corpus.append(tokens)
            indexed_chunks.append(
                _IndexedChunk(
                    chunk_id=_extract_chunk_id(chunk),
                    document_id=str(chunk.document_id),
                    document_name=str(chunk.document_name),
                    chunk_index=(
                        int(chunk.chunk_index) if chunk.chunk_index is not None else None
                    ),
                    page_number=(
                        int(chunk.page_number) if chunk.page_number is not None else None
                    ),
                    text=text,
                    token_set=frozenset(tokens),
                )
            )

        # Avoid BM25Okapi division-by-zero when all chunks have empty token lists.
        bm25 = BM25Okapi(tokenized_corpus) if total_tokens > 0 else None
        with self._lock:
            self._snapshot = _BM25IndexSnapshot(bm25=bm25, chunks=tuple(indexed_chunks))

    def search_bm25(self, query: str, top_k: int) -> list[RetrievalResult]:
        """Search indexed chunks using BM25 keyword matching."""
        clean_query = query.strip() if query else ""
        if not clean_query:
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}.")

        query_tokens = tokenize(clean_query)
        if not query_tokens:
            return []

        with self._lock:
            snapshot = self._snapshot

        if snapshot.bm25 is None or not snapshot.chunks:
            return []

        raw_scores = snapshot.bm25.get_scores(query_tokens)
        query_token_set = frozenset(query_tokens)

        matched: list[tuple[float, _IndexedChunk]] = []
        for chunk, raw_score in zip(snapshot.chunks, raw_scores, strict=True):
            # Skip chunks with zero overlapping query tokens so non-matching queries return [].
            if query_token_set.isdisjoint(chunk.token_set):
                continue
            matched.append((float(raw_score), chunk))

        if not matched:
            return []

        matched.sort(
            key=lambda item: (
                -item[0],
                item[1].document_id,
                item[1].chunk_index if item[1].chunk_index is not None else 0,
                item[1].chunk_id,
            )
        )

        results: list[RetrievalResult] = []
        for rank_idx, (score_val, chunk) in enumerate(matched[:top_k], start=1):
            results.append(
                RetrievalResult(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    text=chunk.text,
                    rank=rank_idx,
                    score=score_val,
                    score_type="bm25",
                )
            )
        return results
