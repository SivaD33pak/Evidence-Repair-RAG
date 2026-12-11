"""Configurable character-based text chunking independent of FastAPI routes."""

from dataclasses import dataclass

from backend.app.config import get_settings


@dataclass(frozen=True)
class TextSegment:
    """Extracted text segment with optional 1-based page number."""

    page_number: int | None
    text: str


@dataclass(frozen=True)
class ChunkData:
    """Chunk output carrying full source metadata."""

    chunk_id: str
    document_id: str
    document_name: str
    chunk_index: int
    page_number: int | None
    text: str


def validate_chunk_config(chunk_size: int, chunk_overlap: int) -> None:
    """Validate chunk_size and chunk_overlap parameters."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}.")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be >= 0, got {chunk_overlap}.")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size})."
        )


def chunk_segments(
    segments: list[TextSegment],
    document_id: str,
    document_name: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[ChunkData]:
    """Split extracted text segments into overlapping character chunks.

    Each non-empty segment is chunked with a sliding window of size ``chunk_size``
    and step ``chunk_size - chunk_overlap`` so no extracted text is discarded and
    page numbers remain accurate.
    """
    settings = get_settings()
    resolved_size = settings.chunk_size if chunk_size is None else chunk_size
    resolved_overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    validate_chunk_config(resolved_size, resolved_overlap)

    step = resolved_size - resolved_overlap
    chunks: list[ChunkData] = []
    chunk_index = 0

    for segment in segments:
        text = segment.text
        if not text.strip():
            continue

        text_length = len(text)
        start = 0
        while start < text_length:
            end = min(start + resolved_size, text_length)
            chunk_slice = text[start:end]
            if chunk_slice.strip():
                chunks.append(
                    ChunkData(
                        chunk_id=f"{document_id}_chunk_{chunk_index:04d}",
                        document_id=document_id,
                        document_name=document_name,
                        chunk_index=chunk_index,
                        page_number=segment.page_number,
                        text=chunk_slice,
                    )
                )
                chunk_index += 1

            if end >= text_length:
                break
            start += step

    if not chunks:
        raise ValueError("Extracted document text produced no non-empty chunks.")

    return chunks


def chunk_text(
    text: str,
    document_id: str,
    document_name: str,
    page_number: int | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[ChunkData]:
    """Convenience helper to chunk a single text string."""
    return chunk_segments(
        segments=[TextSegment(page_number=page_number, text=text)],
        document_id=document_id,
        document_name=document_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
