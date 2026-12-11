"""Unit tests for the independent character-based chunking service."""

import pytest

from backend.app.services.chunking_service import (
    TextSegment,
    chunk_segments,
    chunk_text,
)


def test_chunk_text_respects_size_and_overlap() -> None:
    """Chunks should obey chunk_size, overlap, sequential index, and metadata."""
    text = "".join(str(i % 10) for i in range(120))
    chunks = chunk_text(
        text=text,
        document_id="doc_001",
        document_name="sample.txt",
        page_number=None,
        chunk_size=50,
        chunk_overlap=10,
    )

    assert len(chunks) == 3
    assert all(len(c.text) <= 50 for c in chunks)
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    assert len({c.chunk_id for c in chunks}) == 3
    assert all(c.document_id == "doc_001" for c in chunks)
    assert all(c.document_name == "sample.txt" for c in chunks)
    assert all(c.page_number is None for c in chunks)
    assert chunks[0].text[-10:] == chunks[1].text[:10]
    assert chunks[1].text[-10:] == chunks[2].text[:10]


def test_chunk_text_exact_fit_does_not_emit_duplicate_tail() -> None:
    """Text fitting inside one chunk_size should produce exactly one chunk."""
    text = "a" * 50
    chunks = chunk_text(
        text=text,
        document_id="doc_002",
        document_name="exact.txt",
        chunk_size=50,
        chunk_overlap=10,
    )

    assert len(chunks) == 1
    assert chunks[0].text == text


def test_chunk_segments_preserves_pdf_page_numbers_and_skips_empty_pages() -> None:
    """PDF page numbers should be preserved and sequential chunk_index maintained."""
    segments = [
        TextSegment(page_number=1, text="A" * 60),
        TextSegment(page_number=2, text="   \n\t  "),
        TextSegment(page_number=3, text="B" * 35),
    ]
    chunks = chunk_segments(
        segments=segments,
        document_id="doc_pdf",
        document_name="policy.pdf",
        chunk_size=40,
        chunk_overlap=10,
    )

    assert len(chunks) == 3
    assert [c.page_number for c in chunks] == [1, 1, 3]
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    assert all(c.text.strip() for c in chunks)


def test_chunk_segments_does_not_discard_text() -> None:
    """Every extracted token across pages should be present in the resulting chunks."""
    segments = [
        TextSegment(page_number=1, text="alpha beta gamma delta epsilon"),
        TextSegment(page_number=2, text="zeta eta theta iota kappa"),
    ]
    chunks = chunk_segments(
        segments=segments,
        document_id="doc_tokens",
        document_name="tokens.pdf",
        chunk_size=15,
        chunk_overlap=5,
    )

    combined = " ".join(c.text for c in chunks)
    expected_tokens = [
        "alpha", "beta", "gamma", "delta", "epsilon",
        "zeta", "eta", "theta", "iota", "kappa",
    ]
    for token in expected_tokens:
        assert token in combined


def test_chunk_no_empty_or_whitespace_chunks() -> None:
    """Whitespace-only windows should be skipped while preserving surrounding text."""
    text = ("X" * 10) + (" " * 30) + ("Y" * 10)
    chunks = chunk_text(
        text=text,
        document_id="doc_ws",
        document_name="spaces.txt",
        chunk_size=20,
        chunk_overlap=5,
    )

    assert all(c.text.strip() for c in chunks)
    combined = "".join(c.text for c in chunks)
    assert "X" * 10 in combined
    assert "Y" * 10 in combined


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-10, 0),
        (50, -1),
        (50, 50),
        (50, 60),
    ],
)
def test_chunk_validation_errors(chunk_size: int, chunk_overlap: int) -> None:
    """Invalid chunk_size or chunk_overlap should raise ValueError."""
    with pytest.raises(ValueError):
        chunk_text(
            text="Valid text",
            document_id="doc_err",
            document_name="err.txt",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


def test_chunk_empty_text_raises_value_error() -> None:
    """Empty or whitespace-only text should raise ValueError."""
    with pytest.raises(ValueError):
        chunk_text(
            text="   \n  ",
            document_id="doc_empty",
            document_name="empty.txt",
            chunk_size=50,
            chunk_overlap=10,
        )
