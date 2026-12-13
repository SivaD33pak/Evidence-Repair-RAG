"""Unit tests for document ingestion validation, path safety, and rollback cleanup."""

from pathlib import Path

import pymupdf
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from backend.app.config import Settings
from backend.app.database import Base
from backend.app.models.chunk import Chunk
from backend.app.models.document import Document
from backend.app.services import document_service
from backend.app.services.embedding_service import EmbeddingError, EmbeddingService
from backend.app.services.ingestion_service import (
    EmptyFileError,
    TextExtractionError,
    UnsupportedFileError,
    delete_stored_file,
    extract_text_segments,
    sanitize_filename,
    validate_extension,
)
from backend.app.services.vector_store import VectorStore, VectorStoreError


class _DummyEmbedderModel:
    """Minimal deterministic embedding model for ingestion unit tests."""

    def get_sentence_embedding_dimension(self) -> int:
        return 3

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> list[list[float]]:
        return [[0.6, 0.8, 0.0] for _ in texts]


class _FailingEmbedderModel:
    """Embedding model stand-in that raises during inference."""

    def get_sentence_embedding_dimension(self) -> int:
        return 3

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> list[list[float]]:
        raise RuntimeError("simulated embedder failure")


class _FailingVectorStore(VectorStore):
    """VectorStore stand-in that fails on upsert to verify rollback cleanup."""

    def add_chunks(self, chunks, embeddings) -> None:  # type: ignore[override]
        raise VectorStoreError("simulated Chroma write failure")


def test_sanitize_filename_strips_posix_and_windows_traversal() -> None:
    """Path traversal prefixes on POSIX and Windows must be stripped cleanly."""
    assert sanitize_filename("../../etc/policy.txt") == "policy.txt"
    assert sanitize_filename(r"..\..\secret\handbook.pdf") == "handbook.pdf"

    for bad_name in ("", "   ", ".", "..", "/..", "\\.."):
        with pytest.raises(UnsupportedFileError):
            sanitize_filename(bad_name)

    with pytest.raises(UnsupportedFileError):
        validate_extension("no_extension")


def test_extract_text_segments_rejects_corrupt_blank_and_non_utf8(tmp_path: Path) -> None:
    """Corrupt PDFs, blank/image-only PDFs, whitespace TXTs, and bad UTF-8 must fail."""
    bad_utf8 = tmp_path / "bad.txt"
    bad_utf8.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(TextExtractionError, match="UTF-8"):
        extract_text_segments(bad_utf8, "txt")

    ws_txt = tmp_path / "blank.txt"
    ws_txt.write_text("   \n\t  ", encoding="utf-8")
    with pytest.raises(EmptyFileError, match="no readable text"):
        extract_text_segments(ws_txt, "txt")

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4-not-a-valid-pdf-stream")
    with pytest.raises(TextExtractionError, match="Failed to read PDF"):
        extract_text_segments(corrupt_pdf, "pdf")

    blank_pdf_doc = pymupdf.open()
    blank_pdf_doc.new_page()
    blank_pdf = tmp_path / "blank.pdf"
    blank_pdf.write_bytes(blank_pdf_doc.tobytes())
    blank_pdf_doc.close()
    with pytest.raises(EmptyFileError, match="no extractable text"):
        extract_text_segments(blank_pdf, "pdf")


def test_ingest_document_rolls_back_db_and_cleans_disk_on_failure(tmp_path: Path) -> None:
    """Failed embedding or vector indexing must leave zero DB rows, vectors, or files."""
    upload_dir = tmp_path / "uploads"
    chroma_dir = tmp_path / "chroma"
    db_path = tmp_path / "rollback.db"

    settings = Settings(
        database_url=f"sqlite:///{db_path}",
        upload_directory=str(upload_dir),
        vector_database_path=str(chroma_dir),
        chroma_collection_name="rollback_test",
    )
    settings.ensure_directories()

    engine = create_engine(settings.database_url, connect_args={"check_same_thread": False})
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    try:
        with SessionLocal() as db:
            failing_embedder = EmbeddingService(
                model_name="failing-embedder",
                model=_FailingEmbedderModel(),
            )
            store = VectorStore(
                persist_directory=chroma_dir,
                collection_name=settings.chroma_collection_name,
            )
            with pytest.raises(EmbeddingError):
                document_service.ingest_document(
                    db=db,
                    filename="policy.txt",
                    file_bytes=b"Placement eligibility requires 7.0 CGPA.",
                    settings=settings,
                    embedding_service=failing_embedder,
                    vector_store=store,
                )

            assert db.scalar(select(func.count(Document.id))) == 0
            assert db.scalar(select(func.count(Chunk.id))) == 0
            assert store.count() == 0
            assert list(upload_dir.iterdir()) == []

            ok_embedder = EmbeddingService(
                model_name="ok-embedder",
                model=_DummyEmbedderModel(),
            )
            failing_store = _FailingVectorStore(
                persist_directory=chroma_dir,
                collection_name=settings.chroma_collection_name,
            )
            with pytest.raises(VectorStoreError):
                document_service.ingest_document(
                    db=db,
                    filename="policy2.txt",
                    file_bytes=b"Library allows five books.",
                    settings=settings,
                    embedding_service=ok_embedder,
                    vector_store=failing_store,
                )

            assert db.scalar(select(func.count(Document.id))) == 0
            assert db.scalar(select(func.count(Chunk.id))) == 0
            assert list(upload_dir.iterdir()) == []
    finally:
        engine.dispose()


def test_delete_stored_file_refuses_paths_outside_upload_dir(tmp_path: Path) -> None:
    """delete_stored_file must never delete files outside the configured upload directory."""
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True)
    outside_file = tmp_path / "keep_me.txt"
    outside_file.write_text("do not delete", encoding="utf-8")

    delete_stored_file(outside_file, upload_dir)
    assert outside_file.exists()
