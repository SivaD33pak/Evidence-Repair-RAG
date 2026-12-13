"""File validation, safe storage, and PDF/TXT text extraction."""

import logging
import re
from pathlib import Path, PurePosixPath
from uuid import uuid4

import pymupdf

from backend.app.services.chunking_service import TextSegment

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]")


class IngestionError(Exception):
    """Base error for document validation and text extraction failures."""


class UnsupportedFileError(IngestionError):
    """Raised when an uploaded file has a missing or unsupported extension."""


class EmptyFileError(IngestionError):
    """Raised when an uploaded file is empty or yields no readable text."""


class TextExtractionError(IngestionError):
    """Raised when a valid extension cannot be decoded or parsed."""


def sanitize_filename(filename: str | None) -> str:
    """Return a safe, single-component filename without directory traversal."""
    if not filename or not filename.strip():
        raise UnsupportedFileError("Uploaded file must have a valid filename.")

    normalized_raw = filename.replace("\\", "/")
    base_name = PurePosixPath(normalized_raw).name.strip()
    if not base_name or base_name in {".", ".."}:
        raise UnsupportedFileError("Uploaded file must have a valid filename.")

    cleaned = _SAFE_FILENAME_RE.sub("_", base_name).strip()
    if not cleaned:
        raise UnsupportedFileError("Uploaded file must have a valid filename.")
    return cleaned


def validate_extension(filename: str) -> str:
    """Validate file extension and return normalized file type ('pdf' or 'txt')."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileError(
            f"Unsupported file type '{ext or 'none'}'. Supported formats: {supported}."
        )
    return ext.lstrip(".")


def build_safe_upload_path(upload_dir: str | Path, document_id: str, safe_filename: str) -> Path:
    """Build a resolved storage path strictly confined inside upload_dir."""
    resolved_dir = Path(upload_dir).resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    target_path = (resolved_dir / f"{document_id}_{safe_filename}").resolve()
    if not target_path.is_relative_to(resolved_dir):
        raise IngestionError("Resolved upload path escapes the configured upload directory.")
    return target_path


def validate_and_store_upload(
    filename: str | None,
    file_bytes: bytes,
    upload_dir: str | Path,
) -> tuple[str, str, str, Path]:
    """Validate uploaded bytes and persist them safely to disk."""
    safe_name = sanitize_filename(filename)
    file_type = validate_extension(safe_name)

    if not file_bytes:
        raise EmptyFileError("Uploaded file is empty (0 bytes).")

    document_id = f"doc_{uuid4().hex[:12]}"
    stored_path = build_safe_upload_path(upload_dir, document_id, safe_name)
    stored_path.write_bytes(file_bytes)
    return document_id, safe_name, file_type, stored_path


def extract_text_segments(file_path: Path, file_type: str) -> tuple[list[TextSegment], int | None]:
    """Extract text segments (per page for PDF, single block for TXT)."""
    if file_type == "txt":
        try:
            text = file_path.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise TextExtractionError(
                "TXT file must be valid UTF-8 encoded text."
            ) from exc

        if not text.strip():
            raise EmptyFileError("Uploaded TXT file contains no readable text.")
        return [TextSegment(page_number=None, text=text)], None

    if file_type == "pdf":
        segments: list[TextSegment] = []
        try:
            pdf_bytes = file_path.read_bytes()
            with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf_doc:
                page_count = len(pdf_doc)
                for page_number, page in enumerate(pdf_doc, start=1):
                    page_text = page.get_text("text")
                    if page_text and page_text.strip():
                        segments.append(
                            TextSegment(page_number=page_number, text=page_text)
                        )
        except EmptyFileError:
            raise
        except Exception as exc:
            raise TextExtractionError(
                f"Failed to read PDF file '{file_path.name}': {exc}"
            ) from exc

        if not segments:
            raise EmptyFileError(
                "Uploaded PDF contains no extractable text (it may be blank or scanned)."
            )
        return segments, page_count

    raise UnsupportedFileError(f"Unsupported file type '{file_type}'.")


def delete_stored_file(file_path: str | Path, upload_dir: str | Path) -> None:
    """Safely delete a stored file if it resides inside upload_dir."""
    resolved_dir = Path(upload_dir).resolve()
    resolved_target = Path(file_path).resolve()

    if not resolved_target.is_relative_to(resolved_dir):
        logger.warning(
            "Refusing to delete file outside upload directory: %s", resolved_target
        )
        return

    if resolved_target.exists():
        resolved_target.unlink()
    else:
        logger.warning("Stored file already missing during cleanup: %s", resolved_target)
