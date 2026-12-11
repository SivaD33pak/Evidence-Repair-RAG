"""Dense embedding service backed by Sentence-Transformers."""

import logging
import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from backend.app.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Raised when embedding model loading, inference, or validation fails."""


@lru_cache(maxsize=4)
def _load_sentence_transformer(model_name: str) -> Any:
    """Load and cache a SentenceTransformer model once per model name."""
    try:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model: %s", model_name)
        return SentenceTransformer(model_name)
    except Exception as exc:
        raise EmbeddingError(
            f"Failed to load embedding model '{model_name}': {exc}"
        ) from exc


def _to_normalized_float_vectors(
    raw_vectors: Any,
    expected_count: int,
    expected_dimension: int | None = None,
) -> list[list[float]]:
    """Convert raw model output into L2-normalized Python float lists and validate shape."""
    if hasattr(raw_vectors, "tolist"):
        raw_list = raw_vectors.tolist()
    else:
        raw_list = list(raw_vectors)

    if len(raw_list) != expected_count:
        raise EmbeddingError(
            f"Expected {expected_count} embedding vectors, got {len(raw_list)}."
        )

    normalized_vectors: list[list[float]] = []
    detected_dim = expected_dimension

    for idx, vec in enumerate(raw_list):
        if not isinstance(vec, Sequence) or isinstance(vec, (str, bytes)):
            raise EmbeddingError(f"Embedding at index {idx} is not a numeric sequence.")

        float_vec = [float(val) for val in vec]
        if not float_vec:
            raise EmbeddingError(f"Embedding at index {idx} is empty.")

        if detected_dim is None:
            detected_dim = len(float_vec)
        elif len(float_vec) != detected_dim:
            raise EmbeddingError(
                f"Inconsistent embedding dimension at index {idx}: "
                f"expected {detected_dim}, got {len(float_vec)}."
            )

        if not all(math.isfinite(val) for val in float_vec):
            raise EmbeddingError(f"Embedding at index {idx} contains non-finite values.")

        norm = math.sqrt(sum(val * val for val in float_vec))
        if norm == 0.0:
            raise EmbeddingError(f"Embedding at index {idx} has zero norm.")

        if abs(norm - 1.0) > 1e-5:
            float_vec = [val / norm for val in float_vec]

        normalized_vectors.append(float_vec)

    return normalized_vectors


class EmbeddingService:
    """Generates normalized dense embeddings for document chunks and queries.

    Cosine similarity is used for vector search, so all output vectors are L2-normalized
    (unit length). Models are cached once per model name via ``_load_sentence_transformer``
    and are never silently substituted on failure.
    """

    def __init__(self, model_name: str | None = None, model: Any | None = None) -> None:
        settings = get_settings()
        resolved_name = settings.embedding_model if model_name is None else model_name
        if not resolved_name or not resolved_name.strip():
            raise EmbeddingError("Embedding model name must not be empty.")

        self.model_name = resolved_name.strip()
        self._injected_model = model

    def _get_model(self) -> Any:
        """Return the injected test model or the cached SentenceTransformer instance."""
        if self._injected_model is not None:
            return self._injected_model
        return _load_sentence_transformer(self.model_name)

    @property
    def embedding_dimension(self) -> int | None:
        """Return the expected embedding dimension reported by the model, if available."""
        model = self._get_model()
        getter = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension", None
        )
        if not callable(getter):
            return None

        dim = getter()
        if not isinstance(dim, int) or dim <= 0:
            raise EmbeddingError(
                f"Model '{self.model_name}' reported invalid embedding dimension: {dim!r}."
            )
        return dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a non-empty list of non-blank document chunk texts."""
        if not texts:
            raise ValueError("Input texts must not be empty.")
        if any(not text or not text.strip() for text in texts):
            raise ValueError("All input texts for embedding must be non-empty.")

        model = self._get_model()
        expected_dim = self.embedding_dimension
        try:
            raw_embeddings = model.encode(texts, normalize_embeddings=True)
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to embed {len(texts)} document chunk(s) with '{self.model_name}': {exc}"
            ) from exc

        return _to_normalized_float_vectors(
            raw_vectors=raw_embeddings,
            expected_count=len(texts),
            expected_dimension=expected_dim,
        )

    def embed_query(self, query: str) -> list[float]:
        """Embed a single non-blank search query into a normalized vector."""
        if not query or not query.strip():
            raise ValueError("Query text must not be empty.")

        model = self._get_model()
        expected_dim = self.embedding_dimension
        try:
            raw_embeddings = model.encode([query], normalize_embeddings=True)
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to embed query with '{self.model_name}': {exc}"
            ) from exc

        vectors = _to_normalized_float_vectors(
            raw_vectors=raw_embeddings,
            expected_count=1,
            expected_dimension=expected_dim,
        )
        return vectors[0]
