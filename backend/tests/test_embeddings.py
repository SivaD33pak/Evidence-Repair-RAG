"""Unit tests for Sentence-Transformers EmbeddingService."""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backend.app.config import get_settings
from backend.app.services.embedding_service import (
    EmbeddingError,
    EmbeddingService,
    _load_sentence_transformer,
)


class _FakeSentenceTransformer:
    """Deterministic in-memory stand-in for SentenceTransformer."""

    def __init__(self, dimension: int = 4, raw_vector: list[float] | None = None) -> None:
        self._dimension = dimension
        self._raw_vector = raw_vector

    def get_sentence_embedding_dimension(self) -> int:
        return self._dimension

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> list[list[float]]:
        if self._raw_vector is not None:
            return [list(self._raw_vector) for _ in texts]
        return [[3.0, 4.0, 0.0, 0.0] for _ in texts]


def test_default_embedding_model_matches_spec() -> None:
    """Default EMBEDDING_MODEL should match sentence-transformers/all-MiniLM-L6-v2."""
    assert get_settings().embedding_model == "sentence-transformers/all-MiniLM-L6-v2"


def test_embedding_model_is_cached_and_loaded_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated EmbeddingService calls for the same model must load it only once."""
    _load_sentence_transformer.cache_clear()
    fake_instance = _FakeSentenceTransformer(dimension=4)
    constructor_mock = MagicMock(return_value=fake_instance)

    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", constructor_mock)

    svc_a = EmbeddingService(model_name="mock-model-v1")
    svc_b = EmbeddingService(model_name="mock-model-v1")

    doc_vecs = svc_a.embed_documents(["hello world"])
    query_vec = svc_b.embed_query("hello")

    assert constructor_mock.call_count == 1
    assert len(doc_vecs[0]) == 4
    assert len(query_vec) == 4
    _load_sentence_transformer.cache_clear()


def test_embed_documents_and_query_return_normalized_python_floats() -> None:
    """Outputs must be Python float lists normalized to unit L2 length."""
    service = EmbeddingService(
        model_name="fake-model",
        model=_FakeSentenceTransformer(dimension=4, raw_vector=[3.0, 4.0, 0.0, 0.0]),
    )

    doc_vecs = service.embed_documents(["chunk one", "chunk two"])
    query_vec = service.embed_query("search query")

    assert isinstance(doc_vecs, list)
    assert len(doc_vecs) == 2
    for vec in doc_vecs:
        assert isinstance(vec, list)
        assert all(isinstance(v, float) for v in vec)
        assert len(vec) == 4
        norm = math.sqrt(sum(v * v for v in vec))
        assert norm == pytest.approx(1.0, abs=1e-5)

    assert isinstance(query_vec, list)
    assert len(query_vec) == 4
    assert math.sqrt(sum(v * v for v in query_vec)) == pytest.approx(1.0, abs=1e-5)


def test_embedding_dimension_mismatch_raises_error() -> None:
    """Mismatched vector dimensions vs model metadata must raise EmbeddingError."""
    bad_model = _FakeSentenceTransformer(dimension=8, raw_vector=[1.0, 0.0, 0.0, 0.0])
    service = EmbeddingService(model_name="bad-dim-model", model=bad_model)

    with pytest.raises(EmbeddingError, match="expected 8, got 4"):
        service.embed_query("test query")


def test_inconsistent_batch_dimensions_raise_error() -> None:
    """Vectors of differing lengths within one batch must raise EmbeddingError."""
    inconsistent_model = SimpleNamespace(
        encode=lambda texts, normalize_embeddings=True: [[1.0, 0.0], [1.0, 0.0, 0.0]]
    )
    service = EmbeddingService(model_name="inconsistent-model", model=inconsistent_model)

    with pytest.raises(EmbeddingError, match="Inconsistent embedding dimension"):
        service.embed_documents(["first", "second"])


@pytest.mark.parametrize("bad_texts", [[], ["   "], ["valid", ""]])
def test_embed_documents_rejects_empty_inputs(bad_texts: list[str]) -> None:
    """Empty document list or blank text items must raise ValueError."""
    service = EmbeddingService(model_name="fake", model=_FakeSentenceTransformer())
    with pytest.raises(ValueError):
        service.embed_documents(bad_texts)


@pytest.mark.parametrize("bad_query", ["", "   \n\t  "])
def test_embed_query_rejects_blank_query(bad_query: str) -> None:
    """Empty or whitespace-only queries must raise ValueError."""
    service = EmbeddingService(model_name="fake", model=_FakeSentenceTransformer())
    with pytest.raises(ValueError):
        service.embed_query(bad_query)


def test_model_load_failure_raises_explicit_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Model loading failure must raise EmbeddingError without silent fallback."""
    _load_sentence_transformer.cache_clear()

    import sentence_transformers

    monkeypatch.setattr(
        sentence_transformers,
        "SentenceTransformer",
        MagicMock(side_effect=RuntimeError("offline cache miss")),
    )

    service = EmbeddingService(model_name="missing-org/missing-model")
    with pytest.raises(EmbeddingError, match="missing-org/missing-model"):
        service.embed_query("test")
    _load_sentence_transformer.cache_clear()


def test_inference_failure_raises_embedding_error() -> None:
    """Model inference exceptions must surface as EmbeddingError."""
    failing_model = SimpleNamespace(
        get_sentence_embedding_dimension=lambda: 4,
        encode=MagicMock(side_effect=RuntimeError("CUDA OOM")),
    )
    service = EmbeddingService(model_name="failing-model", model=failing_model)

    with pytest.raises(EmbeddingError, match="CUDA OOM"):
        service.embed_documents(["some text"])
