"""Unit tests for Phase 4 Cross-Encoder reranking and RetrievalService integration."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backend.app.config import Settings, get_settings
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.reranking_service import (
    RerankingError,
    RerankingService,
    _load_cross_encoder,
)
from backend.app.services.retrieval_service import BaseRetriever, RetrievalService


class _ScoreMapCrossEncoder:
    """Deterministic CrossEncoder stand-in scoring passage text by keyword map."""

    def __init__(self, scores_by_substring: dict[str, float]) -> None:
        self._scores = scores_by_substring
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.calls.append(pairs)
        results: list[float] = []
        for _query, passage in pairs:
            matched = 0.0
            for key, score in self._scores.items():
                if key in passage:
                    matched = score
                    break
            results.append(matched)
        return results


class _StubRetriever(BaseRetriever):
    """Stub retriever recording requested top_k and returning deterministic candidates."""

    def __init__(self, results: list[RetrievalResult]) -> None:
        self._results = results
        self.requested_top_k: list[int] = []

    @property
    def strategy_name(self) -> str:
        return "vector"

    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        self.requested_top_k.append(top_k)
        return self._results[:top_k]


def _sample_candidates() -> list[RetrievalResult]:
    return [
        RetrievalResult(
            chunk_id="chunk_a",
            document_id="doc_pdf",
            document_name="policy.pdf",
            chunk_index=0,
            page_number=2,
            text="Alpha general campus overview.",
            rank=1,
            score=0.91,
            score_type="cosine_similarity",
        ),
        RetrievalResult(
            chunk_id="chunk_b",
            document_id="doc_txt",
            document_name="notes.txt",
            chunk_index=1,
            page_number=None,
            text="Beta exact placement CGPA rule is 7.0.",
            rank=2,
            score=0.72,
            score_type="cosine_similarity",
        ),
        RetrievalResult(
            chunk_id="chunk_c",
            document_id="doc_pdf",
            document_name="policy.pdf",
            chunk_index=2,
            page_number=5,
            text="Gamma backlog exemption details.",
            rank=3,
            score=0.55,
            score_type="cosine_similarity",
        ),
    ]


def test_default_reranker_settings_match_spec() -> None:
    """Default reranker model and Phase 4 top-k parameters must match spec."""
    current = get_settings()
    assert current.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert current.initial_retrieval_top_k == 20
    assert current.rerank_candidates == 20
    assert current.final_top_k == 5
    assert current.reranking_enabled is False

    with pytest.raises(ValueError):
        Settings(initial_retrieval_top_k=0)
    with pytest.raises(ValueError):
        Settings(rerank_candidates=0)
    with pytest.raises(ValueError):
        Settings(final_top_k=0)


def test_cross_encoder_is_cached_and_loaded_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated RerankingService calls for one model must load CrossEncoder only once."""
    _load_cross_encoder.cache_clear()
    fake_model = _ScoreMapCrossEncoder({"Alpha": 0.2, "Beta": 2.5, "Gamma": 1.1})
    constructor_mock = MagicMock(return_value=fake_model)

    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", constructor_mock)

    svc_a = RerankingService(model_name="mock-cross-encoder-v1")
    svc_b = RerankingService(model_name="mock-cross-encoder-v1")

    candidates = _sample_candidates()
    svc_a.rerank("placement CGPA", candidates, top_k=2)
    svc_b.rerank("placement CGPA", candidates, top_k=2)

    assert constructor_mock.call_count == 1
    _load_cross_encoder.cache_clear()


def test_rerank_reorders_preserves_original_ranks_scores_and_metadata() -> None:
    """Reranking must reorder descending, preserve original values/metadata, and not mutate."""
    candidates = _sample_candidates()
    original_snapshot = [c.model_copy() for c in candidates]

    fake_model = _ScoreMapCrossEncoder({"Alpha": -1.2, "Beta": 4.8, "Gamma": 1.7})
    service = RerankingService(model_name="fake-reranker", model=fake_model)

    reranked = service.rerank("What is the placement CGPA?", candidates, top_k=3)

    assert [r.chunk_id for r in reranked] == ["chunk_b", "chunk_c", "chunk_a"]
    assert [r.rank for r in reranked] == [1, 2, 3]
    assert [r.original_rank for r in reranked] == [2, 3, 1]
    assert [r.original_score for r in reranked] == [0.72, 0.55, 0.91]
    assert all(r.original_score_type == "cosine_similarity" for r in reranked)
    assert [r.reranker_score for r in reranked] == [4.8, 1.7, -1.2]
    assert [r.score for r in reranked] == [4.8, 1.7, -1.2]
    assert all(r.score_type == "cross_encoder_logit" for r in reranked)
    assert all(r.reranked is True for r in reranked)

    # Verify full source metadata preservation for both TXT (page_number=None) and PDF.
    assert reranked[0].document_id == "doc_txt"
    assert reranked[0].document_name == "notes.txt"
    assert reranked[0].chunk_index == 1
    assert reranked[0].page_number is None
    assert reranked[0].text == "Beta exact placement CGPA rule is 7.0."

    assert reranked[1].document_id == "doc_pdf"
    assert reranked[1].document_name == "policy.pdf"
    assert reranked[1].page_number == 5

    # Input objects must remain unmodified.
    assert candidates == original_snapshot


def test_rerank_tie_breaks_by_original_rank_and_respects_limits() -> None:
    """Ties must break by original_rank and respect both max_candidates and top_k."""
    candidates = _sample_candidates()
    fake_model = _ScoreMapCrossEncoder({"Alpha": 2.0, "Beta": 2.0, "Gamma": 5.0})
    service = RerankingService(
        model_name="fake-reranker",
        model=fake_model,
        default_top_k=2,
        max_candidates=2,
    )

    # max_candidates=2 slices to [chunk_a, chunk_b] before scoring.
    limited = service.rerank("tie query", candidates)
    assert [r.chunk_id for r in limited] == ["chunk_a", "chunk_b"]
    assert [r.original_rank for r in limited] == [1, 2]

    # When all 3 are allowed and top_k=2, Gamma wins and Alpha beats Beta on tie.
    full_service = RerankingService(
        model_name="fake-reranker",
        model=fake_model,
        default_top_k=2,
        max_candidates=10,
    )
    top_two = full_service.rerank("tie query", candidates, top_k=2)
    assert [r.chunk_id for r in top_two] == ["chunk_c", "chunk_a"]


def test_rerank_handles_empty_candidates_without_calling_model() -> None:
    """Empty candidate list must return [] without calling CrossEncoder.predict."""
    predict_mock = MagicMock()
    service = RerankingService(
        model_name="fake-reranker",
        model=SimpleNamespace(predict=predict_mock),
    )

    assert service.rerank("placement policy", []) == []
    predict_mock.assert_not_called()


def test_rerank_validates_inputs_and_raises_on_model_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blank queries, bad top_k, load errors, bad shapes, and NaN scores must fail loudly."""
    service = RerankingService(
        model_name="fake-reranker",
        model=_ScoreMapCrossEncoder({"Alpha": 1.0}),
    )
    candidates = _sample_candidates()[:1]

    with pytest.raises(ValueError, match="Query must not be empty"):
        service.rerank("   ", candidates)

    with pytest.raises(ValueError, match="top_k must be > 0"):
        service.rerank("valid query", candidates, top_k=0)

    bad_length_svc = RerankingService(
        model_name="bad-len",
        model=SimpleNamespace(predict=lambda _pairs: [1.0, 2.0]),
    )
    with pytest.raises(RerankingError, match="Expected 1 reranker score"):
        bad_length_svc.rerank("valid query", candidates)

    nan_svc = RerankingService(
        model_name="nan-model",
        model=SimpleNamespace(predict=lambda _pairs: [float("nan")]),
    )
    with pytest.raises(RerankingError, match="non-finite"):
        nan_svc.rerank("valid query", candidates)

    _load_cross_encoder.cache_clear()
    import sentence_transformers

    monkeypatch.setattr(
        sentence_transformers,
        "CrossEncoder",
        MagicMock(side_effect=RuntimeError("offline weights missing")),
    )
    missing_svc = RerankingService(model_name="missing-org/missing-reranker")
    with pytest.raises(RerankingError, match="missing-org/missing-reranker"):
        missing_svc.rerank("valid query", candidates)
    _load_cross_encoder.cache_clear()


def test_retrieval_service_toggles_reranking_and_fetches_initial_pool() -> None:
    """RetrievalService must fetch initial_top_k when reranking and top_k when disabled."""
    candidates = _sample_candidates()
    stub_retriever = _StubRetriever(candidates)
    reranker = RerankingService(
        model_name="fake-reranker",
        model=_ScoreMapCrossEncoder({"Alpha": 0.1, "Beta": 3.0, "Gamma": 1.5}),
    )
    svc = RetrievalService(retrievers={"vector": stub_retriever}, reranking_service=reranker)

    unreranked = svc.search("placement", strategy="vector", top_k=2, rerank=False)
    assert stub_retriever.requested_top_k[-1] == 2
    assert [r.chunk_id for r in unreranked] == ["chunk_a", "chunk_b"]
    assert all(r.reranked is False for r in unreranked)

    reranked = svc.search(
        "placement",
        strategy="vector",
        top_k=2,
        rerank=True,
        initial_top_k=3,
    )
    assert stub_retriever.requested_top_k[-1] == 3
    assert [r.chunk_id for r in reranked] == ["chunk_b", "chunk_c"]
    assert [r.original_rank for r in reranked] == [2, 3]

    with pytest.raises(ValueError, match="initial_top_k"):
        svc.search("placement", top_k=3, rerank=True, initial_top_k=2)

    svc_no_reranker = RetrievalService(retrievers={"vector": stub_retriever})
    with pytest.raises(RerankingError, match="no RerankingService is configured"):
        svc_no_reranker.search("placement", top_k=2, rerank=True)
