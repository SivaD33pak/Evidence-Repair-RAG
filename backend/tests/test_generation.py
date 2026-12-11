"""Unit tests for Phase 3 RAG prompting, citations, Ollama integration, and fallback."""

import json

import httpx
import pytest

from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.generation_service import (
    GenerationService,
    build_rag_prompt,
    build_source_citations,
    format_citation_text,
)
from backend.app.services.reranking_service import RerankingService
from backend.app.services.retrieval_service import (
    BaseRetriever,
    InvalidStrategyError,
    RetrievalService,
)


class _StubRetriever(BaseRetriever):
    """In-memory stub retriever returning deterministic passages."""

    def __init__(self, results: list[RetrievalResult]) -> None:
        self._results = results

    @property
    def strategy_name(self) -> str:
        return "vector"

    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        return self._results[:top_k]


def _sample_results() -> list[RetrievalResult]:
    return [
        RetrievalResult(
            chunk_id="doc_pdf_chunk_0000",
            document_id="doc_pdf",
            document_name="placement_policy.pdf",
            chunk_index=0,
            page_number=4,
            text="Placement eligibility requires a minimum 7.0 CGPA and zero active backlogs.",
            rank=1,
            score=0.92,
            score_type="cosine_similarity",
        ),
        RetrievalResult(
            chunk_id="doc_txt_chunk_0001",
            document_id="doc_txt",
            document_name="notes.txt",
            chunk_index=1,
            page_number=None,
            text="Pre-placement talks are announced one week in advance.",
            rank=2,
            score=0.61,
            score_type="cosine_similarity",
        ),
    ]


def _make_generation_service(
    results: list[RetrievalResult],
    transport: httpx.BaseTransport,
    model_name: str = "llama3.2",
) -> GenerationService:
    retrieval_service = RetrievalService(retrievers={"vector": _StubRetriever(results)})
    client = httpx.Client(transport=transport)
    return GenerationService(
        retrieval_service=retrieval_service,
        ollama_base_url="http://localhost:11434",
        ollama_model=model_name,
        timeout_seconds=15.0,
        http_client=client,
    )


def test_format_citation_text_pdf_and_txt() -> None:
    """Citations must format PDF pages numerically and TXT pages as N/A."""
    pdf_result, txt_result = _sample_results()

    assert (
        format_citation_text(pdf_result)
        == "Source: placement_policy.pdf, page 4, chunk doc_pdf_chunk_0000"
    )
    assert (
        format_citation_text(txt_result)
        == "Source: notes.txt, page N/A, chunk doc_txt_chunk_0001"
    )

    citations = build_source_citations([pdf_result, txt_result])
    assert [c.chunk_id for c in citations] == ["doc_pdf_chunk_0000", "doc_txt_chunk_0001"]
    assert citations[0].page_number == 4
    assert citations[1].page_number is None


def test_build_rag_prompt_includes_grounding_rules_and_chunk_metadata() -> None:
    """Prompt must enforce context-only grounding, uncertainty notice, and source labels."""
    results = _sample_results()
    system_prompt, user_prompt = build_rag_prompt(
        "What is the placement eligibility requirement?",
        results,
    )

    assert "ONLY the supplied context" in system_prompt
    assert "Do NOT invent" in system_prompt
    assert "explicitly say so" in system_prompt
    assert "Cite the source chunks" in system_prompt
    assert "distinguish confirmed facts from uncertainty" in system_prompt

    assert "[1] Source: placement_policy.pdf, page 4, chunk doc_pdf_chunk_0000" in user_prompt
    assert "[2] Source: notes.txt, page N/A, chunk doc_txt_chunk_0001" in user_prompt
    assert "Question: What is the placement eligibility requirement?" in user_prompt


def test_generate_answer_with_mocked_ollama_success() -> None:
    """Valid Ollama chat response should return grounded answer, model name, and citations."""
    captured_request: dict[str, object] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_request["url"] = str(request.url)
        captured_request["json"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": "llama3.2",
                "message": {
                    "role": "assistant",
                    "content": (
                        "Students need at least a 7.0 CGPA with zero active backlogs "
                        "[doc_pdf_chunk_0000]."
                    ),
                },
            },
        )

    service = _make_generation_service(_sample_results(), httpx.MockTransport(_handler))
    response = service.generate_answer("What is the placement eligibility requirement?", top_k=2)

    assert captured_request["url"] == "http://localhost:11434/api/chat"
    sent_body = captured_request["json"]
    assert isinstance(sent_body, dict)
    assert sent_body["model"] == "llama3.2"
    assert sent_body["stream"] is False
    assert len(sent_body["messages"]) == 2

    assert "7.0 CGPA" in response.answer
    assert response.generation_model == "llama3.2"
    assert response.fallback_used is False
    assert response.error_message is None
    assert response.notice is None
    assert len(response.sources) == 2
    assert (
        response.sources[0].citation_text
        == "Source: placement_policy.pdf, page 4, chunk doc_pdf_chunk_0000"
    )
    assert response.sources[1].page_number is None
    assert len(response.retrieval_results) == 2


@pytest.mark.parametrize(
    ("transport_fn", "expected_error_fragment"),
    [
        (
            lambda _req: (_ for _ in ()).throw(httpx.ConnectError("connection refused")),
            "Could not connect to Ollama",
        ),
        (
            lambda _req: (_ for _ in ()).throw(httpx.ReadTimeout("timed out")),
            "timed out",
        ),
        (
            lambda _req: httpx.Response(404, json={"error": "model 'llama3.2' not found"}),
            "model 'llama3.2' not found",
        ),
        (
            lambda _req: httpx.Response(200, content=b"not-json"),
            "invalid JSON",
        ),
        (
            lambda _req: httpx.Response(
                200,
                json={"model": "llama3.2", "message": {"content": ""}},
            ),
            "empty answer",
        ),
    ],
)
def test_generate_answer_ollama_failures_use_transparent_fallback(
    transport_fn,
    expected_error_fragment: str,
) -> None:
    """Ollama errors must never masquerade as LLM answers and must support fallback modes."""
    results = _sample_results()

    service_with_fallback = _make_generation_service(
        results, httpx.MockTransport(transport_fn)
    )
    fallback_resp = service_with_fallback.generate_answer(
        "What is the placement eligibility requirement?",
        use_extractive_fallback=True,
    )
    assert fallback_resp.fallback_used is True
    assert fallback_resp.generation_model == "extractive_fallback"
    assert fallback_resp.error_message is not None
    assert expected_error_fragment in fallback_resp.error_message
    assert fallback_resp.notice is not None
    assert "[Extractive Fallback - Ollama Unavailable]" in fallback_resp.answer
    assert results[0].text in fallback_resp.answer
    assert len(fallback_resp.sources) == 2
    assert len(fallback_resp.retrieval_results) == 2

    service_no_fallback = _make_generation_service(
        results, httpx.MockTransport(transport_fn)
    )
    no_fallback_resp = service_no_fallback.generate_answer(
        "What is the placement eligibility requirement?",
        use_extractive_fallback=False,
    )
    assert no_fallback_resp.fallback_used is False
    assert no_fallback_resp.generation_model == "unavailable"
    assert no_fallback_resp.answer == ""
    assert no_fallback_resp.error_message is not None
    assert expected_error_fragment in no_fallback_resp.error_message
    assert len(no_fallback_resp.sources) == 2
    assert len(no_fallback_resp.retrieval_results) == 2


def test_generate_answer_empty_retrieval_skips_ollama() -> None:
    """Empty retrieval must not call Ollama and must clearly report no indexed context."""
    called = False

    def _fail_if_called(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"message": {"content": "should not run"}})

    service = _make_generation_service([], httpx.MockTransport(_fail_if_called))
    response = service.generate_answer("What is the placement policy?")

    assert called is False
    assert response.generation_model == "unavailable"
    assert response.fallback_used is False
    assert response.sources == []
    assert response.retrieval_results == []
    assert "No relevant passages were found" in response.answer
    assert response.notice is not None


def test_generate_answer_rejects_blank_query_and_invalid_strategy() -> None:
    """Blank queries and unregistered retrieval strategies must raise explicit errors."""
    service = _make_generation_service(
        _sample_results(),
        httpx.MockTransport(lambda _req: httpx.Response(200)),
    )

    with pytest.raises(ValueError, match="Query must not be empty"):
        service.generate_answer("   ")

    with pytest.raises(InvalidStrategyError, match="Unsupported retrieval strategy"):
        service.generate_answer("What is the placement rule?", strategy="bm25")


def test_generate_answer_uses_reranked_context_when_enabled() -> None:
    """When rerank=True, RAG prompt and citations must follow the reranked order."""
    captured_user_prompt: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        captured_user_prompt.append(payload["messages"][1]["content"])
        return httpx.Response(
            200,
            json={
                "model": "llama3.2",
                "message": {
                    "role": "assistant",
                    "content": "Pre-placement talks are 1 week prior.",
                },
            },
        )

    reranker = RerankingService(
        model_name="test-reranker",
        model=type(
            "_FlipScore",
            (),
            {"predict": lambda _self, pairs: [0.2 if "CGPA" in p[1] else 3.9 for p in pairs]},
        )(),
    )
    retrieval_service = RetrievalService(
        retrievers={"vector": _StubRetriever(_sample_results())},
        reranking_service=reranker,
    )
    service = GenerationService(
        retrieval_service=retrieval_service,
        ollama_base_url="http://localhost:11434",
        ollama_model="llama3.2",
        timeout_seconds=15.0,
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )

    response = service.generate_answer(
        "When are pre-placement talks announced?",
        top_k=1,
        rerank=True,
        initial_top_k=2,
    )

    assert response.reranked is True
    assert response.reranker_model == "test-reranker"
    assert len(response.retrieval_results) == 1
    assert response.retrieval_results[0].chunk_id == "doc_txt_chunk_0001"
    assert response.retrieval_results[0].original_rank == 2
    assert response.retrieval_results[0].reranker_score == 3.9
    assert response.sources[0].chunk_id == "doc_txt_chunk_0001"
    assert "doc_txt_chunk_0001" in captured_user_prompt[0]
    assert "doc_pdf_chunk_0000" not in captured_user_prompt[0]
