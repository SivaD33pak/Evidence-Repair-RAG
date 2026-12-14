"""Grounded RAG answer generation service backed by local Ollama with extractive fallback."""

import logging

import httpx

from backend.app.config import get_settings
from backend.app.schemas.generation import GenerationResponse, SourceCitation
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.budget_controller import extract_ollama_token_usage
from backend.app.services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)

RAG_SYSTEM_PROMPT = (
    "You are a careful question-answering assistant. Follow these rules strictly:\n"
    "1. Answer using ONLY the supplied context passages.\n"
    "2. Do NOT invent, assume, or extrapolate unsupported facts.\n"
    "3. If the supplied context does not contain enough information to answer the question, "
    "explicitly say so.\n"
    "4. Cite the source chunks you used (for example, [chunk_id] or "
    "Source: <document_name>, page <page_number>, chunk <chunk_id>).\n"
    "5. Clearly distinguish confirmed facts from uncertainty or missing details."
)


class OllamaUnavailableError(Exception):
    """Raised when Ollama cannot be reached, times out, or returns an invalid response."""


def format_citation_text(result: RetrievalResult) -> str:
    """Format a retrieval result into a human-readable source citation string."""
    page_label = str(result.page_number) if result.page_number is not None else "N/A"
    return f"Source: {result.document_name}, page {page_label}, chunk {result.chunk_id}"


def build_source_citations(results: list[RetrievalResult]) -> list[SourceCitation]:
    """Convert retrieved passages into deduplicated structured SourceCitation objects."""
    citations: list[SourceCitation] = []
    seen_chunk_ids: set[str] = set()

    for result in results:
        if result.chunk_id in seen_chunk_ids:
            continue
        seen_chunk_ids.add(result.chunk_id)
        citations.append(
            SourceCitation(
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                document_name=result.document_name,
                page_number=result.page_number,
                chunk_index=result.chunk_index,
                citation_text=format_citation_text(result),
            )
        )

    return citations


def build_rag_prompt(query: str, retrieval_results: list[RetrievalResult]) -> tuple[str, str]:
    """Construct the system and user prompt strings for grounded RAG generation."""
    context_blocks: list[str] = []
    for idx, result in enumerate(retrieval_results, start=1):
        header = f"[{idx}] {format_citation_text(result)}"
        context_blocks.append(f"{header}\n{result.text}")

    joined_context = "\n\n".join(context_blocks)
    user_prompt = (
        f"Context Passages:\n{joined_context}\n\n"
        f"Question: {query}\n\n"
        "Provide a grounded answer using only the context passages above, and cite the "
        "supporting chunk(s)."
    )
    return RAG_SYSTEM_PROMPT, user_prompt


def _extract_ollama_error_detail(response: httpx.Response) -> str:
    """Extract a readable error message from an Ollama HTTP error response."""
    try:
        payload = response.json()
    except ValueError:
        payload = None

    if isinstance(payload, dict) and payload.get("error"):
        return str(payload["error"])

    body_text = response.text.strip()
    return body_text or response.reason_phrase or "Unknown HTTP error"


def _build_extractive_fallback_answer(
    top_result: RetrievalResult,
    top_citation: SourceCitation,
) -> str:
    """Build a transparent extractive fallback response from the top retrieved chunk."""
    return (
        "[Extractive Fallback - Ollama Unavailable]\n"
        f"{top_result.text}\n\n"
        f"({top_citation.citation_text})"
    )


class GenerationService:
    """Coordinates retrieval, prompt construction, Ollama LLM calls, and extractive fallback."""

    def __init__(
        self,
        retrieval_service: RetrievalService,
        ollama_base_url: str | None = None,
        ollama_model: str | None = None,
        timeout_seconds: float | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        settings = get_settings()
        resolved_url = (
            settings.ollama_base_url if ollama_base_url is None else ollama_base_url
        ).strip().rstrip("/")
        resolved_model = (
            settings.ollama_model if ollama_model is None else ollama_model
        ).strip()
        resolved_timeout = (
            settings.ollama_timeout_seconds if timeout_seconds is None else timeout_seconds
        )

        if not resolved_url:
            raise ValueError("ollama_base_url must not be empty.")
        if not resolved_model:
            raise ValueError("ollama_model must not be empty.")
        if resolved_timeout <= 0:
            raise ValueError(f"timeout_seconds must be > 0, got {resolved_timeout}.")

        self.retrieval_service = retrieval_service
        self.ollama_base_url = resolved_url
        self.ollama_model = resolved_model
        self.timeout_seconds = resolved_timeout
        self._http_client = http_client

    def _call_ollama(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_generation_tokens: int | None = None,
    ) -> tuple[str, str, int | None, int | None]:
        """Send a chat completion request to local Ollama and return answer, model, tokens."""
        endpoint = f"{self.ollama_base_url}/api/chat"
        request_payload: dict[str, object] = {
            "model": self.ollama_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
        }
        if max_generation_tokens is not None and max_generation_tokens > 0:
            request_payload["options"] = {"num_predict": int(max_generation_tokens)}

        try:
            if self._http_client is not None:
                response = self._http_client.post(
                    endpoint,
                    json=request_payload,
                    timeout=self.timeout_seconds,
                )
            else:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    response = client.post(endpoint, json=request_payload)
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise OllamaUnavailableError(
                f"Ollama request timed out after {self.timeout_seconds:g}s at '{endpoint}'."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = _extract_ollama_error_detail(exc.response)
            raise OllamaUnavailableError(
                f"Ollama returned HTTP {exc.response.status_code} at '{endpoint}': {detail}"
            ) from exc
        except httpx.RequestError as exc:
            raise OllamaUnavailableError(
                f"Could not connect to Ollama at '{endpoint}': {exc}"
            ) from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise OllamaUnavailableError(
                f"Ollama returned invalid JSON from '{endpoint}'."
            ) from exc

        if not isinstance(payload, dict):
            raise OllamaUnavailableError("Ollama returned an unexpected response payload.")

        message = payload.get("message")
        answer_text = ""
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            answer_text = message["content"].strip()
        elif isinstance(payload.get("response"), str):
            answer_text = payload["response"].strip()

        if not answer_text:
            raise OllamaUnavailableError("Ollama returned an empty answer.")

        model_used = str(payload.get("model") or self.ollama_model)
        in_tok, out_tok = extract_ollama_token_usage(payload)
        return answer_text, model_used, in_tok, out_tok

    def generate_from_evidence(
        self,
        query: str,
        retrieval_results: list[RetrievalResult],
        *,
        use_extractive_fallback: bool = True,
        allow_llm: bool = True,
        max_generation_tokens: int | None = None,
    ) -> GenerationResponse:
        """Generate a grounded answer from supplied retrieval_results via Ollama or fallback."""
        clean_query = query.strip() if query else ""
        if not clean_query:
            raise ValueError("Query must not be empty.")

        was_reranked = any(result.reranked for result in retrieval_results)
        reranker_model = self.retrieval_service.reranker_model_name if was_reranked else None

        if not retrieval_results:
            return GenerationResponse(
                query=clean_query,
                answer=(
                    "No relevant passages were found in the indexed documents to answer "
                    "this question."
                ),
                sources=[],
                retrieval_results=[],
                generation_model="unavailable",
                fallback_used=False,
                reranked=False,
                reranker_model=None,
                error_message=None,
                notice=(
                    "No indexed passages were retrieved for this query; upload and index "
                    "documents before generating answers."
                ),
            )

        sources = build_source_citations(retrieval_results)
        if not allow_llm:
            if use_extractive_fallback:
                return GenerationResponse(
                    query=clean_query,
                    answer=_build_extractive_fallback_answer(
                        top_result=retrieval_results[0],
                        top_citation=sources[0],
                    ),
                    sources=sources,
                    retrieval_results=retrieval_results,
                    generation_model="extractive_fallback",
                    fallback_used=True,
                    reranked=was_reranked,
                    reranker_model=reranker_model,
                    error_message=None,
                    notice=(
                        "LLM call budget reached; returning an extractive fallback from the "
                        "highest-ranked accepted passage without invoking Ollama."
                    ),
                )
            return GenerationResponse(
                query=clean_query,
                answer="",
                sources=sources,
                retrieval_results=retrieval_results,
                generation_model="unavailable",
                fallback_used=False,
                reranked=was_reranked,
                reranker_model=reranker_model,
                error_message="LLM call budget reached.",
                notice=(
                    "LLM call budget reached and extractive fallback is disabled. "
                    "Inspect accepted evidence passages directly."
                ),
            )

        system_prompt, user_prompt = build_rag_prompt(clean_query, retrieval_results)

        try:
            answer_text, model_used, in_tok, out_tok = self._call_ollama(
                system_prompt,
                user_prompt,
                max_generation_tokens=max_generation_tokens,
            )
            return GenerationResponse(
                query=clean_query,
                answer=answer_text,
                sources=sources,
                retrieval_results=retrieval_results,
                generation_model=model_used,
                fallback_used=False,
                reranked=was_reranked,
                reranker_model=reranker_model,
                error_message=None,
                notice=None,
                input_tokens=in_tok,
                output_tokens=out_tok,
            )
        except OllamaUnavailableError as exc:
            logger.warning("Ollama generation failed for query %r: %s", clean_query, exc)
            if use_extractive_fallback:
                return GenerationResponse(
                    query=clean_query,
                    answer=_build_extractive_fallback_answer(
                        top_result=retrieval_results[0],
                        top_citation=sources[0],
                    ),
                    sources=sources,
                    retrieval_results=retrieval_results,
                    generation_model="extractive_fallback",
                    fallback_used=True,
                    reranked=was_reranked,
                    reranker_model=reranker_model,
                    error_message=str(exc),
                    notice=(
                        "Ollama was unavailable; returning an extractive fallback from the "
                        "highest-ranked retrieved passage instead of an LLM-generated answer."
                    ),
                )

            return GenerationResponse(
                query=clean_query,
                answer="",
                sources=sources,
                retrieval_results=retrieval_results,
                generation_model="unavailable",
                fallback_used=False,
                reranked=was_reranked,
                reranker_model=reranker_model,
                error_message=str(exc),
                notice=(
                    "Ollama was unavailable and extractive fallback is disabled. "
                    "Inspect retrieval_results for the retrieved source passages."
                ),
            )

    def generate_answer(
        self,
        query: str,
        top_k: int | None = None,
        strategy: str = "vector",
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
        rrf_constant: int | None = None,
        rerank: bool | None = None,
        initial_top_k: int | None = None,
        use_extractive_fallback: bool = True,
    ) -> GenerationResponse:
        """Retrieve relevant passages and generate a grounded answer via Ollama or fallback."""
        clean_query = query.strip() if query else ""
        if not clean_query:
            raise ValueError("Query must not be empty.")

        clean_strategy = strategy.strip() if strategy else ""
        settings = get_settings()
        use_rerank = settings.reranking_enabled if rerank is None else rerank
        default_k = settings.final_top_k if use_rerank else settings.default_top_k
        resolved_top_k = default_k if top_k is None else top_k

        retrieval_results = self.retrieval_service.search(
            query=clean_query,
            strategy=clean_strategy,
            top_k=resolved_top_k,
            rerank=use_rerank,
            initial_top_k=initial_top_k,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
            rrf_constant=rrf_constant,
        )
        return self.generate_from_evidence(
            query=clean_query,
            retrieval_results=retrieval_results,
            use_extractive_fallback=use_extractive_fallback,
            allow_llm=True,
        )
