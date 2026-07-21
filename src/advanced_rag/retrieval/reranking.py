"""Voyage reranking adapter."""

from __future__ import annotations

from typing import Any, Protocol

import httpx
import tiktoken
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from advanced_rag.config import Settings
from advanced_rag.http import RateLimiter, RetryableHTTPStatus, raise_for_retryable_status
from advanced_rag.models import SearchHit


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]: ...


class PassthroughReranker:
    """Explicit local/test mode; production CLI uses Voyage when configured."""

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        del query
        selected = [hit.model_copy(deep=True) for hit in hits[:top_k]]
        for rank, hit in enumerate(selected, start=1):
            hit.rank = rank
        return selected


class VoyageReranker:
    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.Client | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self.api_key = settings.require_secret("voyage_api_key")
        self.model = settings.voyage_rerank_model
        self.min_score = settings.min_rerank_score
        self.candidate_limit = settings.voyage_rerank_candidate_limit
        self.token_limit = settings.voyage_rerank_token_limit
        self.max_queue_seconds = settings.voyage_rerank_max_queue_seconds
        self.client = client or httpx.Client(base_url="https://api.voyageai.com/v1", timeout=60)
        self.rate_limiter = rate_limiter or RateLimiter(
            settings.voyage_rerank_requests_per_minute / 60.0
        )
        self.encoding = tiktoken.get_encoding("cl100k_base")

    @retry(
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.NetworkError, RetryableHTTPStatus)
        ),
        stop=stop_after_attempt(4),
        wait=wait_exponential_jitter(initial=0.5, max=8),
        reraise=True,
    )
    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        if not hits:
            return []
        candidates, documents = self._budgeted_candidates(query, hits)
        self.rate_limiter.wait(max_wait_seconds=self.max_queue_seconds)
        response = self.client.post(
            "/rerank",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "query": query,
                "documents": documents,
                "top_k": min(top_k, len(candidates)),
            },
        )
        raise_for_retryable_status(response)
        payload: dict[str, Any] = response.json()
        output: list[SearchHit] = []
        for item in payload.get("data", []):
            score = float(item["relevance_score"])
            if self.min_score is not None and score < self.min_score:
                continue
            candidate_index = int(item["index"])
            if candidate_index < 0 or candidate_index >= len(candidates):
                continue
            hit = candidates[candidate_index].model_copy(deep=True)
            hit.rerank_score = score
            output.append(hit)
        output.sort(key=lambda hit: -(hit.rerank_score or 0.0))
        for rank, hit in enumerate(output, start=1):
            hit.rank = rank
        selected_ids = {hit.chunk_id for hit in output}
        for hit in hits:
            if len(output) >= top_k:
                break
            if hit.chunk_id not in selected_ids:
                output.append(hit.model_copy(deep=True))
                selected_ids.add(hit.chunk_id)
        for rank, hit in enumerate(output, start=1):
            hit.rank = rank
        return output[:top_k]

    def _budgeted_candidates(
        self, query: str, hits: list[SearchHit]
    ) -> tuple[list[SearchHit], list[str]]:
        query_tokens = len(self.encoding.encode(query))
        candidates: list[SearchHit] = []
        documents: list[str] = []
        total_tokens = 0
        for hit in diverse_candidate_order(hits)[: self.candidate_limit]:
            remaining = self.token_limit - total_tokens - query_tokens
            if remaining <= 0:
                break
            tokens = self.encoding.encode(hit.text)
            if len(tokens) > remaining:
                if candidates:
                    break
                tokens = tokens[:remaining]
            candidates.append(hit)
            documents.append(self.encoding.decode(tokens))
            total_tokens += query_tokens + len(tokens)
        if not candidates:
            candidates = [hits[0]]
            documents = [hits[0].text[:1000]]
        return candidates, documents


def diverse_candidate_order(hits: list[SearchHit]) -> list[SearchHit]:
    """Expose document breadth to a small rerank budget before adding sibling chunks."""
    output: list[SearchHit] = []
    selected_chunks: set[str] = set()
    selected_documents: set[str] = set()
    selected_families: set[str] = set()
    for require_new_family in (True, False):
        for hit in hits:
            if hit.chunk_id in selected_chunks or hit.document_id in selected_documents:
                continue
            family = str(hit.metadata.get("document_family") or "")
            if require_new_family and family and family in selected_families:
                continue
            output.append(hit)
            selected_chunks.add(hit.chunk_id)
            selected_documents.add(hit.document_id)
            if family:
                selected_families.add(family)
    output.extend(hit for hit in hits if hit.chunk_id not in selected_chunks)
    return output
