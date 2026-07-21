import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from advanced_rag.config import Settings
from advanced_rag.http import RateLimiter, RateLimitQueueExceeded
from advanced_rag.models import SearchHit
from advanced_rag.retrieval.reranking import VoyageReranker, diverse_candidate_order


class RecordingLimiter:
    def __init__(self) -> None:
        self.calls = 0

    def wait(self, *, max_wait_seconds: float | None = None) -> None:
        del max_wait_seconds
        self.calls += 1


def _hit(index: int, text: str) -> SearchHit:
    return SearchHit(
        chunk_id=f"chunk-{index}",
        document_id=f"doc-{index}",
        text=text,
        fused_score=1.0 / index,
    )


def test_voyage_reranker_respects_candidate_and_token_budgets() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        captured.update(payload)
        return httpx.Response(
            200,
            json={"data": [{"index": 1, "relevance_score": 0.91}]},
        )

    settings = Settings(
        voyage_api_key=SecretStr("test"),
        voyage_rerank_candidate_limit=2,
        voyage_rerank_token_limit=128,
    )
    limiter = RecordingLimiter()
    client = httpx.Client(
        base_url="https://api.voyageai.com/v1",
        transport=httpx.MockTransport(handler),
    )
    reranker = VoyageReranker(settings, client=client, rate_limiter=limiter)  # type: ignore[arg-type]
    hits = [_hit(index, "evidência " * 20) for index in range(1, 5)]

    output = reranker.rerank("pergunta", hits, top_k=3)

    assert limiter.calls == 1
    assert len(captured["documents"]) <= 2
    assert len(reranker.encoding.encode(captured["documents"][0])) < 128
    assert output[0].chunk_id == "chunk-2"
    assert output[0].rerank_score == 0.91
    assert [hit.rank for hit in output] == [1, 2, 3]


def test_voyage_reranker_returns_original_order_when_api_scores_nothing() -> None:
    client = httpx.Client(
        base_url="https://api.voyageai.com/v1",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"data": []})),
    )
    reranker = VoyageReranker(
        Settings(voyage_api_key=SecretStr("test")),
        client=client,
        rate_limiter=RecordingLimiter(),  # type: ignore[arg-type]
    )
    hits = [_hit(index, f"evidência {index}") for index in range(1, 4)]

    output = reranker.rerank("pergunta", hits, top_k=2)

    assert [hit.chunk_id for hit in output] == ["chunk-1", "chunk-2"]
    assert [hit.rank for hit in output] == [1, 2]


def test_rerank_candidates_prioritize_distinct_documents_and_families() -> None:
    hits = [
        _hit(1, "doc 1 chunk a"),
        _hit(2, "doc 1 chunk b").model_copy(update={"document_id": "doc-1"}),
        _hit(3, "doc 2").model_copy(update={"metadata": {"document_family": "family-a"}}),
        _hit(4, "doc 3").model_copy(update={"metadata": {"document_family": "family-b"}}),
    ]

    ordered = diverse_candidate_order(hits)

    assert [hit.document_id for hit in ordered[:3]] == ["doc-1", "doc-3", "doc-4"]


def test_voyage_reranker_skips_quota_queue_above_latency_budget() -> None:
    requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "relevance_score": 0.9}]},
            request=request,
        )

    client = httpx.Client(
        base_url="https://api.voyageai.com/v1",
        transport=httpx.MockTransport(handler),
    )
    reranker = VoyageReranker(
        Settings(
            voyage_api_key=SecretStr("test"),
            voyage_rerank_requests_per_minute=3,
            voyage_rerank_max_queue_seconds=0,
        ),
        client=client,
        rate_limiter=RateLimiter(3 / 60),
    )
    hits = [_hit(1, "evidência")]

    reranker.rerank("primeira", hits, top_k=1)
    with pytest.raises(RateLimitQueueExceeded, match="rate-limit queue"):
        reranker.rerank("segunda", hits, top_k=1)

    assert requests == 1
