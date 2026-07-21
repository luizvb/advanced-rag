from collections.abc import Sequence
from threading import Barrier

import pytest

from advanced_rag.http import RateLimitQueueExceeded, RetryableHTTPStatus
from advanced_rag.models import Chunk, ParsedDocument, RetrievalRequest, SearchHit
from advanced_rag.retrieval.filters import FilterGroup, compile_pinecone
from advanced_rag.retrieval.pipeline import RetrievalPipeline
from advanced_rag.retrieval.reranking import PassthroughReranker


class FakeEmbedder:
    model = "test"
    dimension = 2

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, float(len(text))]


class FakeStore:
    model = "test"
    dimension = 2

    def __init__(self) -> None:
        self.filters: list[FilterGroup | None] = []

    def ensure_schema(self) -> None: ...

    def upsert(self, document: ParsedDocument, chunks: Sequence[Chunk]) -> None: ...

    def delete_document(self, document_id: str) -> None: ...

    def dense_search(
        self, vector: list[float], top_k: int, filters: FilterGroup | None = None
    ) -> list[SearchHit]:
        self.filters.append(filters)
        return [SearchHit(chunk_id="one", document_id="doc", text="dense", dense_score=0.8)]

    def lexical_search(
        self, query: str, top_k: int, filters: FilterGroup | None = None
    ) -> list[SearchHit]:
        self.filters.append(filters)
        return [
            SearchHit(chunk_id="one", document_id="doc", text="dense", lexical_score=0.7),
            SearchHit(chunk_id="two", document_id="doc", text="lexical", lexical_score=0.6),
        ]


class FakeRewriter:
    def rewrite(self, query: str, conversation: list[str], max_rewrites: int) -> list[str]:
        return [f"{query} reescrita"][:max_rewrites]


class FakeFilterInferer:
    def infer(self, query: str) -> dict[str, object]:
        del query
        return {
            "and": [
                {"field": "document_type", "op": "eq", "value": "guide"},
                {"field": "language_code", "op": "eq", "value": "en"},
            ]
        }


class FailingReranker:
    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        del query, hits, top_k
        raise RetryableHTTPStatus("retryable upstream response: HTTP 429")


class QueueLimitedReranker:
    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        del query, hits, top_k
        raise RateLimitQueueExceeded("quota wait above latency budget")


class InvalidFilterInferer:
    def infer(self, query: str) -> dict[str, object]:
        del query
        raise RuntimeError("metadata filter inferer did not return valid JSON")


class CoordinatedRewriter(FakeRewriter):
    def __init__(self, barrier: Barrier) -> None:
        self.barrier = barrier

    def rewrite(self, query: str, conversation: list[str], max_rewrites: int) -> list[str]:
        self.barrier.wait(timeout=1)
        return super().rewrite(query, conversation, max_rewrites)


class CoordinatedFilterInferer(FakeFilterInferer):
    def __init__(self, barrier: Barrier) -> None:
        self.barrier = barrier

    def infer(self, query: str) -> dict[str, object]:
        self.barrier.wait(timeout=1)
        return super().infer(query)


def test_pipeline_runs_rewrites_hybrid_fusion_rerank_and_tenant_scope() -> None:
    store = FakeStore()
    pipeline = RetrievalPipeline(
        embedding_provider=FakeEmbedder(),
        store=store,
        rewriter=FakeRewriter(),
        reranker=PassthroughReranker(),
        default_tenant_id="tenant-a",
    )

    response = pipeline.retrieve(RetrievalRequest(query="pergunta", final_top_k=2))

    assert response.rewritten_queries == ["pergunta reescrita"]
    assert [item.chunk_id for item in response.hits] == ["one", "two"]
    assert all(
        compile_pinecone(group) == {"tenant_id": {"$eq": "tenant-a"}} for group in store.filters
    )
    assert response.trace_id
    assert response.timings_ms["total"] >= 0


def test_pipeline_blocks_dimension_mismatch() -> None:
    store = FakeStore()
    store.dimension = 3
    with pytest.raises(ValueError, match="incompatible"):
        RetrievalPipeline(
            embedding_provider=FakeEmbedder(),
            store=store,
            rewriter=FakeRewriter(),
            reranker=PassthroughReranker(),
        )


def test_manual_metadata_filter_overrides_inferred_field() -> None:
    store = FakeStore()
    pipeline = RetrievalPipeline(
        embedding_provider=FakeEmbedder(),
        store=store,
        rewriter=FakeRewriter(),
        reranker=PassthroughReranker(),
        filter_inferer=FakeFilterInferer(),
    )

    response = pipeline.retrieve(
        RetrievalRequest(
            query="English installation guide",
            filters={"field": "document_type", "op": "eq", "value": "manual"},
        )
    )

    compiled = [compile_pinecone(group) for group in store.filters]
    assert all(
        value
        == {
            "$and": [
                {"document_type": {"$eq": "manual"}},
                {"language_code": {"$eq": "en"}},
            ]
        }
        for value in compiled
    )
    assert response.inferred_filters is not None


def test_retryable_reranker_failure_degrades_to_diverse_fused_hits() -> None:
    store = FakeStore()
    pipeline = RetrievalPipeline(
        embedding_provider=FakeEmbedder(),
        store=store,
        rewriter=FakeRewriter(),
        reranker=FailingReranker(),
    )

    response = pipeline.retrieve(RetrievalRequest(query="pergunta", final_top_k=2))

    assert [hit.chunk_id for hit in response.hits] == ["one", "two"]
    assert response.degraded_features == ["reranking"]


def test_local_rerank_queue_limit_degrades_without_losing_hits() -> None:
    pipeline = RetrievalPipeline(
        embedding_provider=FakeEmbedder(),
        store=FakeStore(),
        rewriter=FakeRewriter(),
        reranker=QueueLimitedReranker(),
    )

    response = pipeline.retrieve(RetrievalRequest(query="pergunta", final_top_k=2))

    assert [hit.chunk_id for hit in response.hits] == ["one", "two"]
    assert response.degraded_features == ["reranking"]


def test_invalid_inferred_filter_degrades_to_unfiltered_retrieval() -> None:
    store = FakeStore()
    pipeline = RetrievalPipeline(
        embedding_provider=FakeEmbedder(),
        store=store,
        rewriter=FakeRewriter(),
        reranker=PassthroughReranker(),
        filter_inferer=InvalidFilterInferer(),
    )

    response = pipeline.retrieve(RetrievalRequest(query="pergunta"))

    assert response.hits
    assert response.inferred_filters is None
    assert response.degraded_features == ["metadata_filtering"]


def test_query_rewriting_and_filter_inference_run_concurrently() -> None:
    barrier = Barrier(2)
    pipeline = RetrievalPipeline(
        embedding_provider=FakeEmbedder(),
        store=FakeStore(),
        rewriter=CoordinatedRewriter(barrier),
        reranker=PassthroughReranker(),
        filter_inferer=CoordinatedFilterInferer(barrier),
    )

    response = pipeline.retrieve(RetrievalRequest(query="installation guide"))

    assert response.rewritten_queries == ["installation guide reescrita"]
    assert response.inferred_filters is not None
