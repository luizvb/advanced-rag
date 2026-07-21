"""Advanced retrieval pipeline shared by every framework and backend."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from uuid import uuid4

import httpx

from advanced_rag.embeddings.base import EmbeddingProvider
from advanced_rag.http import RateLimitQueueExceeded, RetryableHTTPStatus
from advanced_rag.models import RetrievalRequest, RetrievalResponse
from advanced_rag.retrieval.filtering import (
    MetadataFilterInferer,
    NoOpMetadataFilterInferer,
)
from advanced_rag.retrieval.filters import (
    FilterClause,
    FilterGroup,
    and_filter,
    exclude_filter_fields,
    filter_fields,
    parse_filters,
)
from advanced_rag.retrieval.fusion import diversify_hits, reciprocal_rank_fusion
from advanced_rag.retrieval.hybrid import hybrid_search
from advanced_rag.retrieval.reranking import Reranker
from advanced_rag.retrieval.rewriting import QueryRewriter
from advanced_rag.stores.base import VectorStore

logger = logging.getLogger(__name__)


class RetrievalPipeline:
    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProvider,
        store: VectorStore,
        rewriter: QueryRewriter,
        reranker: Reranker,
        rrf_k: int = 60,
        max_query_rewrites: int = 1,
        filter_inferer: MetadataFilterInferer | None = None,
        default_filters: dict[str, object] | None = None,
        default_tenant_id: str | None = None,
        max_chunks_per_document: int = 3,
        max_chunks_per_family: int = 4,
        parallel_workers: int = 4,
    ) -> None:
        if embedding_provider.dimension != store.dimension:
            raise ValueError(
                "embedding provider and store dimensions are incompatible: "
                f"{embedding_provider.dimension} != {store.dimension}"
            )
        if embedding_provider.model != store.model:
            raise ValueError(
                "embedding provider and store models are incompatible: "
                f"{embedding_provider.model} != {store.model}"
            )
        self.embedding_provider = embedding_provider
        self.store = store
        self.rewriter = rewriter
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.max_query_rewrites = max_query_rewrites
        self.filter_inferer = filter_inferer or NoOpMetadataFilterInferer()
        self.default_filters = default_filters
        self.default_tenant_id = default_tenant_id
        self.max_chunks_per_document = max_chunks_per_document
        self.max_chunks_per_family = max_chunks_per_family
        self.parallel_workers = parallel_workers

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        trace_id = uuid4().hex
        timings: dict[str, float] = {}
        degraded: list[str] = []
        started = perf_counter()

        with ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="advanced-rag-preparation",
        ) as executor:
            rewrite_future = executor.submit(
                self._rewrite_query,
                request.query,
                request.conversation,
            )
            filter_future = executor.submit(self._infer_filters, request.query)
            rewrites, rewrite_degraded, rewrite_ms = rewrite_future.result()
            inferred_payload, filter_degraded, filter_ms = filter_future.result()
        if rewrite_degraded:
            degraded.append("query_rewriting")
        if filter_degraded:
            degraded.append("metadata_filtering")
        timings["rewriting"] = rewrite_ms
        timings["filtering"] = filter_ms

        inferred_filters = parse_filters(inferred_payload)
        manual_filters = and_filter(
            parse_filters(self.default_filters), parse_filters(request.filters)
        )
        tenant_id = request.tenant_id or self.default_tenant_id
        if tenant_id:
            trusted_tenant = FilterGroup(clauses=[FilterClause(field="tenant_id", value=tenant_id)])
            manual_filters = and_filter(manual_filters, trusted_tenant)
        inferred_filters = exclude_filter_fields(inferred_filters, filter_fields(manual_filters))
        filters = and_filter(manual_filters, inferred_filters)
        search_started = perf_counter()
        result_sets, search_degraded = hybrid_search(
            queries=[request.query, *rewrites],
            embedding_provider=self.embedding_provider,
            store=self.store,
            filters=filters,
            dense_top_k=request.dense_top_k,
            lexical_top_k=request.lexical_top_k,
            max_workers=self.parallel_workers,
        )
        degraded.extend(feature for feature in search_degraded if feature not in degraded)
        timings["search"] = _elapsed_ms(search_started)

        fusion_started = perf_counter()
        fused = reciprocal_rank_fusion(
            result_sets,
            k=self.rrf_k,
            top_k=request.fused_top_k,
            max_per_document=self.max_chunks_per_document,
            max_per_family=self.max_chunks_per_family,
        )
        timings["fusion"] = _elapsed_ms(fusion_started)

        rerank_started = perf_counter()
        try:
            reranked = self.reranker.rerank(request.query, fused, request.final_top_k)
        except (
            httpx.TimeoutException,
            httpx.NetworkError,
            RetryableHTTPStatus,
            RateLimitQueueExceeded,
        ) as exc:
            logger.warning(
                "reranking_degraded",
                extra={"trace_id": trace_id, "error_type": type(exc).__name__},
            )
            if "reranking" not in degraded:
                degraded.append("reranking")
            reranked = [hit.model_copy(deep=True) for hit in fused]
        final = diversify_hits(
            reranked,
            top_k=request.final_top_k,
            max_per_document=self.max_chunks_per_document,
            max_per_family=self.max_chunks_per_family,
        )
        for rank, hit in enumerate(final, start=1):
            hit.rank = rank
        timings["reranking"] = _elapsed_ms(rerank_started)
        timings["total"] = _elapsed_ms(started)
        logger.info(
            "retrieval_completed",
            extra={
                "trace_id": trace_id,
                "duration_ms": timings["total"],
                "scores": [hit.rerank_score for hit in final],
            },
        )
        return RetrievalResponse(
            original_query=request.query,
            rewritten_queries=rewrites,
            inferred_filters=inferred_payload,
            hits=final,
            trace_id=trace_id,
            timings_ms=timings,
            degraded_features=degraded,
        )

    def _rewrite_query(self, query: str, conversation: list[str]) -> tuple[list[str], bool, float]:
        started = perf_counter()
        try:
            rewrites = self.rewriter.rewrite(query, conversation, self.max_query_rewrites)
            return rewrites, False, _elapsed_ms(started)
        except (RuntimeError, ValueError, httpx.TimeoutException, httpx.NetworkError):
            return [], True, _elapsed_ms(started)

    def _infer_filters(self, query: str) -> tuple[dict[str, object] | None, bool, float]:
        started = perf_counter()
        try:
            return self.filter_inferer.infer(query), False, _elapsed_ms(started)
        except (RuntimeError, ValueError, httpx.TimeoutException, httpx.NetworkError):
            return None, True, _elapsed_ms(started)


def _elapsed_ms(started: float) -> float:
    return round((perf_counter() - started) * 1000, 3)
