"""Backend-neutral dense and lexical retrieval orchestration."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor

from advanced_rag.embeddings.base import EmbeddingProvider
from advanced_rag.models import SearchHit
from advanced_rag.retrieval.filters import FilterGroup
from advanced_rag.stores.base import FeatureUnavailableError, VectorStore


def hybrid_search(
    *,
    queries: list[str],
    embedding_provider: EmbeddingProvider,
    store: VectorStore,
    filters: FilterGroup | None,
    dense_top_k: int,
    lexical_top_k: int,
    max_workers: int = 4,
) -> tuple[list[list[SearchHit]], list[str]]:
    """Overlap query embedding and search channels while retaining deterministic ordering."""
    if not queries:
        return [], []
    result_sets: list[list[SearchHit] | None] = [None] * (len(queries) * 2)
    degraded: list[str] = []
    worker_count = max(1, min(max_workers, len(queries) * 2 + 1))
    with ThreadPoolExecutor(
        max_workers=worker_count,
        thread_name_prefix="advanced-rag-retrieval",
    ) as executor:
        embedding_future = executor.submit(embedding_provider.embed_queries, queries)
        lexical_futures = {
            index * 2 + 1: executor.submit(store.lexical_search, query, lexical_top_k, filters)
            for index, query in enumerate(queries)
        }
        vectors = embedding_future.result()
        if len(vectors) != len(queries):
            raise RuntimeError("query embedding batch returned an unexpected number of vectors")
        dense_futures = {
            index * 2: executor.submit(store.dense_search, vector, dense_top_k, filters)
            for index, vector in enumerate(vectors)
        }
        _collect_channel(dense_futures, result_sets, degraded, "dense_search")
        _collect_channel(lexical_futures, result_sets, degraded, "lexical_search")
    return [result for result in result_sets if result is not None], degraded


def _collect_channel(
    futures: dict[int, Future[list[SearchHit]]],
    output: list[list[SearchHit] | None],
    degraded: list[str],
    feature: str,
) -> None:
    for index, future in futures.items():
        try:
            output[index] = future.result()
        except FeatureUnavailableError:
            if feature not in degraded:
                degraded.append(feature)
