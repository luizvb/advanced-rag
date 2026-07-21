from collections.abc import Sequence
from threading import Event

from advanced_rag.models import SearchHit
from advanced_rag.retrieval.hybrid import hybrid_search


class CoordinatedEmbedder:
    model = "test"
    dimension = 2

    def __init__(self, lexical_started: Event) -> None:
        self.lexical_started = lexical_started
        self.query_batches: list[list[str]] = []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        self.query_batches.append(list(texts))
        if not self.lexical_started.wait(timeout=1):
            raise AssertionError("lexical search did not overlap query embedding")
        return [[float(index), 0.0] for index, _text in enumerate(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]


class CoordinatedStore:
    model = "test"
    dimension = 2

    def __init__(self, lexical_started: Event) -> None:
        self.lexical_started = lexical_started

    def lexical_search(self, query: str, top_k: int, filters: object = None) -> list[SearchHit]:
        del top_k, filters
        self.lexical_started.set()
        return [SearchHit(chunk_id=f"lexical-{query}", document_id="doc", text=query)]

    def dense_search(
        self, vector: list[float], top_k: int, filters: object = None
    ) -> list[SearchHit]:
        del top_k, filters
        query_index = int(vector[0])
        return [
            SearchHit(
                chunk_id=f"dense-{query_index}",
                document_id="doc",
                text=str(query_index),
            )
        ]


def test_hybrid_batches_queries_overlaps_channels_and_preserves_order() -> None:
    lexical_started = Event()
    embedder = CoordinatedEmbedder(lexical_started)
    store = CoordinatedStore(lexical_started)

    result_sets, degraded = hybrid_search(
        queries=["original", "rewrite"],
        embedding_provider=embedder,
        store=store,  # type: ignore[arg-type]
        filters=None,
        dense_top_k=5,
        lexical_top_k=5,
        max_workers=4,
    )

    assert embedder.query_batches == [["original", "rewrite"]]
    assert [result[0].chunk_id for result in result_sets] == [
        "dense-0",
        "lexical-original",
        "dense-1",
        "lexical-rewrite",
    ]
    assert degraded == []
