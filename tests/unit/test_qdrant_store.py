from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from advanced_rag.config import Settings
from advanced_rag.models import Chunk
from advanced_rag.retrieval.filters import parse_filters
from advanced_rag.stores.qdrant_store import (
    BM25_MODEL,
    DENSE_VECTOR_NAME,
    LEXICAL_VECTOR_NAME,
    QdrantStore,
)


class _FakeQdrantClient:
    def __init__(self, *, exists: bool = False, dimension: int = 128, sparse: bool = True) -> None:
        self.exists = exists
        self.dimension = dimension
        self.sparse = sparse
        self.created: dict[str, Any] | None = None
        self.deleted: list[dict[str, Any]] = []
        self.upserts: list[dict[str, Any]] = []
        self.queries: list[dict[str, Any]] = []
        self.closed = False

    def collection_exists(self, collection_name: str) -> bool:
        assert collection_name == "test-collection"
        return self.exists

    def create_collection(self, **kwargs: Any) -> bool:
        self.created = kwargs
        self.exists = True
        return True

    def get_collection(self, collection_name: str) -> Any:
        assert collection_name == "test-collection"
        return SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors={DENSE_VECTOR_NAME: SimpleNamespace(size=self.dimension)},
                    sparse_vectors=(
                        {LEXICAL_VECTOR_NAME: SimpleNamespace()} if self.sparse else {}
                    ),
                )
            )
        )

    def delete(self, **kwargs: Any) -> None:
        self.deleted.append(kwargs)

    def upsert(self, **kwargs: Any) -> None:
        self.upserts.append(kwargs)

    def query_points(self, **kwargs: Any) -> Any:
        self.queries.append(kwargs)
        return SimpleNamespace(
            points=[
                SimpleNamespace(
                    score=0.9,
                    payload={
                        "chunk_id": "chunk-1",
                        "document_id": "doc-1",
                        "content": "evidência",
                        "parser": "docling",
                        "file_size": 2048,
                    },
                )
            ]
        )

    def close(self) -> None:
        self.closed = True


def _settings(**updates: Any) -> Settings:
    return Settings(
        embedding_dimension=128,
        qdrant_collection="test-collection",
        **updates,
    )


def _chunk() -> Chunk:
    return Chunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        text="Installation guide",
        position=0,
        metadata={"parser": "docling", "file_size": 2048},
        embedding=[1.0] + [0.0] * 127,
        embedding_model="google/gemini-embedding-2",
    )


def test_qdrant_creates_named_dense_and_bm25_schema() -> None:
    client = _FakeQdrantClient()
    store = QdrantStore(_settings(), client=client)

    store.ensure_schema()

    assert client.created is not None
    dense = client.created["vectors_config"][DENSE_VECTOR_NAME]
    sparse = client.created["sparse_vectors_config"][LEXICAL_VECTOR_NAME]
    assert dense.size == 128
    assert dense.distance.value == "Cosine"
    assert sparse.modifier.value == "idf"


def test_qdrant_validates_existing_collection_without_recreating_it() -> None:
    store = QdrantStore(_settings(), client=_FakeQdrantClient(exists=True))
    store.ensure_schema()

    with pytest.raises(RuntimeError, match="incompatible dimension"):
        QdrantStore(
            _settings(),
            client=_FakeQdrantClient(exists=True, dimension=256),
        ).ensure_schema()
    with pytest.raises(RuntimeError, match="BM25"):
        QdrantStore(
            _settings(),
            client=_FakeQdrantClient(exists=True, sparse=False),
        ).ensure_schema()


def test_qdrant_upsert_replaces_document_with_deterministic_point_and_portuguese_bm25() -> None:
    from conftest import make_document

    client = _FakeQdrantClient()
    store = QdrantStore(_settings(), client=client)

    store.upsert(make_document(), [_chunk()])
    first_point = client.upserts[0]["points"][0]
    store.upsert(make_document(), [_chunk()])
    second_point = client.upserts[1]["points"][0]

    assert first_point.id == second_point.id
    assert first_point.payload["parser"] == "docling"
    assert first_point.payload["content"] == "Installation guide"
    bm25 = first_point.vector[LEXICAL_VECTOR_NAME]
    assert bm25.model == BM25_MODEL
    assert bm25.options == {"language": "portuguese"}
    assert len(client.deleted) == 2


def test_qdrant_dense_and_lexical_queries_share_filters_and_map_hits() -> None:
    client = _FakeQdrantClient()
    store = QdrantStore(_settings(), client=client)
    filters = parse_filters(
        {
            "and": [
                {"field": "parser", "op": "eq", "value": "docling"},
                {"field": "file_size", "op": "gte", "value": 1024},
            ]
        }
    )

    dense = store.dense_search([1.0] + [0.0] * 127, 5, filters)
    lexical = store.lexical_search("installation guide", 5, filters)

    assert dense[0].dense_score == 0.9
    assert dense[0].metadata == {"parser": "docling", "file_size": 2048}
    assert lexical[0].lexical_score == 0.9
    assert client.queries[0]["using"] == DENSE_VECTOR_NAME
    assert client.queries[1]["using"] == LEXICAL_VECTOR_NAME
    assert client.queries[1]["query"].options == {"language": "portuguese"}
    assert client.queries[0]["query_filter"].must[1].range.gte == 1024


def test_qdrant_rejects_wrong_embedding_dimension_and_closes_client() -> None:
    from conftest import make_document

    client = _FakeQdrantClient()
    store = QdrantStore(_settings(), client=client)

    with pytest.raises(ValueError, match="query embedding dimension"):
        store.dense_search([0.0] * 127, 5)
    with pytest.raises(ValueError, match="chunk embedding dimension"):
        store.upsert(
            make_document(),
            [_chunk().model_copy(update={"embedding": [0.0] * 127})],
        )
    store.close()
    assert client.closed is True
