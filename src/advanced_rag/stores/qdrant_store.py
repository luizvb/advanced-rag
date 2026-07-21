"""Qdrant store with dense cosine and server-side Portuguese BM25 retrieval."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from pydantic import SecretStr

from advanced_rag.config import Settings
from advanced_rag.models import Chunk, ParsedDocument, SearchHit
from advanced_rag.retrieval.filters import FilterGroup, compile_qdrant

DENSE_VECTOR_NAME = "dense"
LEXICAL_VECTOR_NAME = "bm25"
BM25_MODEL = "qdrant/bm25"
UPSERT_BATCH_SIZE = 64


class QdrantStore:
    def __init__(self, settings: Settings, *, client: Any | None = None) -> None:
        self.model = settings.embedding_model
        self.dimension = settings.embedding_dimension
        self.url = settings.qdrant_url
        self.collection = settings.qdrant_collection
        self.timeout = settings.qdrant_timeout_seconds
        self.bm25_language = settings.qdrant_bm25_language
        self.api_key = (
            settings.qdrant_api_key.get_secret_value()
            if isinstance(settings.qdrant_api_key, SecretStr)
            else None
        )
        self._client = client or self._build_client()

    @staticmethod
    def _models() -> Any:
        try:
            from qdrant_client import models
        except ImportError as exc:
            raise RuntimeError("install the 'qdrant' extra: uv sync --extra qdrant") from exc
        return models

    def _build_client(self) -> Any:
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise RuntimeError("install the 'qdrant' extra: uv sync --extra qdrant") from exc
        return QdrantClient(
            url=self.url,
            api_key=self.api_key,
            timeout=self.timeout,
        )

    def ensure_schema(self) -> None:
        models = self._models()
        if not self._client.collection_exists(self.collection):
            self._client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=self.dimension,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    LEXICAL_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF
                    )
                },
            )
            return
        info = self._client.get_collection(self.collection)
        params = info.config.params
        vectors = params.vectors
        sparse_vectors = params.sparse_vectors or {}
        dense = vectors.get(DENSE_VECTOR_NAME) if isinstance(vectors, Mapping) else None
        if dense is None or int(dense.size) != self.dimension:
            raise RuntimeError(
                "Qdrant collection dense vector is missing or has an incompatible dimension"
            )
        if LEXICAL_VECTOR_NAME not in sparse_vectors:
            raise RuntimeError("Qdrant collection is missing the BM25 sparse vector")

    def upsert(self, document: ParsedDocument, chunks: Sequence[Chunk]) -> None:
        models = self._models()
        points = []
        for chunk in chunks:
            if chunk.embedding is None or chunk.embedding_model is None:
                raise ValueError("chunks must be embedded before upsert")
            if len(chunk.embedding) != self.dimension:
                raise ValueError("chunk embedding dimension does not match the Qdrant collection")
            points.append(
                models.PointStruct(
                    id=_point_id(chunk.chunk_id),
                    vector={
                        DENSE_VECTOR_NAME: chunk.embedding,
                        LEXICAL_VECTOR_NAME: self._bm25_document(chunk.text),
                    },
                    payload=_payload(chunk),
                )
            )
        self.delete_document(document.document_id)
        for batch in _batches(points, UPSERT_BATCH_SIZE):
            self._client.upsert(
                collection_name=self.collection,
                points=batch,
                wait=True,
            )

    def delete_document(self, document_id: str) -> None:
        models = self._models()
        self._client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        )
                    ]
                )
            ),
            wait=True,
        )

    def dense_search(
        self,
        vector: list[float],
        top_k: int,
        filters: FilterGroup | None = None,
    ) -> list[SearchHit]:
        if len(vector) != self.dimension:
            raise ValueError("query embedding dimension does not match the Qdrant collection")
        response = self._client.query_points(
            collection_name=self.collection,
            query=vector,
            using=DENSE_VECTOR_NAME,
            query_filter=self._filter(filters),
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
        return [self._hit(point, dense=True) for point in response.points]

    def lexical_search(
        self,
        query: str,
        top_k: int,
        filters: FilterGroup | None = None,
    ) -> list[SearchHit]:
        response = self._client.query_points(
            collection_name=self.collection,
            query=self._bm25_document(query),
            using=LEXICAL_VECTOR_NAME,
            query_filter=self._filter(filters),
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
        return [self._hit(point, dense=False) for point in response.points]

    def close(self) -> None:
        self._client.close()

    def _bm25_document(self, text: str) -> Any:
        return self._models().Document(
            text=text,
            model=BM25_MODEL,
            options={"language": self.bm25_language},
        )

    def _filter(self, filters: FilterGroup | None) -> Any | None:
        compiled = compile_qdrant(filters)
        return self._models().Filter.model_validate(compiled) if compiled else None

    @staticmethod
    def _hit(point: Any, *, dense: bool) -> SearchHit:
        payload = dict(point.payload or {})
        reserved = {
            "chunk_id",
            "document_id",
            "content",
            "parent_id",
            "position",
            "page_start",
            "page_end",
            "section_path",
            "embedding_model",
        }
        score = float(point.score)
        return SearchHit(
            chunk_id=str(payload["chunk_id"]),
            document_id=str(payload["document_id"]),
            text=str(payload.get("content", "")),
            metadata={key: value for key, value in payload.items() if key not in reserved},
            dense_score=score if dense else None,
            lexical_score=None if dense else score,
        )


def _point_id(chunk_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"advanced-rag:qdrant:{chunk_id}"))


def _payload(chunk: Chunk) -> dict[str, Any]:
    metadata = json.loads(json.dumps(chunk.metadata, ensure_ascii=False, default=str))
    return {
        **metadata,
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "content": chunk.text,
        "parent_id": chunk.parent_id or "",
        "position": chunk.position,
        "page_start": chunk.page_start if chunk.page_start is not None else -1,
        "page_end": chunk.page_end if chunk.page_end is not None else -1,
        "section_path": chunk.section_path,
        "embedding_model": chunk.embedding_model,
    }


def _batches(items: list[Any], size: int) -> Iterator[list[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]
