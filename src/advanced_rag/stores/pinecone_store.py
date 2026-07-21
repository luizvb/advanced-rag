"""Pinecone document-index adapter for dense + BM25 retrieval (preview API)."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from threading import Lock
from typing import Any
from urllib.parse import quote

import httpx

from advanced_rag.config import Settings
from advanced_rag.models import Chunk, ParsedDocument, SearchHit
from advanced_rag.retrieval.filters import FilterGroup, compile_pinecone
from advanced_rag.stores.base import FeatureUnavailableError

PINECONE_PREVIEW_VERSION = "2026-01.alpha"
MAX_UPSERT_BATCH_BYTES = 1_500_000
MAX_UPSERT_BATCH_DOCUMENTS = 1000


class PineconeStore:
    def __init__(
        self,
        settings: Settings,
        *,
        control_client: httpx.Client | None = None,
        data_client: httpx.Client | None = None,
    ) -> None:
        self.model = settings.embedding_model
        self.dimension = settings.embedding_dimension
        self.api_key = settings.require_secret("pinecone_api_key")
        self.index_name = settings.pinecone_index
        self.namespace = settings.pinecone_namespace
        self.cloud = settings.pinecone_cloud
        self.region = settings.pinecone_region
        self._index_host: str | None = None
        self._host_lock = Lock()
        self._control_client = control_client or httpx.Client(
            base_url="https://api.pinecone.io", headers=self.headers, timeout=60
        )
        self._data_client = data_client or httpx.Client(headers=self.headers, timeout=60)

    @property
    def headers(self) -> dict[str, str]:
        return {
            "Api-Key": self.api_key,
            "Content-Type": "application/json",
            "X-Pinecone-Api-Version": PINECONE_PREVIEW_VERSION,
        }

    def ensure_schema(self) -> None:
        response = self._control_client.get(f"/indexes/{self.index_name}", headers=self.headers)
        if response.status_code == 200:
            self._remember_host(response.json())
            return
        if response.status_code != 404:
            response.raise_for_status()
        created = self._control_client.post(
            "/indexes",
            headers=self.headers,
            json={
                "name": self.index_name,
                "deployment": {
                    "deployment_type": "managed",
                    "cloud": self.cloud,
                    "region": self.region,
                },
                "schema": {
                    "fields": {
                        "body": {"type": "string", "full_text_search": {}},
                        "embedding": {
                            "type": "dense_vector",
                            "dimension": self.dimension,
                            "metric": "cosine",
                        },
                    }
                },
            },
        )
        created.raise_for_status()
        self._remember_host(created.json())

    def upsert(self, document: ParsedDocument, chunks: Sequence[Chunk]) -> None:
        documents: list[dict[str, Any]] = []
        for chunk in chunks:
            if chunk.embedding is None or chunk.embedding_model is None:
                raise ValueError("chunks must be embedded before upsert")
            documents.append(
                {
                    "_id": chunk.chunk_id,
                    "body": chunk.text,
                    "embedding": chunk.embedding,
                    "document_id": chunk.document_id,
                    "parent_id": chunk.parent_id or "",
                    "position": chunk.position,
                    "page_start": chunk.page_start if chunk.page_start is not None else -1,
                    "page_end": chunk.page_end if chunk.page_end is not None else -1,
                    "embedding_model": chunk.embedding_model,
                    **self._metadata(chunk.metadata),
                }
            )
        self.delete_document(document.document_id)
        for batch in _document_batches(documents):
            response = self._post("upsert", {"documents": batch})
            response.raise_for_status()

    def delete_document(self, document_id: str) -> None:
        sentinel = [0.0] * self.dimension
        sentinel[0] = 1.0
        response = self._post(
            "search",
            {
                "top_k": 1000,
                "score_by": [
                    {
                        "type": "dense_vector",
                        "field": "embedding",
                        "values": sentinel,
                    }
                ],
                "filter": {"document_id": {"$eq": document_id}},
                "include_fields": [],
            },
        )
        if response.status_code == 404:
            if self._index_host is None:
                return
            response.raise_for_status()
        response.raise_for_status()
        ids = [self._value(match, "_id") for match in self._matches(response.json())]
        if ids:
            deleted = self._post("delete", {"ids": ids})
            deleted.raise_for_status()

    def dense_search(
        self, vector: list[float], top_k: int, filters: FilterGroup | None = None
    ) -> list[SearchHit]:
        if len(vector) != self.dimension:
            raise ValueError("query embedding dimension does not match the Pinecone index")
        response = self._post(
            "search",
            {
                "top_k": top_k,
                "score_by": [{"type": "dense_vector", "field": "embedding", "values": vector}],
                "filter": compile_pinecone(filters),
                "include_fields": ["*"],
            },
        )
        response.raise_for_status()
        return [self._hit(match, dense=True) for match in self._matches(response.json())]

    def lexical_search(
        self, query: str, top_k: int, filters: FilterGroup | None = None
    ) -> list[SearchHit]:
        response = self._post(
            "search",
            {
                "top_k": top_k,
                "score_by": [{"type": "text", "field": "body", "query": query}],
                "filter": compile_pinecone(filters),
                "include_fields": ["*"],
            },
        )
        if response.status_code in {400, 404, 422}:
            raise FeatureUnavailableError(
                f"Pinecone full-text search is unavailable: HTTP {response.status_code}"
            )
        response.raise_for_status()
        return [self._hit(match, dense=False) for match in self._matches(response.json())]

    def _post(self, operation: str, payload: dict[str, Any]) -> httpx.Response:
        namespace = quote(self.namespace, safe="")
        return self._data_client.post(
            f"{self._host()}/namespaces/{namespace}/documents/{operation}",
            headers=self.headers,
            json=payload,
        )

    def _host(self) -> str:
        if self._index_host:
            return self._index_host
        with self._host_lock:
            if self._index_host:
                return self._index_host
            response = self._control_client.get(f"/indexes/{self.index_name}", headers=self.headers)
            response.raise_for_status()
            self._remember_host(response.json())
        if not self._index_host:
            raise RuntimeError("Pinecone index is not ready or did not return a host")
        return self._index_host

    def close(self) -> None:
        """Release persistent connection pools when lifecycle ownership is explicit."""
        self._data_client.close()
        self._control_client.close()

    def _remember_host(self, payload: dict[str, Any]) -> None:
        raw_host = payload.get("host")
        if isinstance(raw_host, str) and raw_host:
            self._index_host = (
                raw_host.rstrip("/")
                if raw_host.startswith("http")
                else f"https://{raw_host.rstrip('/')}"
            )

    @staticmethod
    def _metadata(metadata: dict[str, Any]) -> dict[str, Any]:
        allowed = (str, int, float, bool)
        return {
            key: value
            for key, value in metadata.items()
            if isinstance(value, allowed)
            or (isinstance(value, list) and all(isinstance(item, str) for item in value))
        }

    @staticmethod
    def _matches(response: Any) -> list[Any]:
        if isinstance(response, dict):
            return list(response.get("matches", []))
        return list(getattr(response, "matches", []))

    @staticmethod
    def _value(match: Any, name: str, default: Any = None) -> Any:
        if isinstance(match, dict):
            return match.get(name, default)
        return getattr(match, name, default)

    def _hit(self, match: Any, *, dense: bool) -> SearchHit:
        reserved = {"_id", "_score", "body", "document_id"}
        if isinstance(match, dict):
            data = dict(match)
        elif hasattr(match, "model_dump"):
            data = dict(match.model_dump())
        elif hasattr(match, "to_dict"):
            data = dict(match.to_dict())
        else:
            data = dict(vars(match))
        score = float(data.get("_score", 0.0))
        return SearchHit(
            chunk_id=str(data["_id"]),
            document_id=str(data["document_id"]),
            text=str(data.get("body", "")),
            metadata={key: value for key, value in data.items() if key not in reserved},
            dense_score=score if dense else None,
            lexical_score=None if dense else score,
        )


def _document_batches(documents: list[dict[str, Any]]) -> Iterator[list[dict[str, Any]]]:
    batch: list[dict[str, Any]] = []
    size = len(b'{"documents":[]}')
    for document in documents:
        document_size = len(
            json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
        if document_size > MAX_UPSERT_BATCH_BYTES:
            raise ValueError("one Pinecone document exceeds the safe upsert payload limit")
        if batch and (
            len(batch) >= MAX_UPSERT_BATCH_DOCUMENTS
            or size + document_size + 1 > MAX_UPSERT_BATCH_BYTES
        ):
            yield batch
            batch = []
            size = len(b'{"documents":[]}')
        batch.append(document)
        size += document_size + 1
    if batch:
        yield batch
