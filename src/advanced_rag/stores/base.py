"""Storage contract shared by all retrieval frameworks."""

from collections.abc import Sequence
from typing import Protocol

from advanced_rag.models import Chunk, ParsedDocument, SearchHit
from advanced_rag.retrieval.filters import FilterGroup


class FeatureUnavailableError(RuntimeError):
    """Raised when a backend capability is unavailable or not provisioned."""


class VectorStore(Protocol):
    model: str
    dimension: int

    def ensure_schema(self) -> None: ...

    def upsert(self, document: ParsedDocument, chunks: Sequence[Chunk]) -> None: ...

    def delete_document(self, document_id: str) -> None: ...

    def dense_search(
        self, vector: list[float], top_k: int, filters: FilterGroup | None = None
    ) -> list[SearchHit]: ...

    def lexical_search(
        self, query: str, top_k: int, filters: FilterGroup | None = None
    ) -> list[SearchHit]: ...
