"""Backend-neutral ingestion orchestration."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from advanced_rag.embeddings.base import EmbeddingProvider
from advanced_rag.ingestion.chunking import Chunker, HierarchicalChunker
from advanced_rag.models import Chunk, ParsedDocument
from advanced_rag.stores.base import VectorStore


class IngestionReport(BaseModel):
    document_id: str
    chunk_count: int
    backend: str
    skipped: bool = False


def load_parsed_document(directory: Path) -> ParsedDocument:
    metadata_path = directory / "metadata.json"
    markdown_path = directory / "document.md"
    text_path = directory / "document.txt"
    if not all(path.is_file() for path in (metadata_path, markdown_path, text_path)):
        raise ValueError(f"not a canonical parsed document directory: {directory}")
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    payload["markdown"] = markdown_path.read_text(encoding="utf-8")
    payload["text"] = text_path.read_text(encoding="utf-8")
    return ParsedDocument.model_validate(payload)


class IngestionPipeline:
    def __init__(
        self,
        embedder: EmbeddingProvider,
        store: VectorStore,
        chunker: Chunker | None = None,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.chunker = chunker or HierarchicalChunker()

    def ingest(self, document: ParsedDocument) -> IngestionReport:
        chunks = self.chunker.chunk(document)
        vectors = self.embedder.embed_documents([chunk.text for chunk in chunks])
        if len(vectors) != len(chunks):
            raise RuntimeError("embedding count does not match chunk count")
        enriched: list[Chunk] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            if len(vector) != self.embedder.dimension:
                raise ValueError("embedding dimension mismatch before storage")
            enriched.append(
                chunk.model_copy(
                    update={"embedding": vector, "embedding_model": self.embedder.model}
                )
            )
        self.store.upsert(document, enriched)
        return IngestionReport(
            document_id=document.document_id,
            chunk_count=len(enriched),
            backend=type(self.store).__name__,
        )
