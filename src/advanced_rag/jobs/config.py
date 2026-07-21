"""Pipeline profile configuration for parser, embeddings, retrieval, and storage."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

from advanced_rag.models import (
    BackendKind,
    ChunkerKind,
    EmbeddingKind,
    ParserKind,
    RerankerKind,
)


class IngestionJobConfig(BaseModel):
    name: str = Field(min_length=1)
    target_name: str = Field(min_length=1)
    parser: ParserKind = ParserKind.DOCLING
    embedding: EmbeddingKind = EmbeddingKind.OPENROUTER_GEMINI
    embedding_model: str | None = Field(default=None, min_length=1)
    embedding_dimension: int | None = Field(default=None, ge=128, le=3072)
    chunker: ChunkerKind = ChunkerKind.LANGCHAIN_HIERARCHICAL
    chunk_size: int | None = Field(default=None, ge=1)
    chunk_overlap: int | None = Field(default=None, ge=0)
    reranker: RerankerKind = RerankerKind.VOYAGE
    backend: BackendKind = BackendKind.POSTGRES
    pinecone_index: str | None = Field(default=None, min_length=1)
    pinecone_namespace: str | None = Field(default=None, min_length=1)
    qdrant_collection: str | None = Field(default=None, min_length=1)
    knowledge_manifest_path: Path = Path("data/manifests/knowledge_manifest.yaml")

    @model_validator(mode="after")
    def chunk_overlap_must_be_smaller_than_size(self) -> IngestionJobConfig:
        if (
            self.chunk_size is not None
            and self.chunk_overlap is not None
            and self.chunk_overlap >= self.chunk_size
        ):
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


def load_job_config(path: Path, *, project_root: Path) -> IngestionJobConfig:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"job configuration must be an object: {path}")
    config = IngestionJobConfig.model_validate(payload)
    updates = {
        "knowledge_manifest_path": _resolve_path(config.knowledge_manifest_path, project_root)
    }
    return config.model_copy(update=updates)


def _resolve_path(path: Path, project_root: Path) -> Path:
    return path if path.is_absolute() else (project_root / path).resolve()
