"""Factories that make an ingestion/retrieval job profile executable."""

from __future__ import annotations

from advanced_rag.config import Settings
from advanced_rag.embeddings.base import EmbeddingProvider
from advanced_rag.ingestion.chunking import Chunker, HierarchicalChunker, LlamaIndexChunker
from advanced_rag.jobs.config import IngestionJobConfig
from advanced_rag.models import (
    BackendKind,
    ChunkerKind,
    EmbeddingKind,
    ParserKind,
    RerankerKind,
)
from advanced_rag.parsers.base import DocumentParser
from advanced_rag.retrieval.reranking import PassthroughReranker, Reranker, VoyageReranker
from advanced_rag.stores.base import VectorStore


def resolve_job_settings(config: IngestionJobConfig, settings: Settings) -> Settings:
    if config.embedding is EmbeddingKind.VOYAGE:
        model = config.embedding_model or settings.voyage_embedding_model
        dimension = config.embedding_dimension or settings.voyage_embedding_dimension
        requests_per_second = settings.voyage_embedding_requests_per_second
    else:
        model = config.embedding_model or settings.embedding_model
        dimension = config.embedding_dimension or settings.embedding_dimension
        requests_per_second = settings.embedding_requests_per_second
    updates: dict[str, object] = {
        "embedding_model": model,
        "embedding_dimension": dimension,
        "embedding_requests_per_second": requests_per_second,
        "knowledge_manifest_path": config.knowledge_manifest_path,
    }
    if config.pinecone_index is not None:
        updates["pinecone_index"] = config.pinecone_index
    if config.pinecone_namespace is not None:
        updates["pinecone_namespace"] = config.pinecone_namespace
    if config.qdrant_collection is not None:
        updates["qdrant_collection"] = config.qdrant_collection
    return Settings.model_validate({**settings.model_dump(), **updates})


def build_parser(kind: ParserKind, settings: Settings) -> DocumentParser:
    if kind is ParserKind.DOCLING:
        from advanced_rag.parsers.docling_parser import DoclingParser

        return DoclingParser()
    from advanced_rag.parsers.llama_cloud_parser import LlamaCloudParser

    return LlamaCloudParser(settings)


def build_embedding_provider(kind: EmbeddingKind, settings: Settings) -> EmbeddingProvider:
    if kind is EmbeddingKind.VOYAGE:
        from advanced_rag.embeddings.voyage import VoyageEmbeddingProvider

        return VoyageEmbeddingProvider(settings)
    from advanced_rag.embeddings.openrouter_gemini import OpenRouterEmbeddingProvider

    return OpenRouterEmbeddingProvider(settings)


def build_chunker(config: IngestionJobConfig, settings: Settings) -> Chunker:
    chunk_size = config.chunk_size or settings.chunk_size
    overlap = config.chunk_overlap if config.chunk_overlap is not None else settings.chunk_overlap
    if overlap >= chunk_size:
        raise ValueError("effective chunk_overlap must be smaller than chunk_size")
    if config.chunker is ChunkerKind.LLAMA_INDEX:
        return LlamaIndexChunker(chunk_size=chunk_size, overlap=overlap)
    return HierarchicalChunker(chunk_size=chunk_size, overlap=overlap)


def build_store(kind: BackendKind, settings: Settings) -> VectorStore:
    if kind is BackendKind.POSTGRES:
        from advanced_rag.stores.postgres_store import PostgresStore

        return PostgresStore(settings)
    if kind is BackendKind.PINECONE:
        from advanced_rag.stores.pinecone_store import PineconeStore

        return PineconeStore(settings)
    from advanced_rag.stores.qdrant_store import QdrantStore

    return QdrantStore(settings)


def build_reranker(kind: RerankerKind, settings: Settings) -> Reranker:
    if kind is RerankerKind.NONE:
        return PassthroughReranker()
    return VoyageReranker(settings)
