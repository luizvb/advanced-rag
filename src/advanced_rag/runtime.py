"""Shared runtime factories for comparison surfaces."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from advanced_rag.config import Settings
from advanced_rag.embeddings.base import EmbeddingProvider
from advanced_rag.embeddings.openrouter_gemini import OpenRouterEmbeddingProvider
from advanced_rag.frameworks.base import FrameworkRunner
from advanced_rag.generation import OpenRouterChatClient
from advanced_rag.knowledge import KnowledgeManifest
from advanced_rag.models import BackendKind, FrameworkKind
from advanced_rag.retrieval.filtering import OpenRouterMetadataFilterInferer
from advanced_rag.retrieval.pipeline import RetrievalPipeline
from advanced_rag.retrieval.reranking import Reranker, VoyageReranker
from advanced_rag.retrieval.rewriting import OpenRouterQueryRewriter
from advanced_rag.stores.base import VectorStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_store(kind: BackendKind, settings: Settings) -> VectorStore:
    if kind is BackendKind.POSTGRES:
        from advanced_rag.stores.postgres_store import PostgresStore

        return PostgresStore(settings)
    if kind is BackendKind.PINECONE:
        from advanced_rag.stores.pinecone_store import PineconeStore

        return PineconeStore(settings)
    from advanced_rag.stores.qdrant_store import QdrantStore

    return QdrantStore(settings)


def build_retrieval_pipeline(
    kind: BackendKind,
    settings: Settings,
    *,
    default_filters: dict[str, Any] | None = None,
    default_tenant_id: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    reranker: Reranker | None = None,
    store: VectorStore | None = None,
) -> RetrievalPipeline:
    chat = OpenRouterChatClient(settings)
    return RetrievalPipeline(
        embedding_provider=embedding_provider or OpenRouterEmbeddingProvider(settings),
        store=store or build_store(kind, settings),
        rewriter=OpenRouterQueryRewriter(chat, PROJECT_ROOT / "prompts/rewriting.md"),
        filter_inferer=OpenRouterMetadataFilterInferer(chat, PROJECT_ROOT / "prompts/filtering.md"),
        reranker=reranker or VoyageReranker(settings),
        rrf_k=settings.rrf_k,
        max_query_rewrites=settings.max_query_rewrites,
        default_filters=default_filters,
        default_tenant_id=default_tenant_id,
        max_chunks_per_document=settings.max_chunks_per_document,
        max_chunks_per_family=settings.max_chunks_per_family,
        parallel_workers=settings.retrieval_parallel_workers,
    )


def build_framework(
    kind: FrameworkKind, pipeline: RetrievalPipeline, settings: Settings
) -> FrameworkRunner:
    manifest = KnowledgeManifest.load(settings.knowledge_manifest_path)
    if kind is FrameworkKind.LLAMA_INDEX:
        from advanced_rag.frameworks.llama_index import LlamaIndexRunner

        return LlamaIndexRunner(
            pipeline=pipeline,
            chat_client=OpenRouterChatClient(settings),
            core_prompt_path=PROJECT_ROOT / "prompts/grounded_assistant.md",
            envelope_prompt_path=PROJECT_ROOT / "prompts/llama_index.md",
            manifest=manifest,
            max_catalog_documents=settings.llama_index_max_catalog_documents,
            max_content_chunks=settings.llama_index_max_content_chunks,
            context_token_limit=settings.llama_index_context_token_limit,
            num_output=settings.llama_index_num_output,
        )
    if kind is FrameworkKind.AGNO:
        from advanced_rag.frameworks.agno import AgnoRunner

        return AgnoRunner(
            pipeline=pipeline,
            settings=settings,
            core_prompt_path=PROJECT_ROOT / "prompts/grounded_assistant.md",
            envelope_prompt_path=PROJECT_ROOT / "prompts/agno.md",
        )
    if kind is FrameworkKind.AGNO_KNOWLEDGE:
        from advanced_rag.frameworks.agno import AgnoKnowledgeRunner

        return AgnoKnowledgeRunner(
            pipeline=pipeline,
            settings=settings,
            core_prompt_path=PROJECT_ROOT / "prompts/grounded_assistant.md",
            envelope_prompt_path=PROJECT_ROOT / "prompts/agno.md",
        )
    from advanced_rag.frameworks.google_adk import GoogleADKRunner

    return GoogleADKRunner(
        pipeline=pipeline,
        settings=settings,
        core_prompt_path=PROJECT_ROOT / "prompts/grounded_assistant.md",
        envelope_prompt_path=PROJECT_ROOT / "prompts/adk_system.md",
        manifest=manifest,
    )
