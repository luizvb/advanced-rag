from pathlib import Path

from advanced_rag.config import Settings
from advanced_rag.jobs.config import IngestionJobConfig, load_job_config
from advanced_rag.jobs.factories import resolve_job_settings
from advanced_rag.models import (
    BackendKind,
    ChunkerKind,
    EmbeddingKind,
    ParserKind,
    RerankerKind,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_pinecone_profile_selects_llama_parse_and_passthrough_rerank() -> None:
    profile = load_job_config(
        PROJECT_ROOT / "config/jobs/llamacloud-pinecone.yaml",
        project_root=PROJECT_ROOT,
    )
    settings = resolve_job_settings(profile, Settings())

    assert profile.parser is ParserKind.LLAMA_CLOUD
    assert profile.chunker is ChunkerKind.LANGCHAIN_HIERARCHICAL
    assert profile.embedding is EmbeddingKind.OPENROUTER_GEMINI
    assert profile.reranker is RerankerKind.NONE
    assert profile.backend is BackendKind.PINECONE
    assert settings.embedding_model == "google/gemini-embedding-2"
    assert settings.embedding_dimension == 1536
    assert settings.pinecone_index == "advanced-rag-gemini-embedding-2-1536"
    assert settings.pinecone_namespace == "default"


def test_postgres_profile_uses_docling_and_voyage_reranker() -> None:
    profile = load_job_config(
        PROJECT_ROOT / "config/jobs/docling-postgres.yaml",
        project_root=PROJECT_ROOT,
    )
    settings = resolve_job_settings(profile, Settings())

    assert profile.parser is ParserKind.DOCLING
    assert profile.embedding is EmbeddingKind.OPENROUTER_GEMINI
    assert profile.chunker is ChunkerKind.LANGCHAIN_HIERARCHICAL
    assert profile.reranker is RerankerKind.VOYAGE
    assert profile.backend is BackendKind.POSTGRES
    assert settings.embedding_dimension == 1536


def test_qdrant_profile_matches_postgres_content_pipeline() -> None:
    profile = load_job_config(
        PROJECT_ROOT / "config/jobs/docling-qdrant.yaml",
        project_root=PROJECT_ROOT,
    )
    settings = resolve_job_settings(profile, Settings())

    assert profile.parser is ParserKind.DOCLING
    assert profile.embedding is EmbeddingKind.OPENROUTER_GEMINI
    assert profile.chunker is ChunkerKind.LANGCHAIN_HIERARCHICAL
    assert profile.reranker is RerankerKind.VOYAGE
    assert profile.backend is BackendKind.QDRANT
    assert settings.embedding_dimension == 1536
    assert settings.qdrant_collection == "advanced-rag-gemini-embedding-2-1536"


def test_comparison_profiles_share_embedding_and_chunking_with_adaptive_reranking() -> None:
    profiles = [
        load_job_config(PROJECT_ROOT / path, project_root=PROJECT_ROOT)
        for path in (
            "config/jobs/docling-postgres.yaml",
            "config/jobs/docling-qdrant.yaml",
            "config/jobs/llamacloud-pinecone.yaml",
        )
    ]

    assert {
        (
            profile.embedding,
            profile.embedding_model,
            profile.embedding_dimension,
            profile.chunker,
            profile.chunk_size,
            profile.chunk_overlap,
        )
        for profile in profiles
    } == {
        (
            EmbeddingKind.OPENROUTER_GEMINI,
            "google/gemini-embedding-2",
            1536,
            ChunkerKind.LANGCHAIN_HIERARCHICAL,
            500,
            75,
        )
    }
    assert [profile.reranker for profile in profiles] == [
        RerankerKind.VOYAGE,
        RerankerKind.VOYAGE,
        RerankerKind.NONE,
    ]


def test_job_profile_rejects_invalid_chunk_overlap() -> None:
    try:
        IngestionJobConfig(
            name="invalid",
            target_name="invalid",
            chunk_size=100,
            chunk_overlap=100,
        )
    except ValueError as exc:
        assert "chunk_overlap must be smaller" in str(exc)
    else:
        raise AssertionError("invalid profile should have failed validation")
