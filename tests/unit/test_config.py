import pytest
from pydantic import ValidationError

from advanced_rag.config import Settings


def test_chunking_settings_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_SIZE", "256")
    monkeypatch.setenv("CHUNK_OVERLAP", "32")

    settings = Settings()

    assert settings.chunk_size == 256
    assert settings.chunk_overlap == 32


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError, match="chunk_overlap must be smaller"):
        Settings(chunk_size=100, chunk_overlap=100)


def test_voyage_embedding_defaults_are_independent() -> None:
    settings = Settings()

    assert settings.voyage_embedding_model == "voyage-4-large"
    assert settings.voyage_embedding_dimension == 1024
    assert settings.voyage_rerank_requests_per_minute == 3.0
    assert settings.voyage_rerank_candidate_limit == 8
    assert settings.voyage_rerank_token_limit == 3000
    assert settings.voyage_rerank_max_queue_seconds == 2.0
    assert settings.max_query_rewrites == 1
    assert settings.max_agent_searches == 2
    assert settings.llama_index_num_output == 1024


def test_postgres_pool_minimum_must_not_exceed_maximum() -> None:
    with pytest.raises(ValidationError, match="pool_min_size"):
        Settings(postgres_pool_min_size=5, postgres_pool_max_size=4)


def test_qdrant_local_defaults_require_no_secret() -> None:
    settings = Settings()

    assert settings.qdrant_url == "http://localhost:6333"
    assert settings.qdrant_api_key is None
    assert settings.qdrant_bm25_language == "portuguese"
