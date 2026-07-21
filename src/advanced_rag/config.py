"""Runtime configuration with environment-variable precedence."""

from __future__ import annotations

from pathlib import Path
from typing import Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        case_sensitive=False,
    )

    openrouter_api_key: SecretStr | None = None
    llama_cloud_api_key: SecretStr | None = None
    voyage_api_key: SecretStr | None = None
    pinecone_api_key: SecretStr | None = None

    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    embedding_model: str = "google/gemini-embedding-2"
    embedding_dimension: int = Field(default=1536, ge=128, le=3072)
    embedding_requests_per_second: float = Field(default=5.0, gt=0, le=1000)
    voyage_embedding_model: str = "voyage-4-large"
    voyage_embedding_dimension: int = Field(default=1024, ge=128, le=3072)
    voyage_embedding_requests_per_second: float = Field(default=3.0, gt=0, le=1000)
    openrouter_chat_model: str | None = None
    openrouter_comparison_models: str = ""
    openrouter_judge_model: str | None = None
    voyage_rerank_model: str = "rerank-2.5"
    voyage_rerank_requests_per_minute: float = Field(default=3.0, gt=0, le=10000)
    voyage_rerank_candidate_limit: int = Field(default=8, ge=1, le=1000)
    voyage_rerank_token_limit: int = Field(default=3000, ge=128, le=600000)
    voyage_rerank_max_queue_seconds: float = Field(default=2.0, ge=0, le=300)

    dense_top_k: int = Field(default=40, ge=1)
    lexical_top_k: int = Field(default=40, ge=1)
    fused_top_k: int = Field(default=30, ge=1)
    final_top_k: int = Field(default=8, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    max_query_rewrites: int = Field(default=1, ge=0, le=10)
    retrieval_parallel_workers: int = Field(default=4, ge=1, le=32)
    min_rerank_score: float | None = None
    max_chunks_per_document: int = Field(default=3, ge=1, le=100)
    max_chunks_per_family: int = Field(default=4, ge=1, le=100)

    chunk_size: int = Field(default=500, ge=1)
    chunk_overlap: int = Field(default=75, ge=0)

    database_url: str = "postgresql+psycopg://advanced_rag:advanced_rag@localhost:5432/advanced_rag"
    postgres_pool_min_size: int = Field(default=1, ge=0, le=32)
    postgres_pool_max_size: int = Field(default=8, ge=1, le=64)
    postgres_pool_timeout_seconds: float = Field(default=10.0, gt=0, le=300)
    pinecone_index: str = "advanced-rag-gemini-embedding-2-1536"
    pinecone_namespace: str = "default"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "advanced-rag-gemini-embedding-2-1536"
    qdrant_timeout_seconds: int = Field(default=30, ge=1, le=300)
    qdrant_bm25_language: str = "portuguese"

    parsed_data_dir: Path = Path("data/parsed")
    knowledge_manifest_path: Path = Path("data/manifests/knowledge.yaml")
    max_agent_searches: int = Field(default=2, ge=1, le=10)
    llama_index_max_catalog_documents: int = Field(default=6, ge=0, le=20)
    llama_index_max_content_chunks: int = Field(default=8, ge=1, le=50)
    llama_index_context_token_limit: int = Field(default=6000, ge=256, le=128000)
    llama_index_num_output: int = Field(default=1024, ge=128, le=16384)
    agno_max_documents: int = Field(default=8, ge=1, le=50)
    agno_num_output: int = Field(default=1024, ge=128, le=16384)
    log_level: str = "INFO"
    log_content: bool = False

    @field_validator("embedding_dimension", "voyage_embedding_dimension")
    @classmethod
    def supported_embedding_dimension(cls, value: int) -> int:
        if value not in {128, 256, 512, 768, 1024, 1536, 2048, 3072}:
            raise ValueError("use a supported embedding dimension")
        return value

    @model_validator(mode="after")
    def overlap_must_be_smaller_than_chunk(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.postgres_pool_min_size > self.postgres_pool_max_size:
            raise ValueError("postgres_pool_min_size must not exceed postgres_pool_max_size")
        return self

    def require_secret(self, name: str) -> str:
        value = getattr(self, name, None)
        if not isinstance(value, SecretStr) or not value.get_secret_value():
            env_name = name.upper()
            raise RuntimeError(f"{env_name} is required for this operation")
        return value.get_secret_value()


def get_settings() -> Settings:
    return Settings()
