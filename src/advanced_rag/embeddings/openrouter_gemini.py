"""OpenRouter Gemini Embedding 2 client with batching and a local SQLite cache."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from pathlib import Path
from threading import Lock
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from advanced_rag.config import Settings
from advanced_rag.embeddings.cache import EmbeddingCache
from advanced_rag.http import RateLimiter, RetryableHTTPStatus, raise_for_retryable_status

logger = logging.getLogger(__name__)


class OpenRouterEmbeddingProvider:
    def __init__(
        self,
        settings: Settings,
        *,
        batch_size: int = 32,
        cache_path: Path | None = Path(".cache/embeddings.sqlite3"),
        client: httpx.Client | None = None,
    ) -> None:
        self.model = settings.embedding_model
        self.dimension = settings.embedding_dimension
        self.batch_size = batch_size
        self.api_key = settings.require_secret("openrouter_api_key")
        self.client = client or httpx.Client(base_url=settings.openrouter_base_url, timeout=60)
        self.cache = EmbeddingCache(cache_path) if cache_path else None
        self.rate_limiter = RateLimiter(settings.embedding_requests_per_second)
        self._embed_lock = Lock()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "search_document")

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "search_query")

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]

    def _embed(self, texts: Sequence[str], input_type: str) -> list[list[float]]:
        with self._embed_lock:
            return self._embed_serialized(texts, input_type)

    def _embed_serialized(self, texts: Sequence[str], input_type: str) -> list[list[float]]:
        output: list[list[float] | None] = [None] * len(texts)
        missing: list[tuple[int, str, str]] = []
        for index, text in enumerate(texts):
            key = self._cache_key(text, input_type)
            cached = self.cache.get(key) if self.cache else None
            if cached is not None:
                output[index] = cached
            else:
                missing.append((index, text, key))

        for offset in range(0, len(missing), self.batch_size):
            batch = missing[offset : offset + self.batch_size]
            vectors = self._request([item[1] for item in batch], input_type)
            if len(vectors) != len(batch):
                raise RuntimeError("embedding API returned an unexpected number of vectors")
            for (index, _text, key), vector in zip(batch, vectors, strict=True):
                self._validate(vector)
                output[index] = vector
                if self.cache:
                    self.cache.put(key, vector)
        if any(vector is None for vector in output):
            raise RuntimeError("embedding pipeline produced an incomplete batch")
        return [vector for vector in output if vector is not None]

    @retry(
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.NetworkError, RetryableHTTPStatus)
        ),
        stop=stop_after_attempt(4),
        wait=wait_exponential_jitter(initial=0.5, max=8),
        reraise=True,
    )
    def _request(self, texts: list[str], input_type: str) -> list[list[float]]:
        self.rate_limiter.wait()
        response = self.client.post(
            "/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "input": texts,
                "dimensions": self.dimension,
                "encoding_format": "float",
                "input_type": input_type,
            },
        )
        raise_for_retryable_status(response)
        payload: dict[str, Any] = response.json()
        usage = payload.get("usage", {})
        if isinstance(usage, dict):
            logger.info(
                "embedding_request_completed",
                extra={"tokens": usage.get("total_tokens"), "cost": usage.get("cost")},
            )
        ordered = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
        return [[float(value) for value in item["embedding"]] for item in ordered]

    def _validate(self, vector: list[float]) -> None:
        if len(vector) != self.dimension:
            raise ValueError(
                f"embedding dimension mismatch: expected {self.dimension}, got {len(vector)}"
            )

    def _cache_key(self, text: str, input_type: str) -> str:
        material = f"{self.model}\x1f{self.dimension}\x1f{input_type}\x1f{text}"
        return hashlib.sha256(material.encode()).hexdigest()
