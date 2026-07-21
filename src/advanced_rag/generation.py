"""Shared OpenRouter chat generation used by both framework adapters."""

from __future__ import annotations

import logging
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from advanced_rag.config import Settings
from advanced_rag.http import RetryableHTTPStatus, raise_for_retryable_status

logger = logging.getLogger(__name__)


class OpenRouterChatClient:
    def __init__(
        self,
        settings: Settings,
        *,
        model: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        selected_model = model or settings.openrouter_chat_model
        if not selected_model:
            raise RuntimeError(
                "OPENROUTER_CHAT_MODEL is required; choose it after the generation prompt "
                "is defined"
            )
        self.model = selected_model
        self.api_key = settings.require_secret("openrouter_api_key")
        self.client = client or httpx.Client(base_url=settings.openrouter_base_url, timeout=90)

    @retry(
        retry=retry_if_exception_type(
            (httpx.TimeoutException, httpx.NetworkError, RetryableHTTPStatus)
        ),
        stop=stop_after_attempt(4),
        wait=wait_exponential_jitter(initial=0.5, max=8),
        reraise=True,
    )
    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        response = self.client.post(
            "/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
        )
        raise_for_retryable_status(response)
        payload: dict[str, Any] = response.json()
        usage = payload.get("usage", {})
        if isinstance(usage, dict):
            logger.info(
                "generation_request_completed",
                extra={"tokens": usage.get("total_tokens"), "cost": usage.get("cost")},
            )
        return str(payload["choices"][0]["message"]["content"]).strip()
