"""Query rewriting with a deterministic no-op fallback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from advanced_rag.generation import OpenRouterChatClient


class QueryRewriter(Protocol):
    def rewrite(self, query: str, conversation: list[str], max_rewrites: int) -> list[str]: ...


class NoOpQueryRewriter:
    def rewrite(self, query: str, conversation: list[str], max_rewrites: int) -> list[str]:
        del query, conversation, max_rewrites
        return []


class OpenRouterQueryRewriter:
    def __init__(self, client: OpenRouterChatClient, prompt_path: Path) -> None:
        self.client = client
        self.prompt = prompt_path.read_text(encoding="utf-8")

    def rewrite(self, query: str, conversation: list[str], max_rewrites: int) -> list[str]:
        if max_rewrites == 0:
            return []
        user = json.dumps(
            {"question": query, "conversation": conversation[-6:], "maximum": max_rewrites},
            ensure_ascii=False,
        )
        raw = self.client.complete(system=self.prompt, user=user)
        try:
            payload = json.loads(strip_code_fence(raw))
        except json.JSONDecodeError as exc:
            raise RuntimeError("query rewriter did not return valid JSON") from exc
        values = payload.get("queries", []) if isinstance(payload, dict) else payload
        if not isinstance(values, list):
            raise RuntimeError("query rewriter JSON must contain a 'queries' list")
        normalized: list[str] = []
        for value in values:
            candidate = str(value).strip()
            if candidate and candidate != query and candidate not in normalized:
                normalized.append(candidate)
        return normalized[:max_rewrites]


def strip_code_fence(value: str) -> str:
    stripped = value.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        return "\n".join(lines[1:-1]).strip()
    return stripped
