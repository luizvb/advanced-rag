"""Safe LLM-assisted metadata filter inference."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Protocol

from advanced_rag.generation import OpenRouterChatClient
from advanced_rag.retrieval.filters import parse_filters
from advanced_rag.retrieval.rewriting import strip_code_fence


class MetadataFilterInferer(Protocol):
    def infer(self, query: str) -> dict[str, Any] | None: ...


class NoOpMetadataFilterInferer:
    def infer(self, query: str) -> dict[str, Any] | None:
        del query
        return None


class OpenRouterMetadataFilterInferer:
    def __init__(self, client: OpenRouterChatClient, prompt_path: Path) -> None:
        self.client = client
        self.prompt = prompt_path.read_text(encoding="utf-8")

    def infer(self, query: str) -> dict[str, Any] | None:
        raw = self.client.complete(
            system=self.prompt,
            user=json.dumps({"question": query}, ensure_ascii=False),
        )
        try:
            payload = json.loads(strip_code_fence(raw))
        except json.JSONDecodeError as exc:
            raise RuntimeError("metadata filter inferer did not return valid JSON") from exc
        if payload is None or payload == {}:
            return None
        if not isinstance(payload, dict):
            raise RuntimeError("metadata filter response must be a JSON object")
        if payload.get("filter") is None:
            return None
        candidate = payload.get("filter")
        if not isinstance(candidate, dict):
            raise RuntimeError("metadata filter output must be an object or null")
        candidate = sanitize_inferred_filter(candidate)
        if candidate is None:
            return None
        parse_filters(candidate)
        return candidate


DOCUMENT_TYPE = re.compile(r"^[a-z][a-z0-9_]*$")


def sanitize_inferred_filter(node: dict[str, Any]) -> dict[str, Any] | None:
    for logic in ("and", "or"):
        if logic in node:
            children = node[logic]
            if not isinstance(children, list):
                return node
            sanitized = [
                clean
                for child in children
                if isinstance(child, dict)
                and (clean := sanitize_inferred_filter(child)) is not None
            ]
            return {logic: sanitized} if sanitized else None
    field = node.get("field")
    value = node.get("value")
    if field == "document_type" and (
        not isinstance(value, str) or DOCUMENT_TYPE.fullmatch(value) is None
    ):
        return None
    return node
