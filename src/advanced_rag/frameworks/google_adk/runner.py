"""Google ADK agent with one bounded, framework-appropriate knowledge tool."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from advanced_rag.config import Settings
from advanced_rag.frameworks.common import (
    EvidenceLedger,
    citations_from_answer,
    render_conversation_input,
    sanitize_conversation_history,
)
from advanced_rag.knowledge import KnowledgeManifest
from advanced_rag.models import (
    AnswerWithCitations,
    FrameworkKind,
    KnowledgeScope,
    KnowledgeSearchRequest,
    RetrievalRequest,
)
from advanced_rag.retrieval.pipeline import RetrievalPipeline


class ADKSearchSession:
    def __init__(
        self,
        *,
        pipeline: RetrievalPipeline,
        manifest: KnowledgeManifest | None = None,
        max_searches: int = 2,
    ) -> None:
        self.pipeline = pipeline
        self.manifest = manifest or KnowledgeManifest()
        self.max_searches = max_searches
        self.ledger = EvidenceLedger()
        self.search_count = 0
        self.conversation: list[str] = []
        self._cache: dict[str, dict[str, Any]] = {}

    def reset(self) -> None:
        self.ledger.reset()
        self.search_count = 0
        self.conversation = []
        self._cache.clear()

    def search(
        self,
        *,
        query: str,
        scope: str = "content",
        filters: dict[str, Any] | None = None,
        sort: str = "relevance",
        top_k: int = 8,
    ) -> dict[str, Any]:
        try:
            request = KnowledgeSearchRequest.model_validate(
                {
                    "query": query,
                    "scope": scope,
                    "filters": filters,
                    "sort": sort,
                    "top_k": top_k,
                }
            )
        except ValueError as exc:
            return {
                "status": "invalid_request",
                "message": str(exc),
                "trace_id": self.ledger.trace_id,
                "sources": [],
            }
        cache_key = json.dumps(request.model_dump(mode="json"), sort_keys=True)
        cached = self._cache.get(cache_key)
        if cached is not None:
            result = deepcopy(cached)
            result["cached"] = True
            return result
        if self.search_count >= self.max_searches:
            return {
                "status": "search_budget_exhausted",
                "message": f"Maximum of {self.max_searches} searches reached.",
                "trace_id": self.ledger.trace_id,
                "sources": [],
            }
        self.search_count += 1
        if request.scope is KnowledgeScope.DOCUMENTS:
            documents = self.manifest.search(
                request.query,
                filters=request.filters,
                sort=request.sort,
                top_k=request.top_k,
            )
            sources = self.ledger.add_documents(
                documents,
                query=request.query,
                filters=request.filters,
                sort=request.sort,
            )
        else:
            retrieval = self.pipeline.retrieve(
                RetrievalRequest(
                    query=request.query,
                    filters=request.filters,
                    conversation=self.conversation,
                    final_top_k=request.top_k,
                )
            )
            sources = self.ledger.add_retrieval(
                retrieval,
                query=request.query,
                filters=request.filters,
                sort=request.sort,
            )
        result = {
            "status": "ok" if sources else "no_results",
            "trace_id": self.ledger.trace_id,
            "search_number": self.search_count,
            "remaining_searches": self.max_searches - self.search_count,
            "sources": [source.model_dump(mode="json", exclude_none=True) for source in sources],
        }
        self._cache[cache_key] = deepcopy(result)
        return result


def build_search_knowledge_base(session: ADKSearchSession) -> Any:
    def search_knowledge_base(
        query: str,
        scope: str = "content",
        filters: dict[str, Any] | None = None,
        sort: str = "relevance",
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Search document metadata or grounded content in the configured knowledge base."""
        return session.search(
            query=query,
            scope=scope,
            filters=filters,
            sort=sort,
            top_k=top_k,
        )

    return search_knowledge_base


def build_adk_app(
    *,
    pipeline: RetrievalPipeline,
    settings: Settings,
    core_prompt_path: Path,
    envelope_prompt_path: Path,
    manifest: KnowledgeManifest | None = None,
) -> tuple[Any, ADKSearchSession]:
    try:
        from google.adk.agents import LlmAgent
        from google.adk.apps import App
        from google.adk.models.lite_llm import LiteLlm
    except ImportError as exc:
        raise RuntimeError("install the 'google-adk' extra: uv sync --extra google-adk") from exc
    if not settings.openrouter_chat_model:
        raise RuntimeError("OPENROUTER_CHAT_MODEL is required")
    session = ADKSearchSession(
        pipeline=pipeline,
        manifest=manifest,
        max_searches=settings.max_agent_searches,
    )
    tool = build_search_knowledge_base(session)
    model = LiteLlm(
        model=f"openrouter/{settings.openrouter_chat_model}",
        api_key=settings.require_secret("openrouter_api_key"),
        api_base=settings.openrouter_base_url,
    )
    instruction = _prompt_bundle(core_prompt_path, envelope_prompt_path)
    agent = LlmAgent(
        name="advanced_rag_agent",
        description="Answers questions using grounded evidence from the configured knowledge base.",
        model=model,
        instruction=instruction,
        tools=[tool],
    )
    return App(name="advanced_rag", root_agent=agent), session


class GoogleADKRunner:
    def __init__(
        self,
        *,
        pipeline: RetrievalPipeline,
        settings: Settings,
        core_prompt_path: Path,
        envelope_prompt_path: Path,
        manifest: KnowledgeManifest | None = None,
    ) -> None:
        self.app, self.session = build_adk_app(
            pipeline=pipeline,
            settings=settings,
            core_prompt_path=core_prompt_path,
            envelope_prompt_path=envelope_prompt_path,
            manifest=manifest,
        )

    def ask(self, question: str, *, conversation: list[str] | None = None) -> AnswerWithCitations:
        return asyncio.run(self._ask(question, conversation=conversation))

    async def _ask(
        self, question: str, *, conversation: list[str] | None = None
    ) -> AnswerWithCitations:
        try:
            from google.adk.runners import InMemoryRunner
        except ImportError as exc:
            raise RuntimeError(
                "install the 'google-adk' extra: uv sync --extra google-adk"
            ) from exc
        self.session.reset()
        self.session.conversation = sanitize_conversation_history(conversation)
        async with InMemoryRunner(app=self.app) as runner:
            events = await runner.run_debug(
                render_conversation_input(question, conversation), quiet=True
            )
        answer = _last_text(events)
        evidence = self.session.ledger.bundle()
        return AnswerWithCitations(
            answer=answer,
            citations=citations_from_answer(answer, evidence),
            evidence=evidence,
            framework=FrameworkKind.GOOGLE_ADK,
        )


def _last_text(events: list[Any]) -> str:
    for event in reversed(events):
        content = getattr(event, "content", None)
        parts = getattr(content, "parts", None) if content else None
        if parts:
            text = "".join(str(part.text) for part in parts if getattr(part, "text", None))
            if text:
                return text
    raise RuntimeError("Google ADK returned no final text response")


def _prompt_bundle(core_path: Path, envelope_path: Path) -> str:
    return (
        core_path.read_text(encoding="utf-8").strip()
        + "\n\n"
        + envelope_path.read_text(encoding="utf-8").strip()
    )
