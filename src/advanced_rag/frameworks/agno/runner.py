"""Native Agno knowledge agent over the canonical retrieval pipeline."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, cast

from advanced_rag.config import Settings
from advanced_rag.frameworks.common import (
    EvidenceLedger,
    citations_from_answer,
    render_conversation_input,
    render_evidence_source,
    sanitize_conversation_history,
)
from advanced_rag.models import (
    AnswerWithCitations,
    FrameworkKind,
    KnowledgeSort,
    RetrievalRequest,
)
from advanced_rag.retrieval.pipeline import RetrievalPipeline


class AgnoKnowledgeSession:
    """Bounded custom retriever with per-question evidence and identical-query caching."""

    def __init__(
        self,
        *,
        pipeline: RetrievalPipeline,
        max_searches: int = 2,
        max_documents: int = 8,
    ) -> None:
        self.pipeline = pipeline
        self.max_searches = max_searches
        self.max_documents = max_documents
        self.ledger = EvidenceLedger()
        self.search_count = 0
        self.conversation: list[str] = []
        self._cache: dict[tuple[str, int], list[dict[str, Any]]] = {}

    def reset(self) -> None:
        self.ledger.reset()
        self.search_count = 0
        self.conversation = []
        self._cache.clear()

    def retrieve(
        self,
        query: str,
        agent: Any | None = None,
        num_documents: int | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Return Agno knowledge documents from the shared retrieval pipeline."""
        del agent, kwargs
        normalized = query.strip()
        if not normalized:
            return []
        limit = max(1, min(num_documents or self.max_documents, self.max_documents))
        cache_key = (normalized, limit)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return deepcopy(cached)
        if self.search_count >= self.max_searches:
            return []

        self.search_count += 1
        retrieval = self.pipeline.retrieve(
            RetrievalRequest(
                query=normalized,
                conversation=self.conversation,
                final_top_k=limit,
            )
        )
        sources = self.ledger.add_retrieval(
            retrieval,
            query=normalized,
            filters=None,
            sort=KnowledgeSort.RELEVANCE,
        )
        documents = [
            {
                "name": source.title,
                "content": render_evidence_source(source),
                "meta_data": {
                    "source_id": source.source_id,
                    "document_id": source.document_id,
                    "chunk_id": source.chunk_id,
                    "official_url": source.official_url,
                },
            }
            for source in sources
        ]
        self._cache[cache_key] = deepcopy(documents)
        return documents


def build_agno_agent(
    *,
    session: AgnoKnowledgeSession,
    settings: Settings,
    core_prompt_path: Path,
    envelope_prompt_path: Path,
) -> Any:
    try:
        from agno.agent import Agent
        from agno.models.openrouter import OpenRouter
    except ImportError as exc:
        raise RuntimeError("install the 'agno' extra: uv sync --extra agno") from exc
    if not settings.openrouter_chat_model:
        raise RuntimeError("OPENROUTER_CHAT_MODEL is required")

    model = OpenRouter(
        id=settings.openrouter_chat_model,
        api_key=settings.require_secret("openrouter_api_key"),
        base_url=settings.openrouter_base_url,
        max_tokens=settings.agno_num_output,
    )
    return Agent(
        name="advanced_rag_agno_agent",
        description="Answers questions using official grounded documentary evidence.",
        model=model,
        instructions=_prompt_bundle(core_prompt_path, envelope_prompt_path),
        knowledge_retriever=cast(Any, session.retrieve),
        search_knowledge=True,
        tool_call_limit=settings.max_agent_searches,
        markdown=True,
        telemetry=False,
    )


class AgnoRunner:
    def __init__(
        self,
        *,
        pipeline: RetrievalPipeline,
        settings: Settings,
        core_prompt_path: Path,
        envelope_prompt_path: Path,
        agent: Any | None = None,
    ) -> None:
        self.session = AgnoKnowledgeSession(
            pipeline=pipeline,
            max_searches=settings.max_agent_searches,
            max_documents=settings.agno_max_documents,
        )
        self.agent = agent or build_agno_agent(
            session=self.session,
            settings=settings,
            core_prompt_path=core_prompt_path,
            envelope_prompt_path=envelope_prompt_path,
        )

    def ask(self, question: str, *, conversation: list[str] | None = None) -> AnswerWithCitations:
        self.session.reset()
        self.session.conversation = sanitize_conversation_history(conversation)
        response = self.agent.run(render_conversation_input(question, conversation))
        content = getattr(response, "content", None)
        answer = content.strip() if isinstance(content, str) else ""
        if not answer:
            raise RuntimeError("Agno returned no final text response")
        evidence = self.session.ledger.bundle()
        return AnswerWithCitations(
            answer=answer,
            citations=citations_from_answer(answer, evidence),
            evidence=evidence,
            framework=FrameworkKind.AGNO,
        )


def _prompt_bundle(core_path: Path, envelope_path: Path) -> str:
    return (
        core_path.read_text(encoding="utf-8").strip()
        + "\n\n"
        + envelope_path.read_text(encoding="utf-8").strip()
    )
