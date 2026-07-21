"""AGNO base Knowledge agent over a read-only canonical retrieval bridge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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


class CanonicalAgnoVectorDb:
    """Read-only vector-db surface consumed by AGNO's native ``Knowledge`` object."""

    def __init__(
        self,
        *,
        pipeline: RetrievalPipeline,
        max_documents: int = 8,
    ) -> None:
        self.pipeline = pipeline
        self.max_documents = max_documents
        self.ledger = EvidenceLedger()
        self.conversation: list[str] = []

    def reset(self, conversation: list[str] | None = None) -> None:
        self.ledger.reset()
        self.conversation = sanitize_conversation_history(conversation)

    def exists(self) -> bool:
        return True

    def create(self) -> None:
        """The canonical pipeline owns schema creation; the bridge is already available."""

    def search(
        self,
        query: str,
        limit: int = 5,
        filters: Any | None = None,
    ) -> list[Any]:
        """Return AGNO Documents while retaining the canonical evidence ledger."""
        del filters
        normalized = query.strip()
        if not normalized:
            return []
        bounded_limit = max(1, min(limit, self.max_documents))
        retrieval = self.pipeline.retrieve(
            RetrievalRequest(
                query=normalized,
                conversation=list(self.conversation),
                final_top_k=bounded_limit,
            )
        )
        sources = self.ledger.add_retrieval(
            retrieval,
            query=normalized,
            filters=None,
            sort=KnowledgeSort.RELEVANCE,
        )
        try:
            from agno.knowledge.document import Document
        except ImportError as exc:
            raise RuntimeError("install the 'agno' extra: uv sync --extra agno") from exc
        return [
            Document(
                id=source.chunk_id,
                name=source.title,
                content=render_evidence_source(source),
                meta_data={
                    "source_id": source.source_id,
                    "document_id": source.document_id,
                    "chunk_id": source.chunk_id,
                    "official_url": source.official_url,
                    "page": source.page,
                    "section": source.section,
                },
            )
            for source in sources
        ]


def build_agno_knowledge_agent(
    *,
    vector_db: CanonicalAgnoVectorDb,
    settings: Settings,
    core_prompt_path: Path,
    envelope_prompt_path: Path,
) -> Any:
    try:
        from agno.agent import Agent
        from agno.knowledge import Knowledge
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
    knowledge = Knowledge(
        name="advanced_rag_native_knowledge",
        description="Official grounded documentary evidence.",
        vector_db=vector_db,
        max_results=settings.agno_max_documents,
    )
    return Agent(
        name="advanced_rag_agno_knowledge_agent",
        description="Answers questions using official grounded documentary evidence.",
        model=model,
        instructions=_prompt_bundle(core_prompt_path, envelope_prompt_path),
        knowledge=knowledge,
        search_knowledge=True,
        tool_call_limit=settings.max_agent_searches,
        markdown=True,
        telemetry=False,
    )


class AgnoKnowledgeRunner:
    def __init__(
        self,
        *,
        pipeline: RetrievalPipeline,
        settings: Settings,
        core_prompt_path: Path,
        envelope_prompt_path: Path,
        agent: Any | None = None,
    ) -> None:
        self.vector_db = CanonicalAgnoVectorDb(
            pipeline=pipeline,
            max_documents=settings.agno_max_documents,
        )
        self.agent = agent or build_agno_knowledge_agent(
            vector_db=self.vector_db,
            settings=settings,
            core_prompt_path=core_prompt_path,
            envelope_prompt_path=envelope_prompt_path,
        )

    def ask(self, question: str, *, conversation: list[str] | None = None) -> AnswerWithCitations:
        self.vector_db.reset(conversation)
        response = self.agent.run(render_conversation_input(question, conversation))
        content = getattr(response, "content", None)
        answer = content.strip() if isinstance(content, str) else ""
        if not answer:
            raise RuntimeError("Agno Knowledge returned no final text response")
        evidence = self.vector_db.ledger.bundle()
        return AnswerWithCitations(
            answer=answer,
            citations=citations_from_answer(answer, evidence),
            evidence=evidence,
            framework=FrameworkKind.AGNO_KNOWLEDGE,
        )


def _prompt_bundle(core_path: Path, envelope_path: Path) -> str:
    return (
        core_path.read_text(encoding="utf-8").strip()
        + "\n\n"
        + envelope_path.read_text(encoding="utf-8").strip()
    )
