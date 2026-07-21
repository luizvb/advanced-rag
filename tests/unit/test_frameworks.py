from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import SecretStr

from advanced_rag.config import Settings
from advanced_rag.frameworks.agno.knowledge_runner import (
    AgnoKnowledgeRunner,
    CanonicalAgnoVectorDb,
    build_agno_knowledge_agent,
)
from advanced_rag.frameworks.agno.runner import (
    AgnoKnowledgeSession,
    AgnoRunner,
    build_agno_agent,
)
from advanced_rag.frameworks.common import (
    EvidenceLedger,
    citations_from_answer,
    sanitize_conversation_history,
)
from advanced_rag.frameworks.google_adk.runner import (
    ADKSearchSession,
    build_adk_app,
    build_search_knowledge_base,
)
from advanced_rag.frameworks.llama_index.runner import LlamaIndexRunner
from advanced_rag.knowledge import KnowledgeManifest
from advanced_rag.models import (
    FrameworkKind,
    KnowledgeDocument,
    RetrievalResponse,
    SearchHit,
)
from advanced_rag.retrieval.pipeline import RetrievalPipeline


def retrieval_response() -> RetrievalResponse:
    return RetrievalResponse(
        original_query="pergunta",
        rewritten_queries=[],
        hits=[
            SearchHit(
                chunk_id="chunk-1",
                document_id="doc-1",
                text="evidência",
                metadata={
                    "page_start": 2,
                    "section": "Política",
                    "title": "Documento oficial",
                    "document_type": "other",
                    "official_url": "https://example.test/documento",
                },
                rerank_score=0.9,
            )
        ],
        trace_id="trace",
    )


class FakePipeline:
    def retrieve(self, request: Any) -> RetrievalResponse:
        return retrieval_response()


class RecordingPipeline(FakePipeline):
    def __init__(self) -> None:
        self.requests: list[Any] = []

    def retrieve(self, request: Any) -> RetrievalResponse:
        self.requests.append(request)
        return super().retrieve(request)


class EmptyPipeline:
    def retrieve(self, request: Any) -> RetrievalResponse:
        del request
        return retrieval_response().model_copy(update={"hits": []})


class FakeChat:
    model = "fake"

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        assert "Configuration guide" in user
        assert "Unrelated release notes" not in user
        assert "[S1]" in user
        assert system
        assert temperature == 0.0
        assert max_tokens == 512
        return "Resposta [S1]"


def _prompts(tmp_path: Path) -> tuple[Path, Path]:
    core = tmp_path / "core.md"
    envelope = tmp_path / "envelope.md"
    core.write_text("Responda com fontes.", encoding="utf-8")
    envelope.write_text("Use as fontes recuperadas.", encoding="utf-8")
    return core, envelope


def test_llama_index_runner_returns_native_evidence_contract(tmp_path: Path) -> None:
    pytest.importorskip("llama_index.core")
    core, envelope = _prompts(tmp_path)
    pipeline = RecordingPipeline()
    runner = LlamaIndexRunner(
        pipeline=cast(RetrievalPipeline, pipeline),
        chat_client=cast(Any, FakeChat()),
        core_prompt_path=core,
        envelope_prompt_path=envelope,
        manifest=KnowledgeManifest(
            documents=[
                KnowledgeDocument(
                    source_id="catalog-1",
                    source_name="catalog.pdf",
                    title="Configuration guide",
                    document_type="guide",
                    published_date=datetime(2026, 5, 1, tzinfo=UTC),
                    official_url="https://example.test/catalogo",
                    document_id="doc-1",
                ),
                KnowledgeDocument(
                    source_id="catalog-2",
                    source_name="recent.pdf",
                    title="Unrelated release notes",
                    document_type="release_notes",
                    published_date=datetime(2026, 7, 1, tzinfo=UTC),
                    official_url="https://example.test/recente",
                    document_id="doc-2",
                ),
                KnowledgeDocument(
                    source_id="catalog-3",
                    source_name="presentation.pdf",
                    title="API reference",
                    document_type="reference",
                    published_date=datetime(2026, 5, 15, tzinfo=UTC),
                    official_url="https://example.test/apresentacao",
                    document_id="doc-3",
                ),
            ]
        ),
        max_content_chunks=1,
        context_token_limit=1000,
        num_output=512,
    )

    answer = runner.ask(
        "pergunta",
        conversation=["Usuário: pergunta anterior", "Assistente: resposta anterior [S8]"],
    )

    assert runner.query_engine._response_synthesizer._prompt_helper.context_window == 128_000
    assert answer.framework is FrameworkKind.LLAMA_INDEX
    assert answer.citations[0].source_id == "S1"
    assert answer.citations[0].page is None
    assert answer.answer == "Resposta [S1]"
    assert answer.evidence.steps[0].scope.value == "documents"
    assert answer.evidence.steps[1].scope.value == "content"
    assert pipeline.requests[0].query == "pergunta"
    assert pipeline.requests[0].conversation[-1].endswith("[fonte histórica]")


def test_conversation_history_is_bounded_and_removes_historical_citations() -> None:
    history = [
        "Usuário: pergunta inicial",
        *(f"Assistente [S{index}]: {'resposta ' * 3000}" for index in range(1, 10)),
    ]

    sanitized = sanitize_conversation_history(history)

    assert len(sanitized) <= 8
    assert len("\n".join(sanitized)) <= 6000
    assert sanitized[-1].endswith("... [histórico truncado]")
    assert "[S9]" not in "\n".join(sanitized)
    assert "[fonte histórica]" in "\n".join(sanitized)


def test_google_adk_exposes_bounded_generic_search(tmp_path: Path) -> None:
    pytest.importorskip("google.adk")
    pipeline = cast(RetrievalPipeline, FakePipeline())
    session = ADKSearchSession(pipeline=pipeline, max_searches=1)
    tool = build_search_knowledge_base(session)

    result = tool("pergunta")
    cached = tool("pergunta")
    exhausted = tool("outra pergunta")

    assert result["sources"][0]["chunk_id"] == "chunk-1"
    assert result["sources"][0]["source_id"] == "S1"
    assert cached["cached"] is True
    assert cached["search_number"] == 1
    assert session.search_count == 1
    assert exhausted["status"] == "search_budget_exhausted"

    core, envelope = _prompts(tmp_path)
    settings = Settings(
        openrouter_api_key=SecretStr("test"),
        openrouter_chat_model="openai/gpt-4.1-mini",
    )
    app, app_session = build_adk_app(
        pipeline=pipeline,
        settings=settings,
        core_prompt_path=core,
        envelope_prompt_path=envelope,
    )
    assert app.root_agent.name == "advanced_rag_agent"
    assert len(app.root_agent.tools) == 1
    assert app_session.search_count == 0


def test_agno_exposes_native_bounded_knowledge_retriever(tmp_path: Path) -> None:
    pytest.importorskip("agno")
    pipeline = cast(RetrievalPipeline, FakePipeline())
    session = AgnoKnowledgeSession(
        pipeline=pipeline,
        max_searches=1,
        max_documents=1,
    )

    result = session.retrieve("pergunta")
    cached = session.retrieve("pergunta")
    exhausted = session.retrieve("outra pergunta")

    assert result[0]["meta_data"]["source_id"] == "S1"
    assert "[S1]" in result[0]["content"]
    assert cached == result
    assert session.search_count == 1
    assert exhausted == []

    core, envelope = _prompts(tmp_path)
    settings = Settings(
        openrouter_api_key=SecretStr("test"),
        openrouter_chat_model="openai/gpt-4.1-mini",
        agno_max_documents=1,
    )
    agent = build_agno_agent(
        session=session,
        settings=settings,
        core_prompt_path=core,
        envelope_prompt_path=envelope,
    )
    assert agent.name == "advanced_rag_agno_agent"
    assert agent.search_knowledge is True
    assert agent.tool_call_limit == 2
    assert agent.telemetry is False
    assert agent.model is not None
    assert agent.model.id == "openai/gpt-4.1-mini"

    empty_session = AgnoKnowledgeSession(
        pipeline=cast(RetrievalPipeline, EmptyPipeline()),
    )
    assert empty_session.retrieve("sem resultado") == []
    assert empty_session.ledger.steps[0].source_ids == []


def test_agno_runner_returns_canonical_evidence_contract(tmp_path: Path) -> None:
    class _FakeAgnoAgent:
        def __init__(self) -> None:
            self.session: AgnoKnowledgeSession | None = None

        def run(self, question: str) -> SimpleNamespace:
            assert self.session is not None
            assert "[fonte histórica]" in question
            assert "[S9]" not in question
            assert question.endswith("Pergunta atual: pergunta")
            self.session.retrieve("pergunta")
            return SimpleNamespace(content="Resposta [S1]")

    core, envelope = _prompts(tmp_path)
    fake_agent = _FakeAgnoAgent()
    pipeline = RecordingPipeline()
    runner = AgnoRunner(
        pipeline=cast(RetrievalPipeline, pipeline),
        settings=Settings.model_construct(max_agent_searches=2, agno_max_documents=8),
        core_prompt_path=core,
        envelope_prompt_path=envelope,
        agent=fake_agent,
    )
    fake_agent.session = runner.session

    answer = runner.ask(
        "pergunta",
        conversation=["Usuário: anterior", "Assistente: resposta anterior [S9]"],
    )

    assert answer.framework is FrameworkKind.AGNO
    assert answer.answer == "Resposta [S1]"
    assert answer.citations[0].chunk_id == "chunk-1"
    assert answer.evidence.steps[0].trace_id == "trace"
    assert pipeline.requests[0].conversation[-1].endswith("[fonte histórica]")


def test_agno_knowledge_uses_base_knowledge_without_custom_retriever(
    tmp_path: Path,
) -> None:
    pytest.importorskip("agno")
    core, envelope = _prompts(tmp_path)
    pipeline = RecordingPipeline()
    vector_db = CanonicalAgnoVectorDb(
        pipeline=cast(RetrievalPipeline, pipeline),
        max_documents=1,
    )
    vector_db.reset(["Assistente: resposta anterior [S9]"])

    documents = vector_db.search("pergunta", limit=8)

    assert len(documents) == 1
    assert documents[0].meta_data["source_id"] == "S1"
    assert "[S1]" in documents[0].content
    assert pipeline.requests[0].final_top_k == 1
    assert pipeline.requests[0].conversation[-1].endswith("[fonte histórica]")
    assert vector_db.search("   ") == []
    empty_vector_db = CanonicalAgnoVectorDb(
        pipeline=cast(RetrievalPipeline, EmptyPipeline()),
    )
    assert empty_vector_db.search("sem resultado") == []
    assert empty_vector_db.ledger.steps[0].source_ids == []

    settings = Settings(
        openrouter_api_key=SecretStr("test"),
        openrouter_chat_model="openai/gpt-4.1-mini",
        agno_max_documents=1,
    )
    agent = build_agno_knowledge_agent(
        vector_db=vector_db,
        settings=settings,
        core_prompt_path=core,
        envelope_prompt_path=envelope,
    )

    assert agent.name == "advanced_rag_agno_knowledge_agent"
    assert agent.knowledge is not None
    assert agent.knowledge.vector_db is vector_db
    assert agent.knowledge_retriever is None
    assert agent.search_knowledge is True
    assert agent.tool_call_limit == 2
    assert agent.telemetry is False


def test_agno_knowledge_runner_returns_canonical_evidence_contract(
    tmp_path: Path,
) -> None:
    class _FakeKnowledgeAgent:
        def __init__(self) -> None:
            self.vector_db: CanonicalAgnoVectorDb | None = None

        def run(self, question: str) -> SimpleNamespace:
            assert self.vector_db is not None
            assert "[fonte histórica]" in question
            assert "[S9]" not in question
            self.vector_db.search("pergunta")
            return SimpleNamespace(content="Resposta [S1]")

    core, envelope = _prompts(tmp_path)
    fake_agent = _FakeKnowledgeAgent()
    pipeline = RecordingPipeline()
    runner = AgnoKnowledgeRunner(
        pipeline=cast(RetrievalPipeline, pipeline),
        settings=Settings.model_construct(agno_max_documents=8),
        core_prompt_path=core,
        envelope_prompt_path=envelope,
        agent=fake_agent,
    )
    fake_agent.vector_db = runner.vector_db
    assert not hasattr(runner, "session")

    answer = runner.ask(
        "pergunta",
        conversation=["Usuário: anterior", "Assistente: resposta anterior [S9]"],
    )

    assert answer.framework is FrameworkKind.AGNO_KNOWLEDGE
    assert answer.answer == "Resposta [S1]"
    assert answer.citations[0].chunk_id == "chunk-1"
    assert answer.evidence.steps[0].trace_id == "trace"
    assert pipeline.requests[0].conversation[-1].endswith("[fonte histórica]")


def test_agno_knowledge_runner_rejects_unknown_citation(tmp_path: Path) -> None:
    class _UngroundedAgent:
        def run(self, question: str) -> SimpleNamespace:
            del question
            return SimpleNamespace(content="Resposta [S9]")

    core, envelope = _prompts(tmp_path)
    runner = AgnoKnowledgeRunner(
        pipeline=cast(RetrievalPipeline, EmptyPipeline()),
        settings=Settings.model_construct(agno_max_documents=8),
        core_prompt_path=core,
        envelope_prompt_path=envelope,
        agent=_UngroundedAgent(),
    )

    with pytest.raises(ValueError, match="unknown evidence"):
        runner.ask("pergunta")


def test_unknown_citation_is_rejected() -> None:
    evidence = EvidenceLedger().bundle()

    with pytest.raises(ValueError, match="unknown evidence"):
        citations_from_answer("Resposta [S9]", evidence)


def test_adk_document_scope_filters_and_sorts_manifest() -> None:
    manifest = KnowledgeManifest(
        documents=[
            KnowledgeDocument(
                source_id="old",
                source_name="old.pdf",
                title="Older guide",
                document_type="guide",
                published_date=datetime(2026, 3, 1, tzinfo=UTC),
                official_url="https://example.test/old",
            ),
            KnowledgeDocument(
                source_id="new",
                source_name="new.pdf",
                title="Current guide",
                document_type="guide",
                published_date=datetime(2026, 5, 15, tzinfo=UTC),
                official_url="https://example.test/new",
            ),
        ]
    )
    session = ADKSearchSession(pipeline=cast(RetrievalPipeline, FakePipeline()), manifest=manifest)

    result = session.search(
        query="guide",
        scope="documents",
        filters={
            "field": "document_type",
            "op": "eq",
            "value": "guide",
        },
        sort="published_desc",
        top_k=1,
    )

    assert result["sources"][0]["source_id"] == "S1"
