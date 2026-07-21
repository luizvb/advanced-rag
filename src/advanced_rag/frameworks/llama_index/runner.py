"""Native LlamaIndex retriever/query-engine adapter over canonical knowledge stores."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any

import tiktoken
from pydantic import PrivateAttr

from advanced_rag.frameworks.common import (
    EvidenceLedger,
    citations_from_answer,
    render_conversation_input,
    render_evidence_source,
    sanitize_conversation_history,
)
from advanced_rag.generation import OpenRouterChatClient
from advanced_rag.knowledge import KnowledgeManifest
from advanced_rag.models import (
    AnswerWithCitations,
    FrameworkKind,
    KnowledgeDocument,
    KnowledgeSort,
    RetrievalRequest,
    RetrievalResponse,
    SearchHit,
)
from advanced_rag.retrieval.pipeline import RetrievalPipeline


class LlamaIndexRunner:
    """Use LlamaIndex's native retriever and response synthesizer without a function tool."""

    def __init__(
        self,
        *,
        pipeline: RetrievalPipeline,
        chat_client: OpenRouterChatClient,
        core_prompt_path: Path,
        envelope_prompt_path: Path,
        manifest: KnowledgeManifest | None = None,
        max_catalog_documents: int = 6,
        max_content_chunks: int = 8,
        context_token_limit: int = 6000,
        num_output: int = 1024,
    ) -> None:
        self.pipeline = pipeline
        self.chat_client = chat_client
        self.manifest = manifest or KnowledgeManifest()
        self.ledger = EvidenceLedger()
        self.max_catalog_documents = max_catalog_documents
        self.max_content_chunks = max_content_chunks
        self.context_token_limit = context_token_limit
        self.num_output = num_output
        self.encoding = tiktoken.get_encoding("cl100k_base")
        self.system_prompt = _prompt_bundle(core_prompt_path, envelope_prompt_path)
        self._current_question = ""
        self._conversation: list[str] = []
        self.query_engine = self._build_query_engine()

    def ask(self, question: str, *, conversation: list[str] | None = None) -> AnswerWithCitations:
        self.ledger.reset()
        self._current_question = question
        self._conversation = sanitize_conversation_history(conversation)
        response = self.query_engine.query(render_conversation_input(question, conversation))
        answer = str(response).strip()
        evidence = self.ledger.bundle()
        return AnswerWithCitations(
            answer=answer,
            citations=citations_from_answer(answer, evidence),
            evidence=evidence,
            framework=FrameworkKind.LLAMA_INDEX,
        )

    def _build_query_engine(self) -> Any:
        try:
            from llama_index.core.indices.prompt_helper import PromptHelper
            from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata
            from llama_index.core.prompts import PromptTemplate
            from llama_index.core.query_engine import RetrieverQueryEngine
            from llama_index.core.response_synthesizers import (
                ResponseMode,
                get_response_synthesizer,
            )
            from llama_index.core.retrievers import BaseRetriever
            from llama_index.core.schema import (
                NodeRelationship,
                NodeWithScore,
                QueryBundle,
                RelatedNodeInfo,
                TextNode,
            )
        except ImportError as exc:
            raise RuntimeError(
                "install the 'llama-index' extra: uv sync --extra llama-index"
            ) from exc

        outer = self

        class NativeKnowledgeRetriever(BaseRetriever):
            def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
                question = outer._current_question or query_bundle.query_str
                retrieval = outer.pipeline.retrieve(
                    RetrievalRequest(
                        query=question,
                        conversation=outer._conversation,
                    )
                )
                documents = _catalog_for_retrieval(
                    outer.manifest,
                    question,
                    retrieval,
                    top_k=outer.max_catalog_documents,
                )
                documents = _bounded_catalog_documents(
                    documents,
                    token_limit=outer.context_token_limit,
                    encoding=outer.encoding,
                )
                document_sources = outer.ledger.add_documents(
                    documents,
                    query=question,
                    filters=None,
                    sort=KnowledgeSort.RELEVANCE,
                )
                catalog_tokens = sum(
                    len(outer.encoding.encode(render_evidence_source(source)))
                    for source in document_sources
                )
                bounded_retrieval = retrieval.model_copy(
                    update={
                        "hits": _bounded_content_hits(
                            retrieval.hits,
                            max_chunks=outer.max_content_chunks,
                            token_limit=max(
                                1,
                                outer.context_token_limit - catalog_tokens,
                            ),
                            encoding=outer.encoding,
                        )
                    }
                )
                content_sources = outer.ledger.add_retrieval(
                    bounded_retrieval,
                    query=question,
                    filters=None,
                    sort=KnowledgeSort.RELEVANCE,
                )
                output: list[NodeWithScore] = []
                document_nodes: dict[str, TextNode] = {}
                scores_by_document = {hit.document_id: _hit_score(hit) for hit in retrieval.hits}
                for source in document_sources:
                    node = TextNode(
                        text=render_evidence_source(source),
                        id_=f"document-{source.source_id}",
                        metadata={
                            "source_id": source.source_id,
                            "document_id": source.document_id,
                            "node_level": "document",
                        },
                        excluded_llm_metadata_keys=[
                            "source_id",
                            "document_id",
                            "node_level",
                        ],
                    )
                    document_nodes[source.document_id] = node
                    output.append(
                        NodeWithScore(
                            node=node,
                            score=scores_by_document.get(source.document_id, 0.5),
                        )
                    )
                for source in content_sources:
                    parent = document_nodes.get(source.document_id)
                    relationships = (
                        {NodeRelationship.PARENT: RelatedNodeInfo(node_id=parent.node_id)}
                        if parent
                        else {}
                    )
                    node = TextNode(
                        text=render_evidence_source(source),
                        id_=source.chunk_id or f"content-{source.source_id}",
                        metadata={
                            "source_id": source.source_id,
                            "document_id": source.document_id,
                            "node_level": "content",
                        },
                        excluded_llm_metadata_keys=[
                            "source_id",
                            "document_id",
                            "node_level",
                        ],
                        relationships=relationships,
                    )
                    if parent:
                        children = parent.relationships.setdefault(NodeRelationship.CHILD, [])
                        if isinstance(children, list):
                            children.append(RelatedNodeInfo(node_id=node.node_id))
                    output.append(
                        NodeWithScore(
                            node=node,
                            score=source.score,
                        )
                    )
                return output

        class OpenRouterLlamaIndexLLM(CustomLLM):
            _client: Any = PrivateAttr()

            def __init__(self, client: OpenRouterChatClient, system_prompt: str) -> None:
                super().__init__(system_prompt=system_prompt)
                self._client = client

            @property
            def metadata(self) -> LLMMetadata:
                return LLMMetadata(
                    context_window=128_000,
                    num_output=outer.num_output,
                    is_chat_model=False,
                    model_name=str(getattr(self._client, "model", "openrouter")),
                )

            def complete(
                self, prompt: str, formatted: bool = False, **kwargs: Any
            ) -> CompletionResponse:
                del formatted, kwargs
                text = self._client.complete(
                    system=self.system_prompt or "",
                    user=prompt,
                    temperature=0.0,
                    max_tokens=outer.num_output,
                )
                return CompletionResponse(text=text)

            def stream_complete(
                self, prompt: str, formatted: bool = False, **kwargs: Any
            ) -> Generator[CompletionResponse, None, None]:
                response = self.complete(prompt, formatted=formatted, **kwargs)
                yield CompletionResponse(text=response.text, delta=response.text)

        qa_template = PromptTemplate(
            "As fontes recuperadas estão abaixo. Analise somente essas fontes e siga as "
            "instruções de sistema.\n\n{context_str}\n\nPergunta: {query_str}\nResposta:"
        )
        llm = OpenRouterLlamaIndexLLM(self.chat_client, self.system_prompt)
        response_synthesizer = get_response_synthesizer(
            llm=llm,
            prompt_helper=PromptHelper.from_llm_metadata(llm.metadata),
            response_mode=ResponseMode.COMPACT,
            text_qa_template=qa_template,
        )
        return RetrieverQueryEngine(
            retriever=NativeKnowledgeRetriever(),
            response_synthesizer=response_synthesizer,
        )


def _prompt_bundle(core_path: Path, envelope_path: Path) -> str:
    return (
        core_path.read_text(encoding="utf-8").strip()
        + "\n\n"
        + envelope_path.read_text(encoding="utf-8").strip()
    )


def _catalog_for_retrieval(
    manifest: KnowledgeManifest,
    question: str,
    retrieval: RetrievalResponse,
    *,
    top_k: int,
) -> list[KnowledgeDocument]:
    if top_k <= 0:
        return []
    by_document_id = {
        document.document_id: document for document in manifest.documents if document.document_id
    }
    selected: list[KnowledgeDocument] = []
    seen_sources: set[str] = set()
    retrieved_quota = max(1, top_k // 3)
    for hit in retrieval.hits:
        document = by_document_id.get(hit.document_id)
        if document is not None and document.source_id not in seen_sources:
            selected.append(document)
            seen_sources.add(document.source_id)
        if len(selected) == retrieved_quota:
            break
    if selected:
        return selected
    filters = retrieval.inferred_filters if isinstance(retrieval.inferred_filters, dict) else None
    candidates = manifest.search(
        question,
        filters=filters,
        sort=KnowledgeSort.RELEVANCE,
        top_k=max(top_k * 4, top_k),
    )
    selected_types = {document.document_type for document in selected}
    for require_new_type in (True, False):
        for document in candidates:
            if document.source_id in seen_sources:
                continue
            if require_new_type and document.document_type in selected_types:
                continue
            selected.append(document)
            seen_sources.add(document.source_id)
            selected_types.add(document.document_type)
            if len(selected) == top_k:
                return selected
    return selected


def _hit_score(hit: SearchHit) -> float:
    return float(hit.rerank_score or hit.fused_score or hit.dense_score or hit.lexical_score or 0.0)


def _bounded_content_hits(
    hits: list[SearchHit],
    *,
    max_chunks: int,
    token_limit: int,
    encoding: Any,
) -> list[SearchHit]:
    """Keep the strongest complete chunks that fit the synthesis context budget."""
    selected: list[SearchHit] = []
    used_tokens = 0
    for hit in hits:
        metadata_text = " ".join(str(value) for value in hit.metadata.values() if value is not None)
        tokens = len(encoding.encode(f"{metadata_text}\n{hit.text}"))
        if selected and used_tokens + tokens > token_limit:
            continue
        selected.append(hit)
        used_tokens += tokens
        if len(selected) >= max_chunks:
            break
    return selected


def _bounded_catalog_documents(
    documents: list[KnowledgeDocument],
    *,
    token_limit: int,
    encoding: Any,
) -> list[KnowledgeDocument]:
    selected: list[KnowledgeDocument] = []
    used_tokens = 0
    for document in documents:
        tokens = len(encoding.encode(document.model_dump_json(exclude_none=True)))
        if selected and used_tokens + tokens > token_limit:
            continue
        selected.append(document)
        used_tokens += tokens
    return selected
