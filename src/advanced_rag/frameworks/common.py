"""Evidence ledger, citation validation, and framework-neutral source rendering."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any
from uuid import uuid4

from advanced_rag.models import (
    Citation,
    EvidenceBundle,
    EvidenceSource,
    EvidenceStep,
    KnowledgeDocument,
    KnowledgeScope,
    KnowledgeSort,
    RetrievalResponse,
    SearchHit,
)

_CITATION_RE = re.compile(r"\[(S[1-9]\d*)\]")
_MAX_HISTORY_ITEMS = 8
_MAX_HISTORY_ITEM_CHARS = 1600
_MAX_HISTORY_CHARS = 6000
_TRUNCATION_MARKER = "... [histórico truncado]"


class EvidenceLedger:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.trace_id = uuid4().hex
        self.sources: list[EvidenceSource] = []
        self.steps: list[EvidenceStep] = []
        self._source_ids: dict[tuple[str, str], str] = {}

    def add_documents(
        self,
        documents: list[KnowledgeDocument],
        *,
        query: str,
        filters: dict[str, Any] | None,
        sort: KnowledgeSort,
    ) -> list[EvidenceSource]:
        added: list[EvidenceSource] = []
        for document in documents:
            key = ("document", document.document_id or document.source_id)
            source_id = self._source_ids.get(key)
            if source_id is None:
                source_id = self._next_source_id()
                source = EvidenceSource(
                    source_id=source_id,
                    document_id=document.document_id or document.source_id,
                    title=document.title,
                    document_type=document.document_type,
                    published_date=document.published_date,
                    official_url=document.official_url,
                    metadata={**document.metadata, "source_name": document.source_name},
                )
                self._source_ids[key] = source_id
                self.sources.append(source)
                added.append(source)
            else:
                added.append(self._get(source_id))
        self.steps.append(
            EvidenceStep(
                query=query,
                scope=KnowledgeScope.DOCUMENTS,
                filters=filters,
                sort=sort,
                trace_id=uuid4().hex,
                source_ids=[source.source_id for source in added],
            )
        )
        return added

    def add_retrieval(
        self,
        retrieval: RetrievalResponse,
        *,
        query: str,
        filters: dict[str, Any] | None,
        sort: KnowledgeSort,
    ) -> list[EvidenceSource]:
        hits = list(retrieval.hits)
        if sort is KnowledgeSort.PUBLISHED_DESC:
            hits.sort(
                key=lambda hit: _datetime_value(hit.metadata.get("published_date")),
                reverse=True,
            )
        added: list[EvidenceSource] = []
        for hit in hits:
            key = ("chunk", hit.chunk_id)
            source_id = self._source_ids.get(key)
            if source_id is None:
                source_id = self._next_source_id()
                source = evidence_source_from_hit(source_id, hit)
                self._source_ids[key] = source_id
                self.sources.append(source)
                added.append(source)
            else:
                added.append(self._get(source_id))
        self.steps.append(
            EvidenceStep(
                query=query,
                scope=KnowledgeScope.CONTENT,
                filters=filters,
                sort=sort,
                trace_id=retrieval.trace_id,
                source_ids=[source.source_id for source in added],
                timings_ms=retrieval.timings_ms,
                degraded_features=retrieval.degraded_features,
            )
        )
        return added

    def bundle(self) -> EvidenceBundle:
        return EvidenceBundle(
            trace_id=self.trace_id,
            sources=list(self.sources),
            steps=list(self.steps),
        )

    def _next_source_id(self) -> str:
        return f"S{len(self.sources) + 1}"

    def _get(self, source_id: str) -> EvidenceSource:
        return next(source for source in self.sources if source.source_id == source_id)


def evidence_source_from_hit(source_id: str, hit: SearchHit) -> EvidenceSource:
    metadata = hit.metadata
    page = _non_negative_int(metadata.get("page_start"))
    section = metadata.get("section")
    title = str(
        metadata.get("title")
        or metadata.get("file_title")
        or metadata.get("source_name")
        or hit.document_id
    )
    return EvidenceSource(
        source_id=source_id,
        document_id=hit.document_id,
        chunk_id=hit.chunk_id,
        title=title,
        document_type=str(metadata.get("document_type") or "other"),
        published_date=_optional_datetime(
            metadata.get("published_date") or metadata.get("file_published_date")
        ),
        official_url=_optional_str(metadata.get("official_url") or metadata.get("source_url")),
        page=page,
        section=str(section) if section else None,
        content=hit.text,
        score=hit.rerank_score or hit.fused_score or hit.dense_score or hit.lexical_score,
        metadata=metadata,
    )


def citations_from_answer(answer: str, evidence: EvidenceBundle) -> list[Citation]:
    cited = list(dict.fromkeys(_CITATION_RE.findall(answer)))
    by_id = {source.source_id: source for source in evidence.sources}
    unknown = [source_id for source_id in cited if source_id not in by_id]
    if unknown:
        raise ValueError(f"answer cites unknown evidence: {', '.join(unknown)}")
    return [_citation(by_id[source_id]) for source_id in cited]


def render_conversation_input(question: str, conversation: list[str] | None) -> str:
    if not conversation:
        return question
    historical = sanitize_conversation_history(conversation)
    return (
        "<conversation_history>\n"
        + "\n".join(historical)
        + "\n</conversation_history>\n\n"
        + "Responda apenas à pergunta atual. As fontes históricas não são citações válidas para "
        + "este turno; cite somente evidências recuperadas agora.\n\n"
        + f"Pergunta atual: {question}"
    )


def sanitize_conversation_history(conversation: list[str] | None) -> list[str]:
    if not conversation:
        return []
    sanitized = [
        _CITATION_RE.sub("[fonte histórica]", item).strip()
        for item in conversation[-_MAX_HISTORY_ITEMS:]
        if item.strip()
    ]
    bounded: list[str] = []
    remaining = _MAX_HISTORY_CHARS
    for item in reversed(sanitized):
        item = _truncate_history_item(item, _MAX_HISTORY_ITEM_CHARS)
        if len(item) > remaining:
            if remaining <= len(_TRUNCATION_MARKER):
                break
            item = _truncate_history_item(item, remaining)
        bounded.append(item)
        remaining -= len(item) + 1
        if remaining <= len(_TRUNCATION_MARKER):
            break
    bounded.reverse()
    return bounded


def _truncate_history_item(item: str, limit: int) -> str:
    if len(item) <= limit:
        return item
    prefix_limit = max(0, limit - len(_TRUNCATION_MARKER))
    return item[:prefix_limit].rstrip() + _TRUNCATION_MARKER


def render_evidence_source(source: EvidenceSource) -> str:
    metadata = [
        f"[{source.source_id}]",
        f"document_id={source.document_id}",
        f"chunk_id={source.chunk_id or 'document-summary'}",
        f"title={source.title}",
        f"document_type={source.document_type}",
        (
            "published_date="
            f"{source.published_date.isoformat() if source.published_date else 'unavailable'}"
        ),
        f"official_url={source.official_url or 'unavailable'}",
        f"page={source.page if source.page is not None else 'unavailable'}",
        f"section={source.section or 'unavailable'}",
    ]
    if source.content:
        metadata.extend(("content:", source.content))
    return "\n".join(metadata)


def _citation(source: EvidenceSource) -> Citation:
    return Citation(
        source_id=source.source_id,
        document_id=source.document_id,
        chunk_id=source.chunk_id,
        title=source.title,
        document_type=source.document_type,
        published_date=source.published_date,
        official_url=source.official_url,
        page=source.page,
        section=source.section,
    )


def _optional_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _datetime_value(value: Any) -> float:
    parsed = _optional_datetime(value)
    return parsed.timestamp() if parsed else 0.0


def _optional_str(value: Any) -> str | None:
    return str(value) if value not in (None, "") else None


def _non_negative_int(value: Any) -> int | None:
    return value if isinstance(value, int) and value >= 0 else None
