"""Validated document catalog persisted beside vectorized knowledge content."""

from __future__ import annotations

import os
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator

from advanced_rag.ingestion.idempotency import stable_id
from advanced_rag.models import KnowledgeDocument, KnowledgeSort
from advanced_rag.retrieval.filters import FilterClause, FilterGroup, FilterOperator, parse_filters


class KnowledgeManifest(BaseModel):
    version: int = 1
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    documents: list[KnowledgeDocument] = Field(default_factory=list)

    @model_validator(mode="after")
    def source_ids_must_be_unique(self) -> KnowledgeManifest:
        source_ids = [document.source_id for document in self.documents]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("knowledge manifest contains duplicate source_id values")
        return self

    @classmethod
    def load(cls, path: Path) -> KnowledgeManifest:
        if not path.exists():
            return cls()
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"knowledge manifest must be an object: {path}")
        return cls.model_validate(payload)

    def persist(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f"{path.suffix}.tmp")
        payload = self.model_dump(mode="json", exclude_none=True)
        temporary.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        os.replace(temporary, path)

    def attach_document_id(self, source_id: str, document_id: str) -> None:
        updated: list[KnowledgeDocument] = []
        found = False
        for document in self.documents:
            if document.source_id == source_id:
                updated.append(document.model_copy(update={"document_id": document_id}))
                found = True
            else:
                updated.append(document)
        if not found:
            raise KeyError(f"source_id not found in knowledge manifest: {source_id}")
        self.documents = updated
        self.generated_at = datetime.now(UTC)

    def by_source_name(self, source_name: str) -> KnowledgeDocument:
        matches = [item for item in self.documents if item.source_name == source_name]
        if len(matches) != 1:
            raise ValueError(
                f"expected one manifest entry for source_name={source_name!r}, got {len(matches)}"
            )
        return matches[0]

    def search(
        self,
        query: str,
        *,
        filters: dict[str, Any] | None = None,
        sort: KnowledgeSort = KnowledgeSort.RELEVANCE,
        top_k: int = 8,
        deduplicate: bool = True,
    ) -> list[KnowledgeDocument]:
        group = parse_filters(filters)
        candidates = [item for item in self.documents if _matches_filter(item, group)]
        scored = [(item, _relevance(query, item)) for item in candidates]
        if sort is KnowledgeSort.PUBLISHED_DESC:
            scored.sort(
                key=lambda pair: (_timestamp(pair[0].published_date), pair[1], pair[0].source_id),
                reverse=True,
            )
        else:
            scored.sort(
                key=lambda pair: (pair[1], _timestamp(pair[0].published_date), pair[0].source_id),
                reverse=True,
            )
        ordered = [item for item, _score in scored]
        if deduplicate:
            ordered = _deduplicate_variants(ordered)
        return ordered[:top_k]


def apply_knowledge_metadata(
    metadata: dict[str, Any], document: KnowledgeDocument
) -> dict[str, Any]:
    return {
        **metadata,
        **document.metadata,
        "source_id": document.source_id,
        "source_name": document.source_name,
        "title": document.title,
        "document_type": document.document_type,
        "published_date": document.published_date.isoformat() if document.published_date else None,
        "official_url": document.official_url,
        "tenant_id": document.tenant_id,
        "document_family": document_family_key(document.title),
    }


def document_family_key(title: str) -> str:
    """Group common editable/form variants without coupling retrieval to a source."""
    normalized = _normalize(title)
    variant_tokens = {
        "editavel",
        "editable",
        "forms",
        "form",
        "arquivo",
        "download",
        "pdf",
        "xlsx",
        "xls",
    }
    canonical = " ".join(
        token for token in re.findall(r"[a-z0-9]+", normalized) if token not in variant_tokens
    )
    return stable_id(canonical, prefix="fam_")


def _normalize(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value.strip().lower())
    return " ".join(normalized.encode("ascii", "ignore").decode("ascii").split())


def _relevance(query: str, document: KnowledgeDocument) -> int:
    terms = set(re.findall(r"[a-z0-9]{2,}", _normalize(query)))
    haystack = _normalize(
        " ".join(
            filter(
                None,
                (
                    document.title,
                    document.document_type.replace("_", " "),
                    document.source_name,
                ),
            )
        )
    )
    return sum(1 for term in terms if term in haystack)


def _timestamp(value: datetime | None) -> float:
    return value.timestamp() if value else 0.0


def _deduplicate_variants(documents: list[KnowledgeDocument]) -> list[KnowledgeDocument]:
    selected: dict[str, KnowledgeDocument] = {}
    order: list[str] = []
    for document in documents:
        family = str(
            document.metadata.get("document_family")
            or document_family_key(document.title)
        )
        current = selected.get(family)
        if current is None:
            selected[family] = document
            order.append(family)
        elif _variant_penalty(document.title) < _variant_penalty(current.title):
            selected[family] = document
    return [selected[family] for family in order]


def _variant_penalty(title: str) -> int:
    normalized = _normalize(title)
    return sum(
        token in normalized.split()
        for token in ("editavel", "editable", "forms", "form", "download")
    )


def _matches_filter(document: KnowledgeDocument, group: FilterGroup | None) -> bool:
    if group is None or not group.clauses:
        return True
    values = [_matches_node(document, clause) for clause in group.clauses]
    return all(values) if group.logic == "and" else any(values)


def _matches_node(document: KnowledgeDocument, node: FilterClause | FilterGroup) -> bool:
    if isinstance(node, FilterGroup):
        return _matches_filter(document, node)
    value = _document_value(document, node.field)
    expected = node.value
    if isinstance(value, datetime) and isinstance(expected, str):
        try:
            expected = datetime.fromisoformat(expected.replace("Z", "+00:00"))
        except ValueError:
            return False
    if node.op is FilterOperator.EQ:
        return value == expected
    if node.op is FilterOperator.IN:
        return isinstance(expected, list) and value in expected
    if value is None:
        return False
    try:
        if node.op is FilterOperator.GT:
            return bool(value > expected)
        if node.op is FilterOperator.GTE:
            return bool(value >= expected)
        if node.op is FilterOperator.LT:
            return bool(value < expected)
        if node.op is FilterOperator.LTE:
            return bool(value <= expected)
    except TypeError:
        return False
    return False


def _document_value(document: KnowledgeDocument, field: str) -> Any:
    aliases: dict[str, Any] = {
        "document_id": document.document_id,
        "source_id": document.source_id,
        "source_name": document.source_name,
        "file_name_original": document.source_name,
        "title": document.title,
        "file_title": document.title,
        "document_type": document.document_type,
        "published_date": document.published_date,
        "file_published_date": document.published_date,
        "official_url": document.official_url,
        "tenant_id": document.tenant_id,
    }
    return aliases.get(field, document.metadata.get(field))
