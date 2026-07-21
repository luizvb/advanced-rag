"""Reciprocal-rank fusion and chunk-level deduplication."""

from __future__ import annotations

from advanced_rag.models import SearchHit


def reciprocal_rank_fusion(
    result_sets: list[list[SearchHit]],
    *,
    k: int = 60,
    top_k: int = 30,
    max_per_document: int | None = None,
    max_per_family: int | None = None,
) -> list[SearchHit]:
    if k < 1 or top_k < 1:
        raise ValueError("k and top_k must be positive")
    by_id: dict[str, SearchHit] = {}
    scores: dict[str, float] = {}
    for result_set in result_sets:
        seen_in_list: set[str] = set()
        for rank, hit in enumerate(result_set, start=1):
            if hit.chunk_id in seen_in_list:
                continue
            seen_in_list.add(hit.chunk_id)
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            if hit.chunk_id not in by_id:
                by_id[hit.chunk_id] = hit.model_copy(deep=True)
            else:
                current = by_id[hit.chunk_id]
                current.dense_score = _maximum(current.dense_score, hit.dense_score)
                current.lexical_score = _maximum(current.lexical_score, hit.lexical_score)
    ordered = sorted(by_id.values(), key=lambda hit: (-scores[hit.chunk_id], hit.chunk_id))
    selected = diversify_hits(
        ordered,
        top_k=top_k,
        max_per_document=max_per_document,
        max_per_family=max_per_family,
    )
    for rank, hit in enumerate(selected, start=1):
        hit.fused_score = scores[hit.chunk_id]
        hit.rank = rank
    return selected


def diversify_hits(
    hits: list[SearchHit],
    *,
    top_k: int,
    max_per_document: int | None,
    max_per_family: int | None,
) -> list[SearchHit]:
    """Prefer document/family diversity, relaxing caps only to fill sparse results."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    selected: list[SearchHit] = []
    deferred: list[SearchHit] = []
    documents: dict[str, int] = {}
    families: dict[str, int] = {}
    for hit in hits:
        family = str(hit.metadata.get("document_family") or hit.document_id)
        document_full = (
            max_per_document is not None and documents.get(hit.document_id, 0) >= max_per_document
        )
        family_full = max_per_family is not None and families.get(family, 0) >= max_per_family
        if document_full or family_full:
            deferred.append(hit)
            continue
        selected.append(hit)
        documents[hit.document_id] = documents.get(hit.document_id, 0) + 1
        families[family] = families.get(family, 0) + 1
        if len(selected) == top_k:
            return selected
    for hit in deferred:
        if len(selected) == top_k:
            break
        selected.append(hit)
    return selected


def _maximum(left: float | None, right: float | None) -> float | None:
    values = [value for value in (left, right) if value is not None]
    return max(values) if values else None
