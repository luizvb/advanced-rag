import pytest

from advanced_rag.models import SearchHit
from advanced_rag.retrieval.fusion import reciprocal_rank_fusion


def hit(chunk_id: str, *, dense: float | None = None, lexical: float | None = None) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        document_id=f"doc_{chunk_id}",
        text=chunk_id,
        dense_score=dense,
        lexical_score=lexical,
    )


def test_rrf_deduplicates_and_rewards_cross_channel_hits() -> None:
    fused = reciprocal_rank_fusion(
        [
            [hit("a", dense=0.9), hit("b", dense=0.8)],
            [hit("b", lexical=0.7), hit("c", lexical=0.6)],
        ],
        k=60,
        top_k=3,
    )

    assert [item.chunk_id for item in fused] == ["b", "a", "c"]
    assert fused[0].dense_score == 0.8
    assert fused[0].lexical_score == 0.7
    assert fused[0].fused_score == pytest.approx(1 / 62 + 1 / 61)
    assert [item.rank for item in fused] == [1, 2, 3]


def test_rrf_diversifies_documents_and_families_before_relaxing_caps() -> None:
    first = [
        SearchHit(
            chunk_id=f"a-{index}",
            document_id="doc-a",
            text="a",
            metadata={"document_family": "family-a"},
        )
        for index in range(4)
    ]
    first.extend(
        [
            SearchHit(
                chunk_id="b-1",
                document_id="doc-b",
                text="b",
                metadata={"document_family": "family-b"},
            ),
            SearchHit(
                chunk_id="c-1",
                document_id="doc-c",
                text="c",
                metadata={"document_family": "family-c"},
            ),
        ]
    )

    fused = reciprocal_rank_fusion(
        [first],
        top_k=4,
        max_per_document=2,
        max_per_family=2,
    )

    assert [item.document_id for item in fused] == ["doc-a", "doc-a", "doc-b", "doc-c"]
