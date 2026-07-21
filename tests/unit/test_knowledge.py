from datetime import UTC, datetime
from pathlib import Path

from advanced_rag.knowledge import KnowledgeManifest, document_family_key
from advanced_rag.models import KnowledgeDocument, KnowledgeSort


def document(
    source_id: str,
    *,
    title: str,
    document_type: str,
    published_date: datetime,
) -> KnowledgeDocument:
    return KnowledgeDocument(
        source_id=source_id,
        source_name=f"{source_id}.pdf",
        title=title,
        document_type=document_type,
        published_date=published_date,
        official_url=f"https://example.test/{source_id}",
    )


def test_manifest_round_trip_searches_filters_and_recency(tmp_path: Path) -> None:
    manifest = KnowledgeManifest(
        documents=[
            document(
                "old",
                title="Product guide version 1",
                document_type="guide",
                published_date=datetime(2026, 3, 1, tzinfo=UTC),
            ),
            document(
                "new",
                title="Product guide version 2",
                document_type="guide",
                published_date=datetime(2026, 5, 15, tzinfo=UTC),
            ),
            document(
                "notice",
                title="Release notes",
                document_type="release_notes",
                published_date=datetime(2026, 6, 1, tzinfo=UTC),
            ),
        ]
    )
    path = tmp_path / "knowledge.yaml"
    manifest.persist(path)

    loaded = KnowledgeManifest.load(path)
    filtered = loaded.search(
        "product guide",
        filters={"field": "document_type", "op": "eq", "value": "guide"},
        sort=KnowledgeSort.PUBLISHED_DESC,
        top_k=2,
    )

    assert [item.source_id for item in filtered] == ["new", "old"]
    assert loaded.by_source_name("new.pdf").title == "Product guide version 2"


def test_manifest_rejects_ambiguous_source_name() -> None:
    item = document(
        "one",
        title="Documento",
        document_type="other",
        published_date=datetime(2026, 1, 1, tzinfo=UTC),
    )
    manifest = KnowledgeManifest(documents=[item, item.model_copy(update={"source_id": "two"})])

    try:
        manifest.by_source_name("one.pdf")
    except ValueError as exc:
        assert "expected one manifest entry" in str(exc)
    else:
        raise AssertionError("ambiguous source name must fail")


def test_manifest_deduplicates_editable_variants_and_prefers_canonical_title() -> None:
    published = datetime(2026, 5, 15, tzinfo=UTC)
    manifest = KnowledgeManifest(
        documents=[
            document(
                "editable",
                title="API Reference Editable",
                document_type="reference",
                published_date=published,
            ),
            document(
                "canonical",
                title="API Reference",
                document_type="reference",
                published_date=published,
            ),
        ]
    )

    matches = manifest.search("API reference", top_k=8)

    assert [item.source_id for item in matches] == ["canonical"]
    assert document_family_key(matches[0].title) == document_family_key("API Reference Editable")
