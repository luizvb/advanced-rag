import pytest

from advanced_rag.retrieval.filtering import sanitize_inferred_filter
from advanced_rag.retrieval.filters import (
    compile_pinecone,
    compile_postgres,
    compile_qdrant,
    parse_filters,
)


def test_nested_filter_compiles_for_both_backends() -> None:
    group = parse_filters(
        {
            "and": [
                {"field": "tenant_id", "op": "eq", "value": "acme"},
                {
                    "or": [
                        {"field": "page_start", "op": "gte", "value": 2},
                        {"field": "parser", "op": "in", "value": ["docling"]},
                    ]
                },
            ]
        }
    )

    pinecone = compile_pinecone(group)
    qdrant = compile_qdrant(group)
    sql, parameters = compile_postgres(group)

    assert pinecone == {
        "$and": [
            {"tenant_id": {"$eq": "acme"}},
            {
                "$or": [
                    {"page_start": {"$gte": 2}},
                    {"parser": {"$in": ["docling"]}},
                ]
            },
        ]
    }
    assert "metadata ->> 'tenant_id' = %s" in sql
    assert "page_start >= %s" in sql
    assert parameters == ["acme", 2, ["docling"]]
    assert qdrant == {
        "must": [
            {"key": "tenant_id", "match": {"value": "acme"}},
            {
                "should": [
                    {"key": "page_start", "range": {"gte": 2}},
                    {"key": "parser", "match": {"any": ["docling"]}},
                ]
            },
        ]
    }


def test_unknown_filter_field_is_rejected() -> None:
    with pytest.raises(ValueError, match="not allowed"):
        parse_filters({"field": "embedding", "op": "eq", "value": "attack"})


def test_empty_in_filter_is_rejected_by_postgres_compiler() -> None:
    group = parse_filters({"field": "parser", "op": "in", "value": []})
    with pytest.raises(ValueError, match="non-empty"):
        compile_postgres(group)
    with pytest.raises(ValueError, match="non-empty"):
        compile_qdrant(group)


def test_inferred_filter_drops_invalid_natural_language_document_type() -> None:
    sanitized = sanitize_inferred_filter(
        {
            "and": [
                {"field": "file_year", "op": "eq", "value": 2026},
                {
                    "field": "document_type",
                    "op": "eq",
                    "value": "apresentação de resultados",
                },
            ]
        }
    )

    assert sanitized == {"and": [{"field": "file_year", "op": "eq", "value": 2026}]}
