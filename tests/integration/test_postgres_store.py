import os
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import make_document

from advanced_rag.config import Settings
from advanced_rag.models import Chunk
from advanced_rag.retrieval.filters import parse_filters
from advanced_rag.stores.postgres_store import PostgresStore

pytestmark = pytest.mark.integration


@pytest.mark.skipif(os.getenv("RUN_POSTGRES_TESTS") != "1", reason="PostgreSQL opt-in")
def test_postgres_dense_lexical_filters_and_delete() -> None:
    settings = Settings()
    store = PostgresStore(settings)
    store.ensure_schema()
    document = make_document("# Política\n\nCancelamento permitido em sete dias.")
    vector = [1.0, *([0.0] * (settings.embedding_dimension - 1))]
    chunk = Chunk(
        chunk_id="chunk_postgres_integration",
        document_id=document.document_id,
        text="Cancelamento permitido em sete dias.",
        position=0,
        metadata={"tenant_id": "tenant-a", "section": "Política"},
        embedding=vector,
        embedding_model=settings.embedding_model,
    )
    try:
        store.upsert(document, [chunk])
        filters = parse_filters({"field": "tenant_id", "op": "eq", "value": "tenant-a"})

        with ThreadPoolExecutor(max_workers=2) as executor:
            dense_future = executor.submit(store.dense_search, vector, 5, filters)
            lexical_future = executor.submit(
                store.lexical_search,
                "cancelamento sete dias",
                5,
                filters,
            )
            dense = dense_future.result()
            lexical = lexical_future.result()

        assert dense[0].chunk_id == chunk.chunk_id
        assert lexical[0].chunk_id == chunk.chunk_id
    finally:
        store.delete_document(document.document_id)
        store.close()
