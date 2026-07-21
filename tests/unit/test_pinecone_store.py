import json

import httpx
import pytest
import respx
from pydantic import SecretStr

from advanced_rag.config import Settings
from advanced_rag.models import Chunk
from advanced_rag.stores.base import FeatureUnavailableError
from advanced_rag.stores.pinecone_store import PINECONE_PREVIEW_VERSION, PineconeStore


@respx.mock
def test_pinecone_preview_rest_dense_search() -> None:
    control = respx.get("https://api.pinecone.io/indexes/test-index").mock(
        return_value=httpx.Response(200, json={"host": "test-index.pinecone.test"})
    )
    search = respx.post(
        "https://test-index.pinecone.test/namespaces/tenant-a/documents/search"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "matches": [
                    {
                        "_id": "chunk-1",
                        "_score": 0.9,
                        "body": "evidência",
                        "document_id": "doc-1",
                        "page_start": 2,
                    }
                ]
            },
        )
    )
    settings = Settings(
        pinecone_api_key=SecretStr("test"),
        pinecone_index="test-index",
        pinecone_namespace="tenant-a",
        embedding_dimension=128,
    )
    store = PineconeStore(settings)

    store.ensure_schema()
    hits = store.dense_search([0.0] * 128, 5)

    assert control.called
    assert search.called
    assert search.calls[0].request.headers["X-Pinecone-Api-Version"] == PINECONE_PREVIEW_VERSION
    assert hits[0].chunk_id == "chunk-1"
    assert hits[0].dense_score == 0.9


@respx.mock
def test_pinecone_lexical_preview_failure_is_explicit() -> None:
    respx.get("https://api.pinecone.io/indexes/test-index").mock(
        return_value=httpx.Response(200, json={"host": "test-index.pinecone.test"})
    )
    respx.post("https://test-index.pinecone.test/namespaces/default/documents/search").mock(
        return_value=httpx.Response(422, json={"message": "FTS unavailable"})
    )
    store = PineconeStore(
        Settings(
            pinecone_api_key=SecretStr("test"),
            pinecone_index="test-index",
            embedding_dimension=128,
        )
    )
    store.ensure_schema()

    with pytest.raises(FeatureUnavailableError, match="full-text"):
        store.lexical_search("teste", 5)


@respx.mock
def test_delete_document_uses_dense_sentinel_and_metadata_filter() -> None:
    respx.get("https://api.pinecone.io/indexes/test-index").mock(
        return_value=httpx.Response(200, json={"host": "test-index.pinecone.test"})
    )
    search = respx.post(
        "https://test-index.pinecone.test/namespaces/default/documents/search"
    ).mock(return_value=httpx.Response(200, json={"matches": []}))
    store = PineconeStore(
        Settings(
            pinecone_api_key=SecretStr("test"),
            pinecone_index="test-index",
            embedding_dimension=128,
        )
    )

    store.delete_document("doc-1")

    payload = json.loads(search.calls[0].request.content)
    score = payload["score_by"][0]
    assert score["type"] == "dense_vector"
    assert score["field"] == "embedding"
    assert len(score["values"]) == 128
    assert score["values"][0] == 1.0
    assert payload["filter"] == {"document_id": {"$eq": "doc-1"}}


@respx.mock
def test_upsert_batches_by_serialized_payload_size() -> None:
    from conftest import make_document

    respx.get("https://api.pinecone.io/indexes/test-index").mock(
        return_value=httpx.Response(200, json={"host": "test-index.pinecone.test"})
    )
    respx.post("https://test-index.pinecone.test/namespaces/default/documents/search").mock(
        return_value=httpx.Response(200, json={"matches": []})
    )
    upsert = respx.post(
        "https://test-index.pinecone.test/namespaces/default/documents/upsert"
    ).mock(return_value=httpx.Response(202, json={"upserted_count": 1}))
    settings = Settings(
        pinecone_api_key=SecretStr("test"),
        pinecone_index="test-index",
        embedding_dimension=128,
    )
    store = PineconeStore(settings)
    document = make_document()
    chunks = [
        Chunk(
            chunk_id=f"chunk-{index}",
            document_id=document.document_id,
            text="x" * 800_000,
            position=index,
            embedding=[0.0] * 128,
            embedding_model=settings.embedding_model,
        )
        for index in range(2)
    ]

    store.upsert(document, chunks)

    assert upsert.call_count == 2


def test_pinecone_reuses_injected_control_and_data_clients() -> None:
    control_requests = 0
    data_requests = 0

    def control_handler(request: httpx.Request) -> httpx.Response:
        nonlocal control_requests
        control_requests += 1
        return httpx.Response(
            200,
            json={"host": "test-index.pinecone.test"},
            request=request,
        )

    def data_handler(request: httpx.Request) -> httpx.Response:
        nonlocal data_requests
        data_requests += 1
        return httpx.Response(200, json={"matches": []}, request=request)

    control_client = httpx.Client(
        base_url="https://api.pinecone.io",
        transport=httpx.MockTransport(control_handler),
    )
    data_client = httpx.Client(transport=httpx.MockTransport(data_handler))
    store = PineconeStore(
        Settings(
            pinecone_api_key=SecretStr("test"),
            pinecone_index="test-index",
            embedding_dimension=128,
        ),
        control_client=control_client,
        data_client=data_client,
    )

    store.dense_search([0.0] * 128, 5)
    store.dense_search([0.0] * 128, 5)

    assert control_requests == 1
    assert data_requests == 2
    store.close()
