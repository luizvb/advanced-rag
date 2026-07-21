import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import httpx
from pydantic import SecretStr

from advanced_rag.config import Settings
from advanced_rag.embeddings.openrouter_gemini import OpenRouterEmbeddingProvider
from advanced_rag.embeddings.voyage import VoyageEmbeddingProvider


def test_embedding_provider_sets_input_type_and_preserves_order() -> None:
    requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        data = [
            {"index": index, "embedding": [float(index), *([1.0] * 127)]}
            for index, _value in enumerate(payload["input"])
        ]
        return httpx.Response(200, json={"data": list(reversed(data))})

    client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://openrouter.test"
    )
    settings = Settings(openrouter_api_key=SecretStr("test"), embedding_dimension=128)
    provider = OpenRouterEmbeddingProvider(settings, client=client, cache_path=None)

    vectors = provider.embed_documents(["a", "b"])

    assert vectors[0][0] == 0.0
    assert vectors[1][0] == 1.0
    assert requests[0]["input_type"] == "search_document"
    assert requests[0]["dimensions"] == 128


def test_shared_embedding_provider_serializes_cache_misses(tmp_path: Path) -> None:
    requests = 0
    lock = Lock()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        with lock:
            requests += 1
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [1.0] * 128}]},
            request=request,
        )

    client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://openrouter.test"
    )
    provider = OpenRouterEmbeddingProvider(
        Settings(openrouter_api_key=SecretStr("test"), embedding_dimension=128),
        client=client,
        cache_path=tmp_path / "embeddings.sqlite3",
    )

    with ThreadPoolExecutor(max_workers=4) as executor:
        vectors = list(executor.map(provider.embed_query, ["mesma pergunta"] * 4))

    assert vectors == [[1.0] * 128] * 4
    assert requests == 1


def test_query_variants_are_embedded_in_one_ordered_batch() -> None:
    requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": index, "embedding": [float(index), *([1.0] * 127)]}
                    for index, _value in enumerate(payload["input"])
                ]
            },
            request=request,
        )

    provider = OpenRouterEmbeddingProvider(
        Settings(openrouter_api_key=SecretStr("test"), embedding_dimension=128),
        client=httpx.Client(
            transport=httpx.MockTransport(handler),
            base_url="https://openrouter.test",
        ),
        cache_path=None,
    )

    vectors = provider.embed_queries(["original", "rewrite"])

    assert len(requests) == 1
    assert requests[0]["input"] == ["original", "rewrite"]
    assert requests[0]["input_type"] == "search_query"
    assert [vector[0] for vector in vectors] == [0.0, 1.0]


def test_voyage_embedding_provider_uses_retrieval_input_types() -> None:
    requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": index, "embedding": [float(index), *([1.0] * 255)]}
                    for index, _value in enumerate(payload["input"])
                ],
                "usage": {"total_tokens": 4},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="https://voyage.test")
    settings = Settings(
        voyage_api_key=SecretStr("test"),
        embedding_model="voyage-4-large",
        embedding_dimension=256,
    )
    provider = VoyageEmbeddingProvider(settings, client=client, cache_path=None)

    documents = provider.embed_documents(["a", "b"])
    query = provider.embed_query("q")

    assert len(documents) == 2
    assert len(query) == 256
    assert requests[0]["input_type"] == "document"
    assert requests[1]["input_type"] == "query"
    assert requests[0]["output_dimension"] == 256
    assert requests[0]["truncation"] is False
