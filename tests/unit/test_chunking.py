from conftest import make_document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from advanced_rag.ingestion.chunking import HierarchicalChunker, LlamaIndexChunker


class FakeSentenceSplitter:
    def split_text(self, text: str) -> list[str]:
        midpoint = max(1, len(text) // 2)
        return [text[:midpoint], text[midpoint:]]


def test_chunk_ids_are_deterministic_and_sections_are_preserved() -> None:
    document = make_document("# Um\n\nConteúdo\n\n## Dois\n\nMais conteúdo")
    chunker = HierarchicalChunker(chunk_size=20, overlap=5)

    first = chunker.chunk(document)
    second = chunker.chunk(document)

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert first[0].section_path == ["Um"]
    assert first[-1].section_path == ["Um", "Dois"]


def test_prose_uses_langchain_token_aware_recursive_splitter() -> None:
    chunker = HierarchicalChunker(chunk_size=12, overlap=2)
    document = make_document(
        "# Seção\n\nPrimeiro parágrafo com várias palavras.\n\n"
        "Segundo parágrafo também contém informação relevante."
    )

    chunks = chunker.chunk(document)

    assert isinstance(chunker.text_splitter, RecursiveCharacterTextSplitter)
    assert len(chunks) > 1
    assert all(len(chunker.encoding.encode(chunk.text)) <= 12 for chunk in chunks)
    assert all("�" not in chunk.text for chunk in chunks)


def test_markdown_table_splits_by_row_and_repeats_header() -> None:
    rows = "\n".join(f"| item {index} | valor {index} |" for index in range(20))
    document = make_document(f"# Tabela\n\n| nome | valor |\n|---|---|\n{rows}")

    chunks = HierarchicalChunker(chunk_size=10, overlap=2).chunk(document)
    table_chunks = [chunk for chunk in chunks if chunk.metadata["is_table"]]

    assert len(table_chunks) > 1
    assert all("| nome | valor |" in chunk.text for chunk in table_chunks)
    assert any("item 0" in chunk.text for chunk in table_chunks)
    assert any("item 19" in chunk.text for chunk in table_chunks)


def test_html_table_is_canonicalized_with_structural_metadata() -> None:
    document = make_document(
        "# Benchmarks\n\n<table><thead><tr><th>Metric</th>"
        "<th>Version 2</th><th>Version 1</th></tr></thead><tbody><tr>"
        "<td>Requests per second</td><td>3469</td><td>2504</td>"
        "</tr></tbody></table>"
    )

    chunks = HierarchicalChunker(chunk_size=80, overlap=8).chunk(document)
    table = next(chunk for chunk in chunks if chunk.metadata["is_table"])

    assert "| Metric | Version 2 | Version 1 |" in table.text
    assert "| Requests per second | 3469 | 2504 |" in table.text
    assert table.metadata["table_metrics"] == ["Requests per second"]
    assert str(table.metadata["document_family"]).startswith("fam_")


def test_page_is_propagated_from_parser_elements() -> None:
    chunks = HierarchicalChunker().chunk(make_document())
    matched = next(chunk for chunk in chunks if "Conteúdo" in chunk.text)
    assert matched.page_start == 2
    assert matched.page_end == 2


def test_llama_index_chunker_preserves_shared_metadata_and_tables() -> None:
    document = make_document(
        "# Seção\n\nProsa suficiente para dividir.\n\n| nome | valor |\n|---|---|\n| a | 1 |"
    )
    chunks = LlamaIndexChunker(
        chunk_size=32,
        overlap=4,
        splitter=FakeSentenceSplitter(),
    ).chunk(document)

    assert any(chunk.metadata["is_table"] for chunk in chunks)
    assert all(chunk.metadata["chunker"] == "llama-index-sentence-v2" for chunk in chunks)
    assert all(chunk.metadata["chunk_size"] == 32 for chunk in chunks)
