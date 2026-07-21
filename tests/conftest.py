from advanced_rag.models import ParsedDocument, ParsedElement, ParserKind


def make_document(markdown: str = "# Título\n\nConteúdo") -> ParsedDocument:
    return ParsedDocument(
        document_id="doc_test",
        source_path="/tmp/test.pdf",
        source_name="test.pdf",
        checksum="abc123",
        parser=ParserKind.DOCLING,
        parser_version="test",
        markdown=markdown,
        text=markdown,
        elements=[ParsedElement(kind="text", text="Conteúdo", page=2)],
        metadata={"tenant_id": "tenant-a"},
    )
