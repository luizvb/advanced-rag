"""Local Docling parser normalized to the canonical document contract."""

from __future__ import annotations

from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, cast

from advanced_rag.ingestion.idempotency import file_checksum, stable_id
from advanced_rag.models import ParsedDocument, ParsedElement, ParserKind


class DoclingParser:
    def parse(self, path: Path) -> ParsedDocument:
        source = path.expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        try:
            from docling.document_converter import DocumentConverter
        except ImportError as exc:
            raise RuntimeError("install the 'docling' extra: uv sync --extra docling") from exc

        result = DocumentConverter().convert(source)
        document = result.document
        markdown = str(document.export_to_markdown())
        export_text = getattr(document, "export_to_text", None)
        text = str(export_text()) if callable(export_text) else markdown
        checksum = file_checksum(source)
        elements = self._elements(document)
        try:
            parser_version = version("docling")
        except PackageNotFoundError:
            parser_version = "unknown"
        return ParsedDocument(
            document_id=stable_id(checksum, prefix="doc_"),
            source_path=str(source),
            source_name=source.name,
            checksum=checksum,
            parser=ParserKind.DOCLING,
            parser_version=parser_version,
            markdown=markdown,
            text=text,
            elements=elements,
            metadata={"format": source.suffix.lower().lstrip(".")},
        )

    @staticmethod
    def _elements(document: Any) -> list[ParsedElement]:
        iterate = getattr(document, "iterate_items", None)
        if not callable(iterate):
            return []
        output: list[ParsedElement] = []
        try:
            items = cast(Iterable[tuple[Any, Any]], iterate())
            for item, _level in items:
                value = getattr(item, "text", None)
                if not isinstance(value, str) or not value:
                    continue
                label = getattr(item, "label", type(item).__name__)
                label_value = getattr(label, "value", str(label))
                page: int | None = None
                provenance = getattr(item, "prov", None) or []
                if provenance:
                    page = getattr(provenance[0], "page_no", None)
                output.append(ParsedElement(kind=label_value, text=value, page=page))
        except (AttributeError, TypeError, ValueError):
            return []
        return output
