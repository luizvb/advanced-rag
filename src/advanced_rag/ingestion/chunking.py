"""Heading-aware parent/child chunking."""

from __future__ import annotations

import re
from typing import Protocol

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from advanced_rag.ingestion.idempotency import stable_id
from advanced_rag.ingestion.tables import (
    inspect_markdown_table,
    markdown_table_rows,
    normalize_html_tables,
)
from advanced_rag.knowledge import document_family_key
from advanced_rag.models import Chunk, ParsedDocument

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def _markdown_row(values: list[str]) -> str:
    return "| " + " | ".join(value.replace("|", "\\|").strip() for value in values) + " |"


def _markdown_table_prefix(header: list[str]) -> str:
    return "\n".join((_markdown_row(header), _markdown_row(["---"] * len(header))))


def _render_table_window(prefix: str, rows: list[list[str]]) -> str:
    return "\n".join((prefix, *(_markdown_row(row) for row in rows)))


class TextSplitter(Protocol):
    def split_text(self, text: str) -> list[str]: ...


class Chunker(Protocol):
    strategy: str
    chunk_size: int
    overlap: int

    def chunk(self, document: ParsedDocument) -> list[Chunk]: ...


class HierarchicalChunker:
    strategy = "langchain-hierarchical-v2"

    def __init__(self, chunk_size: int = 500, overlap: int = 75) -> None:
        if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
            raise ValueError("chunk_size must be positive and overlap smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.encoding = tiktoken.get_encoding("cl100k_base")
        self.text_splitter: TextSplitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=chunk_size,
            chunk_overlap=overlap,
        )

    def chunk(self, document: ParsedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        canonical_markdown = normalize_html_tables(document.markdown)
        for section_index, (section_path, content) in enumerate(self._sections(canonical_markdown)):
            parent_id = stable_id(document.document_id, *section_path, section_index, prefix="par_")
            for text, is_table, oversized_table_row in self._windows(content):
                if not text:
                    continue
                position = len(chunks)
                page_start, page_end = self._page_range(document, text)
                chunk_id = stable_id(
                    document.document_id,
                    document.checksum,
                    parent_id,
                    position,
                    text,
                    prefix="chk_",
                )
                table = inspect_markdown_table(text) if is_table else None
                family = document.metadata.get("document_family") or document_family_key(
                    str(document.metadata.get("title") or document.source_name)
                )
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        document_id=document.document_id,
                        parent_id=parent_id,
                        text=text,
                        position=position,
                        page_start=page_start,
                        page_end=page_end,
                        section_path=section_path,
                        metadata={
                            **document.metadata,
                            "source_name": document.source_name,
                            "parser": document.parser.value,
                            "parser_version": document.parser_version,
                            "checksum": document.checksum,
                            "section": " > ".join(section_path),
                            "page_start": page_start,
                            "page_end": page_end,
                            "is_table": is_table,
                            "table_headers": table.headers if table else [],
                            "table_metrics": table.metrics if table else [],
                            "oversized_table_row": oversized_table_row,
                            "document_family": family,
                            "chunker": self.strategy,
                            "chunk_size": self.chunk_size,
                            "chunk_overlap": self.overlap,
                        },
                    )
                )
        return chunks

    def _windows(self, content: str) -> list[tuple[str, bool, bool]]:
        """Keep table rows with repeated headers; apply overlap only to prose blocks."""
        blocks: list[tuple[str, bool]] = []
        current: list[str] = []
        current_is_table: bool | None = None
        for line in content.splitlines():
            is_table = line.strip().startswith("|") and line.strip().endswith("|")
            if current_is_table is not None and is_table != current_is_table and line.strip():
                blocks.append(("\n".join(current).strip(), current_is_table))
                current = []
            current.append(line)
            if line.strip():
                current_is_table = is_table
        if current:
            blocks.append(("\n".join(current).strip(), bool(current_is_table)))

        windows: list[tuple[str, bool, bool]] = []
        for block, is_table in blocks:
            if not block:
                continue
            if is_table:
                windows.extend(self._split_table(block))
                continue
            for split in self._split_prose(block):
                text = split.strip()
                if text:
                    windows.append((text, False, False))
        return windows

    def _split_table(self, value: str) -> list[tuple[str, bool, bool]]:
        rows = markdown_table_rows(value)
        if not rows:
            return [(value, True, False)]
        width = max(len(row) for row in rows)
        header = rows[0] + [""] * (width - len(rows[0]))
        prefix = _markdown_table_prefix(header)
        data_rows = [row + [""] * (width - len(row)) for row in rows[1:]]
        if not data_rows:
            return [(prefix, True, len(self.encoding.encode(prefix)) > self.chunk_size)]
        windows: list[tuple[str, bool, bool]] = []
        current: list[list[str]] = []
        for row in data_rows:
            candidate = _render_table_window(prefix, [*current, row])
            if current and len(self.encoding.encode(candidate)) > self.chunk_size:
                rendered = _render_table_window(prefix, current)
                windows.append((rendered, True, False))
                current = [row]
            else:
                current.append(row)
            single = _render_table_window(prefix, current)
            if len(current) == 1 and len(self.encoding.encode(single)) > self.chunk_size:
                windows.append((single, True, True))
                current = []
        if current:
            windows.append((_render_table_window(prefix, current), True, False))
        return windows

    def _split_prose(self, text: str) -> list[str]:
        return self.text_splitter.split_text(text)

    @staticmethod
    def _page_range(document: ParsedDocument, text: str) -> tuple[int | None, int | None]:
        pages = [
            element.page
            for element in document.elements
            if element.page is not None
            and element.text[:80].strip()
            and element.text[:80].strip() in text
        ]
        return (min(pages), max(pages)) if pages else (None, None)

    @staticmethod
    def _sections(markdown: str) -> list[tuple[list[str], str]]:
        hierarchy: list[str] = []
        current: list[str] = []
        output: list[tuple[list[str], str]] = []
        for line in markdown.splitlines():
            match = HEADING.match(line)
            if match:
                if current:
                    output.append((hierarchy.copy(), "\n".join(current).strip()))
                    current = []
                level = len(match.group(1))
                hierarchy = hierarchy[: level - 1]
                hierarchy.append(match.group(2))
                current.append(line)
            else:
                current.append(line)
        if current:
            output.append((hierarchy.copy(), "\n".join(current).strip()))
        return [(path, text) for path, text in output if text]


class LlamaIndexChunker(HierarchicalChunker):
    """Heading/table-aware wrapper around LlamaIndex's sentence splitter."""

    strategy = "llama-index-sentence-v2"

    def __init__(
        self,
        chunk_size: int = 512,
        overlap: int = 64,
        *,
        splitter: TextSplitter | None = None,
    ) -> None:
        super().__init__(chunk_size=chunk_size, overlap=overlap)
        if splitter is None:
            try:
                from llama_index.core.node_parser import SentenceSplitter
            except ImportError as exc:
                raise RuntimeError(
                    "install the 'llama-index' extra: uv sync --extra llama-index"
                ) from exc
            splitter = SentenceSplitter(
                chunk_size=chunk_size,
                chunk_overlap=overlap,
            )
        self.text_splitter = splitter
