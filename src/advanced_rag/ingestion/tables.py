"""Dependency-free canonicalization and inspection for parser-produced tables."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from html.parser import HTMLParser

TABLE_BLOCK = re.compile(r"<table\b[^>]*>.*?</table\s*>", re.IGNORECASE | re.DOTALL)
MARKDOWN_SEPARATOR = re.compile(r"^\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?$")
@dataclass(frozen=True)
class TableMetadata:
    headers: list[str]
    metrics: list[str]


@dataclass(frozen=True)
class _HTMLCell:
    value: str
    is_header: bool
    rowspan: int = 1
    colspan: int = 1


class _HTMLTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[_HTMLCell]] = []
        self._row: list[_HTMLCell] | None = None
        self._cell: list[str] | None = None
        self._cell_is_header = False
        self._cell_colspan = 1
        self._cell_rowspan = 1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        normalized = tag.casefold()
        if normalized == "tr":
            self._row = []
        elif normalized in {"td", "th"}:
            if self._row is None:
                self._row = []
            self._cell = []
            self._cell_is_header = normalized == "th"
            raw_colspan = dict(attrs).get("colspan") or "1"
            try:
                self._cell_colspan = max(1, int(raw_colspan))
            except ValueError:
                self._cell_colspan = 1
            raw_rowspan = dict(attrs).get("rowspan") or "1"
            try:
                self._cell_rowspan = max(1, int(raw_rowspan))
            except ValueError:
                self._cell_rowspan = 1
        elif normalized == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        normalized = tag.casefold()
        if normalized in {"td", "th"} and self._cell is not None:
            value = _clean_cell("".join(self._cell))
            if self._row is None:
                self._row = []
            self._row.append(
                _HTMLCell(
                    value=value,
                    is_header=self._cell_is_header,
                    rowspan=self._cell_rowspan,
                    colspan=self._cell_colspan,
                )
            )
            self._cell = None
            self._cell_colspan = 1
            self._cell_rowspan = 1
        elif normalized == "tr" and self._row is not None:
            if any(cell.value for cell in self._row):
                self.rows.append(self._row)
            self._row = None


def normalize_html_tables(value: str) -> str:
    """Replace complete HTML table blocks with row-preserving Markdown tables."""

    def replace(match: re.Match[str]) -> str:
        parser = _HTMLTableParser()
        try:
            parser.feed(match.group(0))
            parser.close()
            rendered = _render_rows(parser.rows)
        except (ValueError, TypeError):
            return match.group(0)
        return f"\n{rendered}\n" if rendered else match.group(0)

    return TABLE_BLOCK.sub(replace, value)


def markdown_table_rows(value: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in value.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or not stripped.endswith("|"):
            continue
        if MARKDOWN_SEPARATOR.match(stripped):
            continue
        rows.append([_clean_cell(cell) for cell in stripped.strip("|").split("|")])
    return rows


def inspect_markdown_table(value: str) -> TableMetadata:
    rows = markdown_table_rows(value)
    if not rows:
        return TableMetadata(headers=[], metrics=[])
    headers = _unique(rows[0])
    metrics = _unique(row[0] for row in rows[1:] if row)
    return TableMetadata(headers=headers, metrics=metrics)


def _render_rows(rows: list[list[_HTMLCell]]) -> str:
    if not rows:
        return ""
    expanded = _expand_spans(rows)
    width = max(len(row) for row in expanded)
    padded = [row + [("", False)] * (width - len(row)) for row in expanded]
    header_count = 0
    for row in padded:
        if any(is_header for _value, is_header in row):
            header_count += 1
        else:
            break
    if header_count == 0:
        header_count = 1
    header_rows = padded[:header_count]
    headers = [
        " / ".join(_unique(row[column][0] for row in header_rows if row[column][0]))
        or f"column_{column + 1}"
        for column in range(width)
    ]
    body = padded[header_count:]
    rendered = [
        _markdown_row(headers),
        _markdown_row(["---"] * width),
        *[_markdown_row([value for value, _is_header in row]) for row in body],
    ]
    return "\n".join(rendered)


def _expand_spans(rows: list[list[_HTMLCell]]) -> list[list[tuple[str, bool]]]:
    active: dict[int, tuple[int, str, bool]] = {}
    expanded: list[list[tuple[str, bool]]] = []
    for raw_row in rows:
        occupied: dict[int, tuple[str, bool]] = {}
        next_active: dict[int, tuple[int, str, bool]] = {}
        for column, (remaining, value, is_header) in active.items():
            occupied[column] = (value, is_header)
            if remaining > 1:
                next_active[column] = (remaining - 1, value, is_header)
        column = 0
        for cell in raw_row:
            while column in occupied:
                column += 1
            for offset in range(cell.colspan):
                target = column + offset
                value = cell.value if offset == 0 else ""
                occupied[target] = (value, cell.is_header)
                if cell.rowspan > 1:
                    next_active[target] = (
                        cell.rowspan - 1,
                        value,
                        cell.is_header,
                    )
            column += cell.colspan
        width = max(occupied, default=-1) + 1
        expanded.append([occupied.get(index, ("", False)) for index in range(width)])
        active = next_active
    return expanded


def _markdown_row(values: list[str]) -> str:
    escaped = [value.replace("|", "\\|").strip() for value in values]
    return "| " + " | ".join(escaped) + " |"


def _clean_cell(value: str) -> str:
    return " ".join(value.replace("\xa0", " ").split())


def _unique(values: Iterable[object]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for raw in values:
        value = str(raw).strip()
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            output.append(value)
    return output
