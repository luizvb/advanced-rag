"""Parser contract."""

from pathlib import Path
from typing import Protocol

from advanced_rag.models import ParsedDocument


class DocumentParser(Protocol):
    def parse(self, path: Path) -> ParsedDocument:
        """Convert one source document into the canonical representation."""
        ...
