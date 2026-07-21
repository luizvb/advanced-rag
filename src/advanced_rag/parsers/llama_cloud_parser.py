"""LlamaCloud/LlamaParse integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from advanced_rag.config import Settings
from advanced_rag.ingestion.idempotency import file_checksum, stable_id
from advanced_rag.ingestion.tables import normalize_html_tables
from advanced_rag.models import ParsedDocument, ParserKind


class LlamaCloudParser:
    def __init__(
        self,
        settings: Settings,
        *,
        tier: Literal["fast", "cost_effective", "agentic", "agentic_plus"] = "agentic",
        version: str = "latest",
        polling_interval: float = 2.0,
        timeout: float = 900.0,
    ) -> None:
        self.settings = settings
        self.tier: Literal["fast", "cost_effective", "agentic", "agentic_plus"] = tier
        self.version = version
        self.polling_interval = polling_interval
        self.timeout = timeout

    def parse(self, path: Path) -> ParsedDocument:
        source = path.expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        try:
            from llama_cloud import LlamaCloud
        except ImportError as exc:
            raise RuntimeError(
                "install the 'llama-cloud' extra: uv sync --extra llama-cloud"
            ) from exc

        client = LlamaCloud(api_key=self.settings.require_secret("llama_cloud_api_key"))
        file_obj = client.files.create(file=source, purpose="parse")
        result: Any = client.parsing.parse(
            file_id=file_obj.id,
            tier=self.tier,
            version=self.version,
            expand=["markdown_full", "text_full"],
            polling_interval=self.polling_interval,
            timeout=self.timeout,
        )
        markdown = normalize_html_tables(getattr(result, "markdown_full", None) or "")
        text = getattr(result, "text_full", None) or markdown
        checksum = file_checksum(source)
        return ParsedDocument(
            document_id=stable_id(checksum, prefix="doc_"),
            source_path=str(source),
            source_name=source.name,
            checksum=checksum,
            parser=ParserKind.LLAMA_CLOUD,
            parser_version=str(getattr(result, "version", self.version)),
            markdown=markdown,
            text=text,
            metadata={
                "format": source.suffix.lower().lstrip("."),
                "tier": self.tier,
                "job_id": str(getattr(result, "id", "")),
            },
        )
