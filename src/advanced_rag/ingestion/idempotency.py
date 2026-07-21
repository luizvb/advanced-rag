"""Deterministic identifiers for retry-safe ingestion."""

from __future__ import annotations

import hashlib
from pathlib import Path


def file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_id(*parts: object, prefix: str = "") -> str:
    material = "\x1f".join(str(part) for part in parts)
    value = hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]
    return f"{prefix}{value}"
