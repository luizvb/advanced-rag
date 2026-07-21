import json
from pathlib import Path

from conftest import make_document

from advanced_rag.ingestion.pipeline import load_parsed_document


def test_canonical_document_round_trip(tmp_path: Path) -> None:
    document = make_document()
    directory = document.persist(tmp_path)

    loaded = load_parsed_document(directory)

    assert loaded == document
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    assert "markdown" not in metadata
    assert "text" not in metadata
