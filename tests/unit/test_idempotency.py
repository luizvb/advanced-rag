from pathlib import Path

from advanced_rag.ingestion.idempotency import file_checksum, stable_id


def test_stable_id_is_deterministic_and_namespaced() -> None:
    assert stable_id("a", 1, prefix="doc_") == stable_id("a", 1, prefix="doc_")
    assert stable_id("a", 1, prefix="doc_") != stable_id("a", 2, prefix="doc_")
    assert stable_id("a", 1, prefix="doc_").startswith("doc_")


def test_file_checksum_changes_with_content(tmp_path: Path) -> None:
    path = tmp_path / "source.bin"
    path.write_bytes(b"one")
    first = file_checksum(path)
    path.write_bytes(b"two")
    assert file_checksum(path) != first
