import os
from pathlib import Path

import pytest

from advanced_rag.models import ParserKind
from advanced_rag.parsers.docling_parser import DoclingParser

pytestmark = pytest.mark.integration


@pytest.mark.skipif(os.getenv("RUN_DOCLING_TESTS") != "1", reason="Docling opt-in")
def test_docling_parses_pdf_fixture(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.pdf"
    fixture.write_bytes(_valid_pdf())

    result = DoclingParser().parse(fixture)

    assert result.parser is ParserKind.DOCLING
    assert "Fixture RAG" in result.text or "Fixture RAG" in result.markdown


def _valid_pdf() -> bytes:
    stream = b"BT /F1 24 Tf 100 700 Td (Fixture RAG) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode())
        output.extend(body)
        output.extend(b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode())
    output.extend(f"startxref\n{xref_offset}\n%%EOF\n".encode())
    return bytes(output)
