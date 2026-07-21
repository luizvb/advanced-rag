from advanced_rag.ingestion.tables import inspect_markdown_table, normalize_html_tables


def test_normalize_html_table_preserves_multirow_header_and_body() -> None:
    raw = """
Antes
<table>
  <thead>
    <tr><th rowspan="2">Metric</th><th colspan="2">Version</th></tr>
    <tr><th>Current</th><th>Previous</th></tr>
  </thead>
  <tbody><tr><td>Latency</td><td>42 ms</td><td>55 ms</td></tr></tbody>
</table>
Depois
"""

    normalized = normalize_html_tables(raw)

    assert "<table" not in normalized
    assert "| Metric | Version / Current | Previous |" in normalized
    assert "| Latency | 42 ms | 55 ms |" in normalized


def test_inspect_markdown_table_returns_unique_metadata() -> None:
    table = """| Metric | Current | Previous |
|---|---|---|
| Requests per second | 3469 | 2504 |
| Requests per second | 3469 | 2504 |"""

    metadata = inspect_markdown_table(table)

    assert metadata.headers == ["Metric", "Current", "Previous"]
    assert metadata.metrics == ["Requests per second"]
