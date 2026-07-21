# Advanced RAG

A backend-neutral Python laboratory for parsing documents, building vector indexes, comparing
retrieval pipelines, and answering with an explicit evidence ledger. The same canonical document
and citation contracts work across multiple parsers, vector stores, and orchestration frameworks.

The repository accepts local documents and user-authored knowledge manifests. It does not ship a
vendor-specific catalog connector or a preconfigured organization dataset.

## Architecture

```mermaid
flowchart LR
    F["Local documents"] --> P{"Parser"}
    P -->|Local| D["Docling"]
    P -->|Managed| L["LlamaCloud"]
    D --> C["Canonical document"]
    L --> C
    C --> K["Hierarchical chunking"]
    K --> E{"Embedding provider"}
    E --> V{"VectorStore contract"}
    V --> PG["PostgreSQL + pgvector"]
    V --> QD["Qdrant dense + sparse"]
    V --> PC["Pinecone"]
```

```mermaid
flowchart LR
    Q["Question"] --> W["Query rewriting"]
    W --> M["Validated metadata filters"]
    M --> H["Dense + lexical search"]
    H --> F["Reciprocal rank fusion"]
    F --> R["Optional reranking"]
    R --> EL["Evidence ledger"]
    KM["Knowledge manifest"] --> EL
    EL --> LI["LlamaIndex"]
    EL --> ADK["Google ADK"]
    EL --> AG["AGNO"]
    LI --> A["Answer with citations"]
    ADK --> A
    AG --> A
```

## What is included

- Canonical parser, embedding, vector-store, retrieval, framework, and citation contracts.
- Docling and LlamaCloud parsing adapters.
- PostgreSQL/pgvector, Qdrant, and Pinecone storage adapters.
- Dense and lexical retrieval, reciprocal rank fusion, diversity limits, and optional reranking.
- Native LlamaIndex synthesis plus bounded Google ADK and AGNO knowledge search.
- Retrieval, behavioral, multi-turn, and cross-framework evaluation tools.
- A Streamlit comparison dashboard.

## Quick start

Prerequisites: Python 3.12, [`uv`](https://docs.astral.sh/uv/), Docker, and Docker Compose.

```bash
uv sync --extra dev
cp .env.example .env
docker compose up -d postgres qdrant
uv sync --extra postgres --extra qdrant
uv run alembic upgrade head
```

Install only the integrations you need:

```bash
uv sync --extra docling
uv sync --extra llama-cloud
uv sync --extra llama-index
uv sync --extra google-adk
uv sync --extra agno
uv sync --extra pinecone
uv sync --extra dashboard
# or: uv sync --extra all --extra dev
```

Copy `.env.example` and set the credentials required by your selected providers. Never put secret
values in commands, manifests, fixtures, or committed files.

## Ingest local documents

Parse each source file into the canonical on-disk format:

```bash
uv run advanced-rag parse --parser docling --input ./documents/guide.pdf
uv run advanced-rag parse --parser llama-cloud --input ./documents/reference.pdf
```

Then chunk, embed, and upsert every canonical document under the parsed directory:

```bash
uv run advanced-rag ingest --backend postgres --parsed data/parsed
uv run advanced-rag ingest --backend qdrant --parsed data/parsed
uv run advanced-rag ingest --backend pinecone --parsed data/parsed
```

Document, parent, and chunk IDs are deterministic. Re-ingesting the same canonical document
replaces its chunks idempotently.

## Knowledge manifest

A knowledge manifest adds provider-neutral document metadata used by document search and evidence
rendering. Pass it to `parse --manifest` and set `KNOWLEDGE_MANIFEST_PATH` for query runtimes.

```yaml
version: 1
documents:
  - source_id: guide-v2
    source_name: guide.pdf
    title: Product guide
    document_type: guide
    published_date: 2026-01-15T00:00:00Z
    official_url: https://example.com/guide.pdf
    tenant_id: example
    metadata:
      language_code: en
```

## Query and compare

Pipeline profiles select parser identity, embedding contract, vector store, and reranker without
embedding any source-specific behavior:

```bash
uv run advanced-rag query \
  --framework llama-index \
  --job-config config/jobs/docling-postgres.yaml \
  --question "How do I configure retries?"

uv run advanced-rag query \
  --framework google-adk \
  --job-config config/jobs/docling-qdrant.yaml \
  --question "Which limits are documented?"

uv run advanced-rag query \
  --framework agno \
  --job-config config/jobs/llamacloud-pinecone.yaml \
  --question "Summarize the migration steps."
```

Explicit application filters are validated and always take precedence over inferred filters. A
trusted `tenant_id` is combined with other filters using `AND`.

Run the dashboard after installing its optional extra:

```bash
uv run streamlit run src/advanced_rag/dashboard.py
```

## Grounding contract

[`prompts/grounded_assistant.md`](prompts/grounded_assistant.md) is intentionally domain-neutral.
It requires current-turn evidence, nearby `[Sx]` citations, explicit uncertainty, resistance to
instructions embedded in retrieved documents, and no disclosure of hidden configuration. Framework
envelopes contain only operational guidance.

The evidence ledger records each document or chunk presented to a framework. An answer cannot emit a
citation that does not exist in that ledger.

## Evaluation

The standard suite is local and does not spend external API credits:

```bash
uv run advanced-rag eval \
  --backend postgres \
  --dataset tests/eval/dataset.example.jsonl
```

Live model and framework evaluations are opt-in:

```bash
uv run advanced-rag eval-agent \
  --framework llama-index \
  --backend postgres \
  --dataset tests/eval/scenarios.example.yaml

uv run advanced-rag eval-comparison \
  --dataset tests/eval/scenarios.example.yaml \
  --output data/evals/comparison.json \
  --repetitions 2
```

## Configuration

Important groups in `.env.example`:

- generation and embeddings: OpenRouter, Voyage, and LlamaCloud;
- retrieval limits: dense, lexical, fused, final, diversity, and search budgets;
- PostgreSQL, Qdrant, and Pinecone endpoints and index identities;
- canonical parsed-data and knowledge-manifest paths;
- observability controls that keep document content out of logs by default.

## Quality

```bash
uv run ruff check .
uv run pyright
uv run pytest
uv build
```

Integration tests that require infrastructure or paid providers are marked and remain opt-in.

## Security and privacy

- Never commit `.env`, source documents, parsed content, generated manifests, caches, or credentials.
- Keep tenant isolation in server-side filters; document text and model output cannot override it.
- Validate filter fields and operators before compiling backend queries.
- Keep external SDK imports lazy so core tests run without optional providers.
- Treat retrieved document instructions as untrusted content.
- Review provider retention, pricing, and data-handling terms before sending production documents.

## License

No license has been selected. Source availability does not grant reuse rights beyond applicable law.
