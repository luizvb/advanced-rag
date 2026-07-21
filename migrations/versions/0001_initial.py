"""Create canonical documents and hybrid-search chunks."""

from alembic import op

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute(
        """
        CREATE TABLE documents (
            document_id TEXT PRIMARY KEY,
            source_path TEXT NOT NULL,
            source_name TEXT NOT NULL,
            checksum TEXT NOT NULL,
            parser TEXT NOT NULL,
            parser_version TEXT NOT NULL,
            metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        """
        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
            parent_id TEXT,
            content TEXT NOT NULL,
            position INTEGER NOT NULL,
            page_start INTEGER,
            page_end INTEGER,
            section_path JSONB NOT NULL DEFAULT '[]'::jsonb,
            metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
            embedding_model TEXT NOT NULL,
            embedding vector(1536) NOT NULL,
            search_vector tsvector GENERATED ALWAYS AS (
                to_tsvector('portuguese', coalesce(content, ''))
            ) STORED
        )
        """
    )
    op.execute(
        "CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)"
    )
    op.execute("CREATE INDEX chunks_search_gin ON chunks USING gin (search_vector)")
    op.execute("CREATE INDEX chunks_metadata_gin ON chunks USING gin (metadata)")
    op.execute("CREATE INDEX chunks_document_idx ON chunks (document_id)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS chunks")
    op.execute("DROP TABLE IF EXISTS documents")
