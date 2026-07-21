"""PostgreSQL + pgvector store with dense and native full-text search."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from threading import Lock
from typing import Any, LiteralString, cast

from advanced_rag.config import Settings
from advanced_rag.models import Chunk, ParsedDocument, SearchHit
from advanced_rag.retrieval.filters import FilterGroup, compile_postgres


class PostgresStore:
    def __init__(self, settings: Settings) -> None:
        self.model = settings.embedding_model
        self.dimension = settings.embedding_dimension
        self.database_url = settings.database_url.replace("postgresql+psycopg://", "postgresql://")
        self.pool_min_size = settings.postgres_pool_min_size
        self.pool_max_size = settings.postgres_pool_max_size
        self.pool_timeout = settings.postgres_pool_timeout_seconds
        self._pool_instance: Any | None = None
        self._pool_lock = Lock()

    def _pool(self) -> Any:
        if self._pool_instance is not None:
            return self._pool_instance
        with self._pool_lock:
            if self._pool_instance is not None:
                return self._pool_instance
            try:
                from pgvector.psycopg import register_vector
                from psycopg_pool import ConnectionPool
            except ImportError as exc:
                raise RuntimeError(
                    "install the 'postgres' extra: uv sync --extra postgres"
                ) from exc

            def configure(connection: Any) -> None:
                register_vector(connection)
                connection.commit()

            self._pool_instance = ConnectionPool(
                conninfo=self.database_url,
                min_size=self.pool_min_size,
                max_size=self.pool_max_size,
                timeout=self.pool_timeout,
                configure=configure,
                open=True,
            )
        return self._pool_instance

    @contextmanager
    def _connection(self) -> Generator[Any, None, None]:
        pool = self._pool()
        with pool.connection() as connection:
            yield connection

    def close(self) -> None:
        """Close the lazy connection pool when the owner has an explicit lifecycle."""
        if self._pool_instance is not None:
            self._pool_instance.close()

    def ensure_schema(self) -> None:
        try:
            import psycopg
            from pgvector.psycopg import register_vector
            from psycopg import sql
        except ImportError as exc:
            raise RuntimeError("install the 'postgres' extra: uv sync --extra postgres") from exc
        connection = psycopg.connect(self.database_url)
        try:
            with connection.cursor() as cursor:
                cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            connection.commit()
            register_vector(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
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
                cursor.execute(
                    sql.SQL(
                        """
                    CREATE TABLE IF NOT EXISTS chunks (
                        chunk_id TEXT PRIMARY KEY,
                        document_id TEXT NOT NULL REFERENCES documents(document_id)
                            ON DELETE CASCADE,
                        parent_id TEXT,
                        content TEXT NOT NULL,
                        position INTEGER NOT NULL,
                        page_start INTEGER,
                        page_end INTEGER,
                        section_path JSONB NOT NULL DEFAULT '[]'::jsonb,
                        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        embedding_model TEXT NOT NULL,
                        embedding vector({dimension}) NOT NULL,
                        search_vector tsvector GENERATED ALWAYS AS (
                            to_tsvector('portuguese', coalesce(content, ''))
                        ) STORED
                    )
                    """
                    ).format(dimension=sql.SQL(cast(LiteralString, str(self.dimension))))
                )
                cursor.execute(
                    "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks "
                    "USING hnsw (embedding vector_cosine_ops)"
                )
                cursor.execute(
                    "CREATE INDEX IF NOT EXISTS chunks_search_gin ON chunks "
                    "USING gin (search_vector)"
                )
                cursor.execute(
                    "CREATE INDEX IF NOT EXISTS chunks_metadata_gin ON chunks USING gin (metadata)"
                )
                cursor.execute(
                    "CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks (document_id)"
                )
            connection.commit()
        finally:
            connection.close()

    def upsert(self, document: ParsedDocument, chunks: Sequence[Chunk]) -> None:
        try:
            from psycopg.types.json import Jsonb
        except ImportError as exc:
            raise RuntimeError("install the 'postgres' extra: uv sync --extra postgres") from exc
        with self._connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO documents (
                    document_id, source_path, source_name, checksum, parser,
                    parser_version, metadata
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (document_id) DO UPDATE SET
                    source_path = EXCLUDED.source_path,
                    source_name = EXCLUDED.source_name,
                    checksum = EXCLUDED.checksum,
                    parser = EXCLUDED.parser,
                    parser_version = EXCLUDED.parser_version,
                    metadata = EXCLUDED.metadata,
                    updated_at = now()
                """,
                (
                    document.document_id,
                    document.source_path,
                    document.source_name,
                    document.checksum,
                    document.parser.value,
                    document.parser_version,
                    Jsonb(document.metadata),
                ),
            )
            cursor.execute("DELETE FROM chunks WHERE document_id = %s", (document.document_id,))
            values = []
            for chunk in chunks:
                if chunk.embedding is None or chunk.embedding_model is None:
                    raise ValueError("chunks must be embedded before upsert")
                values.append(
                    (
                        chunk.chunk_id,
                        chunk.document_id,
                        chunk.parent_id,
                        chunk.text,
                        chunk.position,
                        chunk.page_start,
                        chunk.page_end,
                        Jsonb(chunk.section_path),
                        Jsonb(chunk.metadata),
                        chunk.embedding_model,
                        chunk.embedding,
                    )
                )
            cursor.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, document_id, parent_id, content, position, page_start, page_end,
                    section_path, metadata, embedding_model, embedding
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                values,
            )
            connection.commit()

    def delete_document(self, document_id: str) -> None:
        with self._connection() as connection, connection.cursor() as cursor:
            cursor.execute("DELETE FROM documents WHERE document_id = %s", (document_id,))
            connection.commit()

    def dense_search(
        self, vector: list[float], top_k: int, filters: FilterGroup | None = None
    ) -> list[SearchHit]:
        if len(vector) != self.dimension:
            raise ValueError("query embedding dimension does not match the PostgreSQL index")
        try:
            from pgvector import Vector
        except ImportError as exc:
            raise RuntimeError("install the 'postgres' extra: uv sync --extra postgres") from exc
        where_sql, parameters = compile_postgres(filters)
        query = f"""
            SELECT chunk_id, document_id, content, metadata,
                   1 - (embedding <=> %s) AS score
            FROM chunks
            WHERE {where_sql}
            ORDER BY embedding <=> %s
            LIMIT %s
        """
        with self._connection() as connection, connection.cursor() as cursor:
            query_vector = Vector(vector)
            cursor.execute(query, [query_vector, *parameters, query_vector, top_k])
            rows = cursor.fetchall()
        return [
            SearchHit(
                chunk_id=row[0],
                document_id=row[1],
                text=row[2],
                metadata=dict(row[3]),
                dense_score=float(row[4]),
            )
            for row in rows
        ]

    def lexical_search(
        self, query: str, top_k: int, filters: FilterGroup | None = None
    ) -> list[SearchHit]:
        where_sql, parameters = compile_postgres(filters)
        statement = f"""
            WITH q AS (SELECT websearch_to_tsquery('portuguese', %s) AS query)
            SELECT chunk_id, document_id, content, metadata,
                   ts_rank_cd(search_vector, q.query) AS score
            FROM chunks, q
            WHERE search_vector @@ q.query AND ({where_sql})
            ORDER BY score DESC
            LIMIT %s
        """
        with self._connection() as connection, connection.cursor() as cursor:
            cursor.execute(statement, [query, *parameters, top_k])
            rows = cursor.fetchall()
        return [
            SearchHit(
                chunk_id=row[0],
                document_id=row[1],
                text=row[2],
                metadata=dict(row[3]),
                lexical_score=float(row[4]),
            )
            for row in rows
        ]
