"""Postgres storage: documents, chunks, hybrid search and the daily question limit.

Works with any Postgres that has pgvector (Neon, Supabase, local).
"""

from collections.abc import Sequence
from dataclasses import dataclass

from psycopg_pool import ConnectionPool

from rag.config import ConfigError

# The embedding column has no fixed size and no index on purpose. Postgres compares
# against every chunk, which is exact and fast up to tens of thousands of chunks.
SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS rag_meta (
    key   text PRIMARY KEY,
    value text NOT NULL
);

CREATE TABLE IF NOT EXISTS rag_documents (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name        text NOT NULL UNIQUE,
    fingerprint text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS rag_chunks (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id bigint NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE,
    page        int NOT NULL,
    content     text NOT NULL,
    embedding   vector NOT NULL,
    keywords    tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);
CREATE INDEX IF NOT EXISTS rag_chunks_keywords ON rag_chunks USING gin (keywords);
CREATE INDEX IF NOT EXISTS rag_chunks_document ON rag_chunks (document_id);

CREATE TABLE IF NOT EXISTS rag_usage (
    day       date PRIMARY KEY,
    questions int NOT NULL
);
"""

# Hybrid search. Vector search finds similar meaning, keyword search finds exact terms,
# and reciprocal rank fusion (RRF) merges the two rankings without comparing raw scores.
# Keywords are joined with OR, because a full question rarely has every word in one chunk.
HYBRID_SEARCH = """
WITH q AS (
    SELECT %(embedding)s::vector AS embedding,
           replace(plainto_tsquery('english', %(question)s)::text, '&', '|')::tsquery AS keywords
),
by_meaning AS (
    SELECT c.id, row_number() OVER (ORDER BY c.embedding <=> q.embedding) AS rank
    FROM rag_chunks c, q
    ORDER BY c.embedding <=> q.embedding
    LIMIT 20
),
by_keyword AS (
    SELECT c.id, row_number() OVER (ORDER BY ts_rank_cd(c.keywords, q.keywords, 1) DESC, c.id) AS rank
    FROM rag_chunks c, q
    WHERE c.keywords @@ q.keywords
    ORDER BY rank
    LIMIT 20
)
SELECT d.name, c.page, c.content,
       coalesce(1.0 / (60 + m.rank), 0) + coalesce(1.0 / (60 + k.rank), 0) AS score
FROM by_meaning m
FULL JOIN by_keyword k USING (id)
JOIN rag_chunks c USING (id)
JOIN rag_documents d ON d.id = c.document_id
ORDER BY score DESC, c.id
LIMIT %(top_k)s
"""

# Used when the embedding service is down: the keyword half of the search on its own.
KEYWORD_SEARCH = """
WITH q AS (
    SELECT replace(plainto_tsquery('english', %(question)s)::text, '&', '|')::tsquery AS keywords
)
SELECT d.name, c.page, c.content,
       1.0 / (60 + row_number() OVER (ORDER BY ts_rank_cd(c.keywords, q.keywords, 1) DESC, c.id)) AS score
FROM rag_chunks c
JOIN rag_documents d ON d.id = c.document_id, q
WHERE c.keywords @@ q.keywords
ORDER BY score DESC, c.id
LIMIT %(top_k)s
"""


@dataclass(frozen=True)
class Chunk:
    document: str
    page: int
    content: str
    score: float = 0.0


def _to_vector(values: Sequence[float]) -> str:
    return "[" + ",".join(map(str, values)) + "]"


class Store:
    def __init__(self, database_url: str):
        self.pool = ConnectionPool(
            database_url,
            min_size=0,  # let free databases go to sleep when nobody is using the app
            max_size=5,
            timeout=30,
            check=ConnectionPool.check_connection,  # replace connections the host closed
            # Hosted connection poolers do not support prepared statements.
            kwargs={"prepare_threshold": None, "connect_timeout": 15},
            open=True,
        )

    def close(self) -> None:
        self.pool.close()

    def create_schema(self) -> None:
        with self.pool.connection() as conn:
            conn.execute(SCHEMA)

    # --- documents ---

    def check_embedding_model(self, model: str) -> None:
        """Vectors from different models can't be compared, so refuse to mix them."""
        with self.pool.connection() as conn:
            row = conn.execute("SELECT value FROM rag_meta WHERE key = 'embedding_model'").fetchone()
        if row and row[0] != model:
            raise ConfigError(
                f"The stored documents use embedding model '{row[0]}', but the app is set to "
                f"'{model}'. Re-embed them with: python ingest.py --reset <files>"
            )

    def fingerprint(self, name: str) -> str | None:
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT fingerprint FROM rag_documents WHERE name = %s", (name,)
            ).fetchone()
        return row[0] if row else None

    def replace_document(
        self,
        name: str,
        fingerprint: str,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        model: str,
    ) -> None:
        """Save a document, replacing any older version. All of it is saved, or none of it."""
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM rag_documents WHERE name = %s", (name,))
            cur.execute(
                "INSERT INTO rag_documents (name, fingerprint) VALUES (%s, %s) RETURNING id",
                (name, fingerprint),
            )
            document_id = cur.fetchone()[0]
            cur.executemany(
                "INSERT INTO rag_chunks (document_id, page, content, embedding) "
                "VALUES (%s, %s, %s, %s::vector)",
                [
                    (document_id, c.page, c.content, _to_vector(e))
                    for c, e in zip(chunks, embeddings, strict=True)
                ],
            )
            cur.execute(
                "INSERT INTO rag_meta VALUES ('embedding_model', %s) "
                "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (model,),
            )

    def delete_document(self, name: str) -> bool:
        with self.pool.connection() as conn:
            return conn.execute("DELETE FROM rag_documents WHERE name = %s", (name,)).rowcount > 0

    def delete_all_documents(self) -> None:
        with self.pool.connection() as conn:
            conn.execute("DELETE FROM rag_documents")
            conn.execute("DELETE FROM rag_meta WHERE key = 'embedding_model'")

    def list_documents(self) -> list[tuple[str, int]]:
        with self.pool.connection() as conn:
            return conn.execute(
                "SELECT d.name, count(c.id) FROM rag_documents d "
                "LEFT JOIN rag_chunks c ON c.document_id = d.id GROUP BY d.name ORDER BY d.name"
            ).fetchall()

    # --- search ---

    def search(self, question: str, embedding: Sequence[float] | None, top_k: int) -> list[Chunk]:
        """Hybrid search, or keyword search alone when there is no embedding."""
        params = {"question": question, "top_k": top_k}
        if embedding is not None:
            params["embedding"] = _to_vector(embedding)
        with self.pool.connection() as conn:
            rows = conn.execute(
                KEYWORD_SEARCH if embedding is None else HYBRID_SEARCH, params
            ).fetchall()
        return [Chunk(name, page, content, float(score)) for name, page, content, score in rows]

    # --- limits ---

    def use_daily_question(self, limit: int) -> bool:
        """Count one question. Returns False if today's limit was already reached."""
        if limit <= 0:
            return False
        with self.pool.connection() as conn:
            row = conn.execute(
                "INSERT INTO rag_usage AS u VALUES ((now() AT TIME ZONE 'utc')::date, 1) "
                "ON CONFLICT (day) DO UPDATE SET questions = u.questions + 1 "
                "WHERE u.questions < %s RETURNING u.questions",
                (limit,),
            ).fetchone()
        return row is not None
