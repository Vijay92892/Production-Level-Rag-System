"""Postgres storage: documents, chunks, hybrid search, the daily question limit and app events.

Works with any Postgres that has pgvector (Neon, Supabase, local).
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass

from psycopg.types.json import Jsonb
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

-- For the Health page. No questions, answers or document text: see rag/events.py.
CREATE TABLE IF NOT EXISTS rag_events (
    id      bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    at      timestamptz NOT NULL DEFAULT now(),
    event   text NOT NULL,
    model   text,
    seconds real,
    detail  jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS rag_events_at ON rag_events (at);
"""

EVENT_DAYS_KEPT = 30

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
        self._events_pruned_at: float | None = None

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

    # --- events ---

    def record_event(self, event: str, model: str | None, seconds: float | None, detail: dict) -> None:
        """Save one event. Once a day per process, delete events older than EVENT_DAYS_KEPT."""
        prune = self._events_pruned_at is None or time.monotonic() - self._events_pruned_at > 86400
        with self.pool.connection() as conn:
            conn.execute(
                "INSERT INTO rag_events (event, model, seconds, detail) VALUES (%s, %s, %s, %s)",
                (event, model, seconds, Jsonb(detail)),
            )
            if prune:
                conn.execute(
                    "DELETE FROM rag_events WHERE at < now() - make_interval(days => %s)", (EVENT_DAYS_KEPT,)
                )
        if prune:
            self._events_pruned_at = time.monotonic()

    def event_summary(self, days: int) -> dict:
        """Counts and timings for the Health page, over the last `days` days."""
        since = "at > now() - make_interval(days => %(days)s)"
        with self.pool.connection() as conn:
            counts = dict(conn.execute(
                f"SELECT event, count(*) FROM rag_events WHERE {since} GROUP BY event", {"days": days}
            ).fetchall())
            answers = conn.execute(
                "SELECT model, count(*), "
                "percentile_cont(0.5) WITHIN GROUP (ORDER BY seconds), "
                "percentile_cont(0.5) WITHIN GROUP (ORDER BY (detail->>'first_seconds')::real), "
                "count(*) FILTER (WHERE (detail->>'keyword_only')::boolean), "
                "count(*) FILTER (WHERE (detail->>'restarts')::int > 0) "
                f"FROM rag_events WHERE event = 'question_answered' AND {since} GROUP BY model ORDER BY 2 DESC",
                {"days": days},
            ).fetchall()
            failures = conn.execute(
                "SELECT model, detail->>'role', count(*), "
                "count(*) FILTER (WHERE (detail->>'partway')::boolean) "
                f"FROM rag_events WHERE event = 'model_failed' AND {since} "
                "GROUP BY 1, 2 ORDER BY 3 DESC",
                {"days": days},
            ).fetchall()
            overall = conn.execute(
                "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY (detail->>'first_seconds')::real), "
                "percentile_cont(0.5) WITHIN GROUP (ORDER BY seconds) "
                f"FROM rag_events WHERE event = 'question_answered' AND {since}",
                {"days": days},
            ).fetchone()
            judges = conn.execute(
                "SELECT model, count(*), percentile_cont(0.5) WITHIN GROUP (ORDER BY seconds) "
                f"FROM rag_events WHERE event = 'answer_checked' AND {since} GROUP BY model ORDER BY 2 DESC",
                {"days": days},
            ).fetchall()
        return {
            "counts": counts,
            # Middle values across every answer, not averages of each model's middle value.
            "median_first_seconds": overall[0],
            "median_seconds": overall[1],
            "answers": [
                {"model": m, "answers": n, "median_seconds": s, "median_first_seconds": f,
                 "keyword_only": k, "restarted": r}
                for m, n, s, f, k, r in answers
            ],
            "failures": [{"model": m, "role": role, "failures": n, "partway": p} for m, role, n, p in failures],
            "judges": [{"model": m, "checks": n, "median_seconds": s} for m, n, s in judges],
        }
