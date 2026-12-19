"""Tests use a real temporary Postgres, but fake models, so they are free and work offline."""

import hashlib

import pixeltable_pgserver
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import FakeListChatModel

from rag.config import Settings
from rag.db import Store
from rag.pipeline import RagPipeline


JUDGE_REPLY = '{"claims": [{"claim": "The router is fast", "supported": true, "citation_ok": true}]}'


class FakeEmbeddings(Embeddings):
    """Counts words into 64 buckets: texts that share words get similar vectors."""

    def embed_query(self, text: str) -> list[float]:
        vector = [0.01] * 64
        for word in text.lower().split():
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]


@pytest.fixture(scope="session")
def database_url(tmp_path_factory):
    server = pixeltable_pgserver.get_server(tmp_path_factory.mktemp("pg"), cleanup_mode="stop")
    yield server.get_uri()
    server.cleanup()


@pytest.fixture
def settings(database_url):
    return Settings(
        database_url=database_url,
        nvidia_api_key="unused",
        nvidia_base_url="http://unused.invalid",
        embedding_model="fake-embedding",
        chat_models=("fake-chat",),
        chunk_size=200,
        chunk_overlap=20,
        top_k=3,
        daily_question_limit=5,
        session_question_limit=3,
        max_question_chars=500,
    )


@pytest.fixture
def store(database_url):
    store = Store(database_url)
    store.create_schema()
    store.delete_all_documents()
    with store.pool.connection() as conn:
        conn.execute("DELETE FROM rag_usage")
        conn.execute("DELETE FROM rag_events")
    yield store
    store.close()


@pytest.fixture
def pipeline(settings, store):
    llm = FakeListChatModel(responses=["The router is fast [1]."])
    judge = FakeListChatModel(responses=[JUDGE_REPLY])
    return RagPipeline(settings, store, embeddings=FakeEmbeddings(), llm=llm, judge_llm=judge)
