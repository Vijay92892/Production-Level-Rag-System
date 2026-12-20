"""Monitoring events: saved without private text, summarised for the Health page."""

import time
from pathlib import Path

import pytest
from langchain_core.language_models import FakeListChatModel
from streamlit.testing.v1 import AppTest

from tests.helpers import finish_background_work

from rag.events import EventLog
from rag.pipeline import ModelRouter


def wait_for_events(store, count, timeout=5.0):
    """Events are saved in a background thread."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with store.pool.connection() as conn:
            rows = conn.execute("SELECT event, model, seconds, detail::text FROM rag_events ORDER BY id").fetchall()
        if len(rows) >= count:
            return rows
        time.sleep(0.05)
    raise AssertionError(f"expected {count} events, got {len(rows)}")


def test_events_are_saved_and_summarised(store):
    log = EventLog(store)
    log("question_answered", model="a/main", seconds=3.0, first_seconds=1.0, keyword_only=False, restarts=0)
    log("question_answered", model="a/main", seconds=5.0, first_seconds=2.0, keyword_only=True, restarts=1)
    log("question_answered", model="b/backup", seconds=9.0, first_seconds=4.0, keyword_only=False, restarts=0)
    log("model_failed", model="a/main", role="answer", error="ReadTimeout", partway=True)
    log("answer_checked", model="j/judge", seconds=2.0, answer_model="a/main")
    log("embedding_failed", error="Exception")
    wait_for_events(store, 6)

    s = store.event_summary(7)
    assert s["counts"]["question_answered"] == 3 and s["counts"]["embedding_failed"] == 1
    main = s["answers"][0]
    assert (main["model"], main["answers"], main["median_seconds"], main["median_first_seconds"]) == ("a/main", 2, 4.0, 1.5)
    assert (main["keyword_only"], main["restarted"]) == (1, 1)
    assert s["failures"] == [{"model": "a/main", "role": "answer", "failures": 1, "partway": 1}]
    assert s["judges"] == [{"model": "j/judge", "checks": 1, "median_seconds": 2.0}]


def test_old_events_are_deleted(store):
    with store.pool.connection() as conn:
        conn.execute("INSERT INTO rag_events (at, event) VALUES (now() - interval '40 days', 'old')")
    store.record_event("new", None, None, {})
    with store.pool.connection() as conn:
        assert [r[0] for r in conn.execute("SELECT event FROM rag_events").fetchall()] == ["new"]


def test_a_broken_database_never_breaks_the_app():
    class Broken:
        def record_event(self, *_):
            raise ConnectionError("database is asleep")

    EventLog(Broken())("question_answered", model="a", seconds=1.0)  # no exception
    time.sleep(0.2)


def test_the_pipeline_reports_model_and_embedding_failures(pipeline, monkeypatch):
    events = []
    pipeline.events = lambda event, **data: events.append((event, data))
    pipeline.router.models = [
        ("a", FakeListChatModel(responses=["Half an answer"], error_on_chunk_number=6)),
        ("b", FakeListChatModel(responses=["Done."])),
    ]
    from rag.db import Chunk
    from rag.pipeline import join_stream

    assert join_stream(pipeline.stream_answer("q", [Chunk("a.txt", 1, "x")])) == "Done."
    monkeypatch.setattr(type(pipeline.embeddings), "embed_query", lambda *_: 1 / 0)
    pipeline.embed_question("q")
    assert events == [
        ("model_failed", {"model": "a", "role": "answer", "error": "FakeListChatModelError", "partway": True}),
        ("embedding_failed", {"error": "ZeroDivisionError"}),
    ]


APP = str(Path(__file__).parent.parent / "streamlit_app.py")
HEALTH = str(Path(__file__).parent.parent / "app_pages" / "health.py")


@pytest.fixture
def app(pipeline, settings, monkeypatch):
    import streamlit as st

    monkeypatch.setattr("rag.config.load_settings", lambda: settings)
    monkeypatch.setattr("rag.pipeline.RagPipeline", lambda *_: pipeline)
    st.cache_resource.clear()
    st.cache_data.clear()
    yield AppTest.from_file(APP, default_timeout=30)
    finish_background_work(pipeline)
    st.cache_resource.clear()
    st.cache_data.clear()


def test_the_live_app_saves_events_without_the_question(app, pipeline, store, tmp_path):
    from ingest import ingest_file

    path = tmp_path / "router.txt"
    path.write_text("The router has gigabit speeds.")
    ingest_file(path, pipeline)
    app.run().chat_input[0].set_value("How fast is the router of Zanzibar-7?").run()
    rows = wait_for_events(store, 2)
    assert {r[0] for r in rows} >= {"question_answered", "answer_checked"}
    assert not any("Zanzibar" in str(r) or "gigabit" in str(r) for r in rows)


def test_health_page_shows_live_numbers(store, settings, monkeypatch):
    import streamlit as st

    monkeypatch.setattr("rag.config.load_settings", lambda: settings)
    st.cache_resource.clear()
    st.cache_data.clear()
    for model, secs in (("fake-chat", 2.0), ("fake-chat", 4.0), ("backup", 6.0)):
        store.record_event("question_answered", model, secs, {"first_seconds": 1.0})
    store.record_event("model_failed", "fake-chat", None, {"role": "answer", "partway": False})
    store.record_event("question_failed", None, None, {"error": "X"})

    import rag

    rag.loaded_version = "test"
    page = AppTest.from_file(HEALTH, default_timeout=30).run()
    assert not page.exception
    metrics = {m.label: m.value for m in page.metric}
    assert metrics["Questions answered"] == "3"
    assert metrics["Answered by the main model"] == "67%"
    assert metrics["Chat model failures"] == "1" and metrics["Errors shown to visitors"] == "1"
    assert list(page.table[0].value["Model"]) == ["fake-chat", "backup"]


def test_health_page_with_no_visits(store, settings, monkeypatch):
    import streamlit as st

    import rag

    monkeypatch.setattr("rag.config.load_settings", lambda: settings)
    st.cache_resource.clear()
    st.cache_data.clear()
    rag.loaded_version = "test"
    page = AppTest.from_file(HEALTH, default_timeout=30).run()
    assert not page.exception and "No visits" in page.info[0].value


def test_only_allowed_fields_are_saved_and_text_is_cut_short(store):
    log = EventLog(store)
    log("question_failed", model="m" * 200, error="E" * 200, question="my bank password is 1234")
    rows = wait_for_events(store, 1)
    event, model, _, detail = rows[0]
    assert "question" not in detail and "1234" not in detail
    assert len(model) == 80 and '"error": "' + "E" * 80 + '"' in detail


def test_many_events_use_one_writer_thread(store):
    import threading

    log = EventLog(store)
    before = threading.active_count()
    for i in range(50):
        log("small_talk")
    assert threading.active_count() <= before + 1
    assert len(wait_for_events(store, 50)) == 50


def test_a_full_queue_drops_events_instead_of_waiting():
    import threading

    release = threading.Event()

    class Slow:
        def record_event(self, *_):
            release.wait(5)

    log = EventLog(Slow(), queue_size=2)
    start = time.monotonic()
    for _ in range(10):
        log("small_talk")
    assert time.monotonic() - start < 1  # the app never waits for the database
    assert log.dropped >= 7
    release.set()


def test_health_uses_the_true_median_across_all_answers(store):
    for model, first in (("main", 1.0), ("main", 2.0), ("backup", 10.0)):
        store.record_event("question_answered", model, first + 1, {"first_seconds": first})
    s = store.event_summary(7)
    # The average of per-model medians would be (1.5 * 2 + 10) / 3 = 4.3.
    assert s["median_first_seconds"] == 2.0
