"""Drive the real chat page with fake models."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.helpers import finish_background_work

from ingest import ingest_file
from tests.test_upload import make_pdf

APP = str(Path(__file__).parent.parent / "streamlit_app.py")


@pytest.fixture
def app(pipeline, settings, monkeypatch):
    monkeypatch.setattr("rag.config.load_settings", lambda: settings)
    monkeypatch.setattr("rag.pipeline.RagPipeline", lambda *_: pipeline)
    st.cache_resource.clear()
    st.cache_data.clear()
    yield AppTest.from_file(APP, default_timeout=30)
    finish_background_work(pipeline)
    st.cache_resource.clear()
    st.cache_data.clear()


@pytest.fixture
def searched_uploads(pipeline, settings, monkeypatch):
    """Treat every uploaded PDF as too big to read whole, so it is embedded and searched."""
    import dataclasses

    big = dataclasses.replace(settings, whole_document_chunks=0)
    monkeypatch.setattr("rag.config.load_settings", lambda: big)
    pipeline.settings = big


@pytest.fixture
def with_document(pipeline, tmp_path):
    path = tmp_path / "router.txt"
    path.write_text("The router has gigabit speeds.")
    ingest_file(path, pipeline)


def wait_for_checks(app, timeout=10.0):
    """Answer checks run in a background thread; wait for them, then redraw like the page does.

    In a browser, a panel showing "Checking the answer" refreshes itself on a timer. The test
    harness has no timers, so redraw whenever such a panel is on screen, even if its check
    finished a moment after it was drawn."""
    import time

    if not any("Checking the answer" in c.value for c in app.caption):
        return app  # nothing pending on screen, so the page doesn't redraw either
    deadline = time.monotonic() + timeout
    while any(t.get("check") == "pending" for t in app.session_state.turns):
        assert time.monotonic() < deadline, "an answer check never finished"
        time.sleep(0.05)
    return app.run()


def ask(app, text="How fast is the router?", wait=True):
    app.chat_input[0].set_value(text).run()
    return wait_for_checks(app) if wait else app


def test_answers_with_sources(app, with_document):
    ask(app.run())
    assert not app.exception and not app.error
    assert any("The router is fast [1]." in m.value for m in app.markdown)
    assert app.expander[0].label == "Sources (1)"


def test_clear_chat_works_right_after_the_first_answer(app, with_document):
    ask(app.run())
    assert not app.button[0].disabled
    app.button[0].click().run()
    assert app.session_state.turns == [] and not app.expander


def test_no_documents(app):
    app.run()
    assert "No documents" in app.info[0].value and not app.exception
    assert not app.chat_input


def test_session_limit(app, with_document):
    app.run()
    for _ in range(3):
        assert not ask(app).warning
    assert "limit for this visit" in ask(app).warning[0].value


def test_daily_limit(app, with_document, store):
    while store.use_daily_question(5):
        pass
    assert "free limit for today" in ask(app.run()).warning[0].value


def test_errors_do_not_leak_details(app, with_document, pipeline, monkeypatch):
    def fail(*_):
        raise RuntimeError("secret-host password=hunter2")

    monkeypatch.setattr(pipeline, "retrieve", fail)
    ask(app.run())
    assert "Something went wrong" in app.error[0].value
    assert "hunter2" not in str([e.value for e in [*app.error, *app.markdown]])


def test_empty_answer_shows_an_error(app, with_document, pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "stream_answer", lambda *_: iter(["", " "]))
    ask(app.run())
    assert "Something went wrong" in app.error[0].value
    assert app.session_state.turns == []


def test_startup_failure_is_friendly(monkeypatch):
    from rag.config import ConfigError

    def fail():
        raise ConfigError("Missing settings: DATABASE_URL")

    monkeypatch.setattr("rag.config.load_settings", fail)
    st.cache_resource.clear()
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert "can't start" in app.error[0].value and not app.exception


def upload(app, text="The office opens at nine.", name="mine.pdf"):
    return app.file_uploader[0].upload(name, make_pdf(text), "application/pdf").run()


def test_upload_answers_from_the_visitors_pdf_only(app, with_document):
    ask(app.run())
    upload(app)
    assert not app.error and not app.exception
    assert app.session_state.turns == []  # a new chat for the new document
    ask(app, "When does the office open?")
    _, chunk = app.session_state.turns[0]["sources"][0]
    assert (chunk.document, chunk.page) == ("mine.pdf", 1)

    app.file_uploader[0].clear().run()
    ask(app)
    _, chunk = app.session_state.turns[0]["sources"][0]
    assert chunk.document == "router.txt"


def test_upload_works_without_shared_documents(app):
    upload(app.run())
    assert ask(app).session_state.turns


def test_upload_is_read_once_not_on_every_click(app, pipeline, searched_uploads, monkeypatch):
    calls = []
    original = type(pipeline.embeddings).embed_documents
    monkeypatch.setattr(
        type(pipeline.embeddings),
        "embed_documents",
        lambda self, texts: calls.append(1) or original(self, texts),
    )
    upload(app.run())
    ask(app)
    ask(app)
    assert len(calls) == 1


def test_bad_upload_explains_and_does_not_use_other_documents(app, with_document):
    app.run()
    app.file_uploader[0].upload("bad.pdf", b"not a pdf", "application/pdf").run()
    assert "doesn't look like a PDF" in app.error[0].value
    assert not app.chat_input


def test_upload_limit_per_visit(app):
    app.run()
    for number in range(3):
        assert not upload(app, name=f"{number}.pdf").error
    assert "upload limit" in upload(app, name="4.pdf").error[0].value


def metric(app, label):
    return next(m.value for m in app.metric if m.label == label)


def test_each_answer_is_checked_next_to_it(app, with_document):
    ask(app.run())
    assert app.session_state.turns[0]["check"][0]["supported"] is True
    assert (metric(app, "Supported"), metric(app, "Citations")) == ("1/1", "1/1")
    assert any("Answered by `fake-chat` (main model)" in c.value for c in app.caption)
    assert any("Checked by `inkling-2-mini`" in c.value for c in app.caption)
    app.run()  # the check is kept, not run again
    assert metric(app, "Supported") == "1/1" and not app.exception


def test_a_failed_check_keeps_the_answer(app, with_document, pipeline, monkeypatch):
    def fail(*_):
        raise RuntimeError("judge is down")

    monkeypatch.setattr(pipeline, "check_answer", fail)
    ask(app.run())
    assert any("The router is fast [1]." in m.value for m in app.markdown)
    assert any("Couldn't check" in c.value for c in app.caption)
    assert not app.error and not app.exception


def test_refusals_are_not_sent_to_the_judge(app, with_document, pipeline, monkeypatch):
    from rag.pipeline import NO_ANSWER

    calls = []
    monkeypatch.setattr(pipeline, "stream_answer", lambda *_: iter([NO_ANSWER]))
    monkeypatch.setattr(pipeline, "check_answer", lambda *args: calls.append(args) or [])
    ask(app.run())
    assert calls == [] and any("no claims to check" in c.value for c in app.caption)


def test_upload_and_questions_work_when_embeddings_are_down(app, with_document, pipeline, searched_uploads, monkeypatch):
    def down(*_):
        raise RuntimeError("DEGRADED function cannot be invoked")

    monkeypatch.setattr(type(pipeline.embeddings), "embed_documents", down)
    monkeypatch.setattr(type(pipeline.embeddings), "embed_query", down)
    upload(app.run())
    assert not app.error and not app.exception
    assert "keywords only" in app.warning[0].value
    ask(app, "When does the office open?")
    _, chunk = app.session_state.turns[0]["sources"][0]
    assert (chunk.document, chunk.page) == ("mine.pdf", 1)
    assert any("Keyword search only" in c.value for c in app.caption)


def test_small_talk_gets_a_friendly_reply_without_using_the_api(app, with_document, pipeline, store, monkeypatch):
    def fail(*_):
        raise AssertionError("small talk must not search or call a model")

    monkeypatch.setattr(pipeline, "retrieve", fail)
    monkeypatch.setattr(pipeline, "check_answer", fail)
    ask(app.run(), "how are you doing")
    assert not app.exception and not app.error
    assert any("Hi! I answer questions" in m.value for m in app.markdown)
    assert any("Nothing to check" in c.value for c in app.caption)
    assert app.session_state.asked == 0
    with store.pool.connection() as conn:
        assert conn.execute("SELECT count(*) FROM rag_usage").fetchone()[0] == 0


def test_uploads_during_an_embedding_outage_wait_only_once(app, pipeline, searched_uploads, monkeypatch):
    calls = []

    def down(*_):
        calls.append(1)
        raise RuntimeError("DEGRADED function cannot be invoked")

    monkeypatch.setattr(type(pipeline.embeddings), "embed_documents", down)
    upload(app.run(), name="1.pdf")
    upload(app, name="2.pdf")
    assert len(calls) == 1 and "keywords only" in app.warning[0].value


def test_a_model_never_checks_its_own_answer(app, with_document, pipeline):
    from rag.pipeline import ModelRouter
    from tests.conftest import JUDGE_REPLY
    from langchain_core.language_models import FakeListChatModel

    # The only judge is the model that answered ("fake-chat"), so there is no independent check.
    pipeline.judge_router = ModelRouter([("fake-chat", FakeListChatModel(responses=[JUDGE_REPLY]))])
    ask(app.run())
    assert any("The router is fast [1]." in m.value for m in app.markdown)
    assert any("shouldn't check its own work" in c.value for c in app.caption)
    assert not app.error and not app.exception


def test_a_broken_answer_is_replaced_not_kept(app, with_document, pipeline):
    from langchain_core.language_models import FakeListChatModel

    from rag.pipeline import ModelRouter

    pipeline.router = ModelRouter([
        ("fake-chat", FakeListChatModel(responses=["Half of an answer"], error_on_chunk_number=6)),
        ("backup-chat", FakeListChatModel(responses=["The router is fast [1]."])),
    ])
    ask(app.run())
    assert not app.error and not app.exception
    shown = " ".join(m.value for m in app.markdown)
    assert "The router is fast [1]." in shown and "Half of" not in shown
    assert app.session_state.turns[0]["answer"] == "The router is fast [1]."
    assert any("backup rewrote the whole answer" in c.value for c in app.caption)


def test_when_every_model_breaks_no_half_answer_is_left(app, with_document, pipeline):
    from langchain_core.language_models import FakeListChatModel

    from rag.pipeline import ModelRouter

    pipeline.router = ModelRouter([
        ("fake-chat", FakeListChatModel(responses=["Half of an answer"], error_on_chunk_number=6)),
    ])
    ask(app.run())
    assert "Something went wrong" in app.error[0].value
    assert not any("Half of" in m.value for m in app.markdown)
    assert app.session_state.turns == []


def test_a_small_pdf_is_read_whole_even_during_an_embedding_outage(app, pipeline, monkeypatch):
    def down(*_):
        raise RuntimeError("DEGRADED function cannot be invoked")

    monkeypatch.setattr(type(pipeline.embeddings), "embed_documents", down)
    monkeypatch.setattr(type(pipeline.embeddings), "embed_query", down)
    upload(app.run())
    assert not app.warning  # no keyword-search warning: the PDF isn't searched at all
    ask(app, "What does this document tell me?")
    assert app.session_state.turns[0]["whole_document"]
    captions = " ".join(c.value for c in app.caption)
    assert "Read the whole PDF (1 passages)" in captions and "Keyword search only" not in captions


def test_assessments_are_labelled_in_the_check(app, with_document, pipeline):
    from langchain_core.language_models import FakeListChatModel

    from rag.pipeline import ModelRouter

    reply = ('{"claims": [{"claim": "Router speed is gigabit", "kind": "fact", "supported": true, "citation_ok": true},'
             ' {"claim": "The router is a good choice", "kind": "opinion", "supported": true, "citation_ok": true}]}')
    pipeline.judge_router = ModelRouter([("x/judge", FakeListChatModel(responses=[reply]))])
    ask(app.run())
    assert any("(assessment)" in m.value and "good choice" in m.value for m in app.markdown)
    assert any("An assessment is the model's own conclusion" in c.value for c in app.caption)


def test_each_cited_page_is_named_once(app, pipeline, tmp_path):
    from langchain_core.language_models import FakeListChatModel

    from rag.pipeline import ModelRouter

    pipeline.router = ModelRouter([("fake-chat", FakeListChatModel(responses=["One [1]. Two [2]."]))])
    upload(app.run(), text="The office opens at nine and closes at five. " * 12)  # one page, several chunks
    ask(app, "When does the office open?")
    caption = next(c.value for c in app.caption if "the answer cited" in c.value)
    assert caption.count("mine.pdf p.1") == 1


@pytest.fixture
def slow_judge(pipeline, monkeypatch):
    """A judge that waits until the test lets it answer."""
    import threading

    release = threading.Event()
    claims = [{"claim": "The router is fast", "kind": "fact", "supported": True, "citation_ok": True}]

    def check(answer, chunks, used=None, answered_by=None):
        assert release.wait(10)
        if used is not None:
            used["model"] = "x/judge"
        return claims

    monkeypatch.setattr(pipeline, "check_answer", check)
    yield release
    release.set()


def test_a_new_question_does_not_cancel_the_previous_check(app, with_document, slow_judge):
    ask(app.run(), "How fast is the router?", wait=False)
    assert any("Checking the answer" in c.value for c in app.caption)  # shown at once, judge still busy
    ask(app, "Is it fast?", wait=False)  # asked while the first check is still running
    assert [t["check"] for t in app.session_state.turns] == ["pending", "pending"]
    slow_judge.set()
    wait_for_checks(app)
    assert all(isinstance(t["check"], list) for t in app.session_state.turns)
    assert [m.value for m in app.metric if m.label == "Supported"] == ["1/1", "1/1"]
    assert not any("Checking the answer" in c.value for c in app.caption)


def test_a_check_that_never_returns_is_given_up(app, with_document, slow_judge):
    ask(app.run(), wait=False)
    app.session_state.turns[0]["check_started"] -= 1000  # as if it started long ago and got lost
    app.run()
    assert app.session_state.turns[0]["check"] == "error"
    assert any("Couldn't check this answer" in c.value for c in app.caption)
