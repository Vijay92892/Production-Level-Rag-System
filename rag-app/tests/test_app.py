"""Drive the real chat page with fake models."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from ingest import ingest_file

APP = str(Path(__file__).parent.parent / "streamlit_app.py")


@pytest.fixture
def app(pipeline, settings, monkeypatch):
    monkeypatch.setattr("rag.config.load_settings", lambda: settings)
    monkeypatch.setattr("rag.pipeline.RagPipeline", lambda *_: pipeline)
    st.cache_resource.clear()
    st.cache_data.clear()
    yield AppTest.from_file(APP, default_timeout=30)
    st.cache_resource.clear()
    st.cache_data.clear()


@pytest.fixture
def with_document(pipeline, tmp_path):
    path = tmp_path / "router.txt"
    path.write_text("The router has gigabit speeds.")
    ingest_file(path, pipeline)


def ask(app, text="How fast is the router?"):
    return app.chat_input[0].set_value(text).run()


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
    assert "No documents" in app.info[0].value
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


def test_startup_failure_is_friendly(monkeypatch):
    from rag.config import ConfigError

    def fail():
        raise ConfigError("Missing settings: DATABASE_URL")

    monkeypatch.setattr("rag.config.load_settings", fail)
    st.cache_resource.clear()
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert "can't start" in app.error[0].value and not app.exception
