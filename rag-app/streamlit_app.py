"""The chat page. All RAG logic lives in the rag/ package."""

import json
import logging
import os
import time
from datetime import datetime, timezone

import streamlit as st

# On Streamlit Community Cloud, settings come from the app's Secrets page.
try:
    for key, value in st.secrets.items():
        if isinstance(value, (str, int, float)):
            os.environ.setdefault(key, str(value))
except FileNotFoundError:
    pass  # running locally with a .env file

from rag.config import ConfigError, load_settings
from rag.db import Store
from rag.pipeline import RagPipeline, cited_sources

st.set_page_config(page_title="Ask the docs", page_icon=":material/menu_book:")

log = logging.getLogger("rag_app")
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def log_event(event: str, **data) -> None:
    """One JSON line per event. Questions are not logged, because visitors may type private things."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log.info(json.dumps({"time": now, "event": event, **data}))


@st.cache_resource(show_spinner="Starting up...")
def get_pipeline() -> RagPipeline:
    settings = load_settings()
    store = Store(settings.database_url)
    try:
        store.create_schema()
        store.check_embedding_model(settings.embedding_model)
        return RagPipeline(settings, store)
    except Exception:
        store.close()
        raise


@st.cache_data(ttl=300, show_spinner=False)
def get_documents() -> list[tuple[str, int]]:
    return get_pipeline().store.list_documents()


def show_sources(sources) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for number, chunk in sources:
            st.markdown(f"**[{number}]** {chunk.document}, page {chunk.page}")
            st.code(chunk.content, language=None, wrap_lines=True)


try:
    pipeline = get_pipeline()
    documents = get_documents()
except Exception as error:
    # Visitors get a short message. The details go to the private logs.
    log_event("startup_failed", error=type(error).__name__)
    if isinstance(error, ConfigError):
        log.error(str(error))
    st.error("The app can't start right now. Please try again in a few minutes.")
    st.stop()

settings = pipeline.settings
st.session_state.setdefault("turns", [])
st.session_state.setdefault("asked", 0)

st.title("Ask the docs")
st.caption("Answers come only from the documents listed on the left, with page numbers.")

with st.sidebar:
    st.subheader("Documents")
    for name, _ in documents:
        st.markdown(f"- {name}")
    if st.button("Clear chat"):
        st.session_state.turns = []
        st.rerun()
    st.caption("AI can make mistakes, so check the sources. Please don't enter private information.")

if not documents:
    st.info("No documents have been added yet.")
    st.stop()

for turn in st.session_state.turns:
    st.chat_message("user").write(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(turn["answer"])
        show_sources(turn["sources"])

question = st.chat_input("Ask a question", max_chars=settings.max_question_chars)
if question and question.strip():
    question = question.strip()
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        start = time.perf_counter()
        try:
            if st.session_state.asked >= settings.session_question_limit:
                st.warning("You've reached the question limit for this visit.")
                st.stop()
            if not pipeline.store.use_daily_question(settings.daily_question_limit):
                log_event("daily_limit_reached")
                st.warning("The app has reached its free limit for today. Please come back tomorrow.")
                st.stop()
            st.session_state.asked += 1

            with st.spinner("Searching the documents..."):
                history = [(t["question"], t["answer"]) for t in st.session_state.turns]
                search_question = pipeline.standalone_question(question, history)
                chunks = pipeline.retrieve(search_question)
            answer = st.write_stream(pipeline.stream_answer(search_question, chunks))
        except Exception as error:
            log_event("question_failed", error=type(error).__name__)
            st.error("Something went wrong while answering. Please try again in a minute.")
        else:
            sources = cited_sources(answer, chunks)
            show_sources(sources)
            st.session_state.turns.append(
                {"question": question, "answer": answer, "sources": sources}
            )
            log_event(
                "question_answered",
                seconds=round(time.perf_counter() - start, 1),
                chunks=len(chunks),
                cited=len(sources),
            )
