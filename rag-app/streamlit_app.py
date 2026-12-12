"""The chat page. All RAG logic lives in the rag/ package."""

import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path

import streamlit as st

# On Streamlit Community Cloud, settings come from the app's Secrets page.
try:
    for key, value in st.secrets.items():
        if isinstance(value, (str, int, float)):
            os.environ.setdefault(key, str(value))
except FileNotFoundError:
    pass  # running locally with a .env file



def load_latest_code() -> str:
    """Drop the old rag/ code from memory when a new version was deployed.

    Streamlit Cloud updates the files without restarting Python, so without this the app
    would keep running the old code until someone rebooted it.
    """
    files = sorted((Path(__file__).parent / "rag").glob("*.py"))
    version = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()
    if getattr(sys.modules.get("rag"), "loaded_version", version) != version:
        for name in [m for m in sys.modules if m == "rag" or m.startswith("rag.")]:
            del sys.modules[name]
    import rag

    rag.loaded_version = version
    return version


CODE_VERSION = load_latest_code()

from rag.config import ConfigError, load_settings
from rag.db import Store
from rag.pipeline import RagPipeline, cited_sources
from rag.upload import MemoryStore, UploadError, build_store, read_upload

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


@st.cache_resource(show_spinner="Starting up...", max_entries=1)
def get_pipeline(version: str) -> RagPipeline:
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
    return get_pipeline(CODE_VERSION).store.list_documents()


def show_sources(sources) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for number, chunk in sources:
            st.markdown(f"**[{number}]** {chunk.document}, page {chunk.page}")
            st.code(chunk.content, language=None, wrap_lines=True)


def load_upload(file) -> MemoryStore | None:
    """Prepare a visitor's PDF once, and remember the result (or the problem) for this visit."""
    if file is None:
        st.session_state.upload = None
        return None
    upload = st.session_state.upload
    if upload is None or upload["id"] != file.file_id:
        upload = {"id": file.file_id, "store": None, "problem": None}
        start = time.perf_counter()
        try:
            chunks = read_upload(file.name, file.getvalue(), settings)
            if st.session_state.uploaded >= settings.session_upload_limit:
                raise UploadError("You've reached the upload limit for this visit.")
            # Reading a PDF uses the API too, so it counts towards the daily limit.
            if not pipeline.store.use_daily_question(settings.daily_question_limit):
                raise UploadError("The app has reached its free limit for today.")
            st.session_state.uploaded += 1
            with st.spinner("Reading your PDF..."):
                upload["store"] = build_store(chunks, pipeline.embeddings)
            log_event(
                "upload_ready", chunks=len(chunks), seconds=round(time.perf_counter() - start, 1)
            )
        except UploadError as error:
            upload["problem"] = str(error)
        except Exception as error:
            log_event("upload_failed", error=type(error).__name__)
            upload["problem"] = "Something went wrong. Please remove the file and try again."
        st.session_state.upload = upload
    if upload["problem"]:
        st.error(upload["problem"])
    return upload["store"]


try:
    pipeline = get_pipeline(CODE_VERSION)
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
st.session_state.setdefault("uploaded", 0)
st.session_state.setdefault("upload", None)
st.session_state.setdefault("source", None)

st.title("Ask the docs")

with st.sidebar:
    st.subheader("Your PDF")
    file = st.file_uploader(
        "Ask about your own PDF",
        type="pdf",
        max_upload_size=settings.upload_max_mb,
        help=f"Up to {settings.upload_max_pages} pages. It must contain real text, not scans.",
    )
    own_pdf = load_upload(file)
    st.caption(
        "Only you can ask about it, and it isn't saved. Its text is sent to an AI service "
        "to answer you, so don't upload private files."
    )
    if own_pdf is None and documents:
        st.subheader("Documents")
        for name, _ in documents:
            st.text(name)
    if st.button("Clear chat"):
        st.session_state.turns = []
        st.rerun()
    st.caption("AI can make mistakes, so check the sources. Please don't enter private information.")

# Start a new chat when the documents change, so old answers don't mix with new ones.
source = st.session_state.upload["id"] if own_pdf else None
if source != st.session_state.source:
    st.session_state.source = source
    st.session_state.turns = []

if own_pdf:
    st.caption("Answers come only from your PDF, with page numbers. Remove it to go back.")
elif file is not None:
    st.info("Your PDF couldn't be used. See the message in the side panel.")
    st.stop()
elif documents:
    st.caption("Answers come only from the documents in the side panel. You can also upload your own PDF there.")
else:
    st.info("No documents have been added yet. Upload a PDF in the side panel to start.")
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
                chunks = pipeline.retrieve(search_question, own_pdf)
                # The model can take a few seconds to start, so keep the spinner until it does.
                words = pipeline.stream_answer(search_question, chunks)
                first = next((w for w in words if w.strip()), None)
                if first is None:
                    raise RuntimeError("empty answer")
            answer = st.write_stream(chain([first], words))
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
