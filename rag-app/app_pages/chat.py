"""The chat page. All RAG logic lives in the rag/ package."""

import logging
import threading
import time
from itertools import chain

import streamlit as st

import rag

from rag.config import ConfigError, load_settings
from rag.db import Store
from rag.events import EventLog
from rag.pipeline import NO_ANSWER, RESTART, NoModelLeft, RagPipeline, cited_sources, small_talk
from rag.upload import MemoryStore, UploadError, read_upload

st.set_page_config(layout="wide")

log = logging.getLogger("rag_app")
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False

# One JSON log line per event. Once the app has started, events are also saved for the Health
# page. Never pass questions or document text: visitors may type or upload private things.
log_event = EventLog()


@st.cache_resource(show_spinner="Starting up...", max_entries=1)
def get_pipeline(version: str) -> RagPipeline:
    settings = load_settings()
    store = Store(settings.database_url)
    try:
        store.create_schema()
        store.check_embedding_model(settings.embedding_model)
        pipeline = RagPipeline(settings, store)
        pipeline.events = EventLog(store)
        return pipeline
    except Exception:
        store.close()
        raise


@st.cache_data(ttl=300, show_spinner=False)
def get_documents() -> list[tuple[str, int]]:
    return get_pipeline(rag.loaded_version).store.list_documents()


def show_sources(sources) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for number, chunk in sources:
            st.markdown(f"**[{number}]** {chunk.document}, page {chunk.page}")
            st.code(chunk.content, language=None, wrap_lines=True)


def refused(answer: str) -> bool:
    return NO_ANSWER.lower() in answer.lower()


def model_role(name: str) -> str:
    models = settings.chat_models
    if name not in models:
        return "model"
    return "main model" if name == models[0] else f"backup {models.index(name)}"


def show_check(turn: dict) -> None:
    """The panel next to an answer: what an independent AI judge found, plus search and speed."""
    if turn.get("small_talk"):
        st.caption("Nothing to check: this was small talk, so no documents were searched.")
        return
    with st.container(border=True):
        st.markdown("**Answer check**")
        check = turn.get("check")
        claims = check if isinstance(check, list) else []
        cited = [c for c in claims if c["citation_ok"] is not None]
        supported = sum(c["supported"] for c in claims)
        right = sum(c["citation_ok"] is True for c in cited)

        if refused(turn["answer"]):
            st.badge("Said it couldn't find this", icon=":material/block:", color="gray")
            st.caption("There are no claims to check. Refusing is right when the documents don't have the answer.")
        elif check == "pending":
            st.caption(":material/progress_activity: Checking the answer... You can keep asking: "
                       "this panel fills in when the check is done.")
        elif check is None:
            st.caption("Not checked.")
        elif check == "error":
            st.caption("Couldn't check this answer right now. The free AI service may be busy.")
        elif check == "no_judge":
            st.caption("Not checked: the only judge model available is the one that wrote this answer, "
                       "and a model shouldn't check its own work.")
        elif not claims:
            st.caption("The judge found no factual claims to check.")
        elif supported == len(claims):
            st.badge("Supported by the sources", icon=":material/check_circle:", color="green")
        elif supported:
            st.badge("Partly supported", icon=":material/warning:", color="orange")
        else:
            st.badge("Not supported by the sources", icon=":material/cancel:", color="red")

        # A row that stays a row on phones, unlike st.columns.
        with st.container(horizontal=True, wrap=False, gap="medium"):
            st.metric("Supported", f"{supported}/{len(claims)}" if claims else "–",
                      help="Claims in the answer that the sources back up")
            st.metric("Citations", f"{right}/{len(cited)}" if cited else "–",
                      help="Citations that point to a source which supports the claim")
            st.metric("Time", f"{turn['seconds']:.1f}s" if turn.get("seconds") else "–",
                      help="Seconds until the full answer was shown")

        if claims:
            with st.expander("What the judge checked"):
                for claim in claims:
                    mark = ":green[:material/check:]" if claim["supported"] else ":red[:material/close:]"
                    note = {False: " :red[(wrong citation)]", None: " :gray[(no citation)]"}.get(claim["citation_ok"], "")
                    if claim.get("kind") == "opinion":
                        note = " :blue[(assessment)]" + note
                    st.markdown(f"{mark} {claim['claim']}{note}")
                if any(c.get("kind") == "opinion" for c in claims):
                    st.caption("An assessment is the model's own conclusion. It counts as supported when "
                               "the facts in the sources back it up.")

        # Several cited passages can come from one page: name each page once.
        pages = ", ".join(dict.fromkeys(f"{chunk.document} p.{chunk.page}" for _, chunk in turn["sources"]))
        found = turn.get("found")
        st.caption(
            (f"Answered by `{turn['model'].split('/')[-1]}` ({model_role(turn['model'])}). " if turn.get("model") else "")
            + ((f"Read the whole PDF ({found} passages); the answer cited {len(turn['sources'])}"
                if turn.get("whole_document") else
                f"Search found {found} passages; the answer cited {len(turn['sources'])}")
             + (f" ({pages})." if pages else ".") if found is not None else "")
            + (f" First words after {turn['first_seconds']:.1f}s." if turn.get("first_seconds") else "")
            + (f" Checked by `{turn['judge'].split('/')[-1]}`." if turn.get("judge") else "")
            + (" A model stopped partway, so a backup rewrote the whole answer." if turn.get("restarts") else "")
        )
        if turn.get("keyword_only"):
            st.caption(":orange[:material/warning:] Keyword search only: the meaning-based search service is down.")


CHECK_REFRESH_SECONDS = 2
CHECK_GIVE_UP_SECONDS = 120  # two judges with their timeouts finish long before this


def run_check(turn: dict, chunks, pipeline: RagPipeline, log_event) -> None:
    """Check an answer in a background thread, so a new question can't cancel it.

    It only writes into the turn dict (no st.* calls: those don't work outside the page run).
    The panel's fragment sees the result on its next refresh."""
    start = time.perf_counter()
    try:
        judge_used = {}
        claims = pipeline.check_answer(turn["answer"], chunks, judge_used, turn["model"])
        turn["judge"] = judge_used.get("model")
        log_event(
            "answer_checked",
            model=turn["judge"],
            seconds=round(time.perf_counter() - start, 1),
            claims=len(claims),
            supported=sum(c["supported"] for c in claims),
            opinions=sum(c.get("kind") == "opinion" for c in claims),
            answer_model=turn["model"],
        )
        turn["check"] = claims  # last, so the panel never sees a half-finished result
    except NoModelLeft:
        log_event("check_skipped", reason="no_independent_judge", answer_model=turn["model"])
        turn["check"] = "no_judge"
    except Exception as error:
        log_event("check_failed", error=type(error).__name__)
        turn["check"] = "error"


@st.fragment(run_every=CHECK_REFRESH_SECONDS)
def show_pending_check(turn: dict) -> None:
    """A panel that refreshes itself until its background check is done."""
    if turn.get("check") == "pending" and time.monotonic() - turn["check_started"] > CHECK_GIVE_UP_SECONDS:
        turn["check"] = "error"  # the thread was lost (for example, the server restarted)
    if turn.get("check") != "pending":
        st.rerun()  # done: redraw the page once, so the finished panel stops refreshing
    show_check(turn)


def show_check_panel(turn: dict) -> None:
    (show_pending_check if turn.get("check") == "pending" else show_check)(turn)


def write_answer(pieces, slot) -> str:
    """Show the answer as it streams. If a model breaks partway, its text is cleared and a
    backup model writes the whole answer again, so the visitor never keeps half an answer."""
    text = ""
    for piece in pieces:
        if piece is RESTART:
            text = ""
            slot.caption(":material/autorenew: The model stopped partway, so a backup model is "
                         "rewriting the answer...")
            continue
        text += piece
        slot.markdown(text + " ▌")
    slot.markdown(text)
    return text


def show_turn(turn: dict) -> None:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.chat_message("user").write(turn["question"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"])
            show_sources(turn["sources"])
    with right:
        show_check_panel(turn)


def load_upload(file, slot) -> MemoryStore | None:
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
            with slot, st.spinner("Reading your PDF..."):
                # A small PDF is read whole, so it needs no embeddings. For a larger one, None
                # means the embedding service is down: it is then searched by keywords.
                small = len(chunks) <= settings.whole_document_chunks
                upload["store"] = MemoryStore(chunks, None if small else pipeline.embed_chunks(chunks))
            log_event(
                "upload_ready", seconds=round(time.perf_counter() - start, 1), chunks=len(chunks),
                keyword_only=upload["store"].keyword_only,
            )
        except UploadError as error:
            upload["problem"] = str(error)
        except Exception as error:
            log_event("upload_failed", error=type(error).__name__)
            upload["problem"] = "Something went wrong. Please remove the file and try again."
        st.session_state.upload = upload
    if upload["problem"]:
        slot.error(upload["problem"])
    elif upload["store"] is not None and upload["store"].keyword_only and not pipeline.reads_whole(upload["store"]):
        slot.warning(
            "The meaning-based search service is down right now, so your PDF is searched "
            "by keywords only. Use words from the document in your questions."
        )
    return upload["store"]


try:
    pipeline = get_pipeline(rag.loaded_version)
    log_event = pipeline.events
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

left, right = st.columns([3, 2], gap="large")
left.title("Ask the docs")

with st.sidebar:
    st.subheader("Your PDF")
    file = st.file_uploader(
        "Ask about your own PDF",
        type="pdf",
        max_upload_size=settings.upload_max_mb,
        help=f"Up to {settings.upload_max_pages} pages. It must contain real text, not scans.",
    )
    # Parts that come and go sit in fixed slots. Otherwise, while an answer is being written,
    # Streamlit keeps showing a faded copy of whatever moved.
    own_pdf = load_upload(file, st.empty())
    st.caption(
        "Only you can ask about it, and it isn't saved. Its text is sent to an AI service "
        "to answer you, so don't upload private files."
    )
    document_list = st.empty()
    if own_pdf is None and documents:
        with document_list.container():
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

note = left.empty()
if own_pdf:
    note.caption("Answers come only from your PDF, with page numbers. Remove it to go back.")
elif file is not None:
    note.info("Your PDF couldn't be used. See the message in the side panel.")
    st.stop()
elif documents:
    note.caption("Answers come only from the documents in the side panel. You can also upload your own PDF there.")
else:
    note.info("No documents have been added yet. Upload a PDF in the side panel to start.")
    st.stop()

for turn in st.session_state.turns:
    show_turn(turn)

question = st.chat_input("Ask a question", max_chars=settings.max_question_chars)
with right:
    st.caption(
        "Every answer is checked by a second AI model, from a different company than the main "
        "model. It can be wrong too: the Evaluation page shows how often."
    )
    example = st.empty()
    if not st.session_state.turns and not question:
        with example.container(border=True):
            st.markdown("**Answer check**")
            st.caption("Ask a question and its check appears here: how many claims the sources support, "
                       "whether each citation points to the right source, and how long the answer took.")

def small_talk_reply(kind: str) -> str:
    topic = "your PDF" if own_pdf else "the documents in the side panel"
    if kind == "thanks":
        return f"You're welcome! Ask me anything else about {topic}."
    if kind == "bye":
        return "Bye! Come back any time."
    example = "What is this document about?" if own_pdf else "How do I load a PDF in LangChain?"
    return (
        f"Hi! I answer questions using only {topic}, and show the source of every fact. "
        f"Try asking: *{example}*"
    )


if question and question.strip() and small_talk(question):
    # Answered here: no search, no model, no check, and it doesn't count towards the limits.
    turn = {"question": question.strip(), "answer": small_talk_reply(small_talk(question)),
            "sources": [], "small_talk": True}
    st.session_state.turns.append(turn)
    log_event("small_talk")
    show_turn(turn)
elif question and question.strip():
    question = question.strip()
    left, right = st.columns([3, 2], gap="large")
    left.chat_message("user").write(question)
    with left.chat_message("assistant"):
        start = time.perf_counter()
        answer_slot = st.empty()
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
                history = [(t["question"], t["answer"]) for t in st.session_state.turns if not t.get("small_talk")]
                search_question = pipeline.standalone_question(question, history)
                # The model can take a few seconds to start, so keep the spinner until it does.
                used = {}
                chunks = pipeline.retrieve(search_question, own_pdf, used)
                words = pipeline.stream_answer(search_question, chunks, used)
                first = next((w for w in words if isinstance(w, str) and w.strip()), None)
                if first is None:
                    raise RuntimeError("empty answer")
            first_seconds = time.perf_counter() - start
            answer = write_answer(chain([first], words), answer_slot)
        except Exception as error:
            answer_slot.empty()  # don't leave half an answer on screen
            log_event("question_failed", error=type(error).__name__)
            st.error("Something went wrong while answering. Please try again in a minute.")
            st.stop()
        sources = cited_sources(answer, chunks)
        show_sources(sources)

    turn = {
        "question": question,
        "answer": answer,
        "sources": sources,
        "found": len(chunks),
        "first_seconds": first_seconds,
        "seconds": time.perf_counter() - start,
        "model": used.get("model"),
        "keyword_only": used.get("keyword_only", False),
        "whole_document": used.get("whole_document", False),
        "restarts": used.get("restarts", 0),
        # Refusals aren't checked. Everything else is checked in the background (see run_check).
        "check": None if refused(answer) else "pending",
        "check_started": time.monotonic(),
    }
    st.session_state.turns.append(turn)
    if turn["check"] == "pending":
        threading.Thread(
            target=run_check, args=(turn, chunks, pipeline, log_event), name="answer-check", daemon=True
        ).start()
    log_event(
        "question_answered",
        model=turn["model"],
        seconds=round(turn["seconds"], 1),
        first_seconds=round(first_seconds, 1),
        chunks=len(chunks),
        cited=len(sources),
        refused=refused(answer),
        keyword_only=turn["keyword_only"],
        whole_document=turn["whole_document"],
        restarts=turn["restarts"],
    )

    with right:
        show_check_panel(turn)
