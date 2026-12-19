"""How the live app is doing: answers, speed, model hand-overs and failures, from saved events.

Only event names, model names, timings and error types are stored, never questions, answers or
documents. It makes no AI calls, so it costs nothing to view.
"""

import streamlit as st

import rag
from rag.config import load_settings
from rag.db import EVENT_DAYS_KEPT, Store

st.set_page_config(layout="centered")


@st.cache_resource(show_spinner=False, max_entries=1)
def get_store(version: str) -> tuple[Store, tuple[str, ...]]:
    settings = load_settings()
    store = Store(settings.database_url)
    store.create_schema()
    return store, settings.chat_models


@st.cache_data(ttl=60, show_spinner="Loading...")
def get_summary(days: int, version: str) -> dict:
    store, _ = get_store(version)
    return store.event_summary(days)


def percent(part: int, whole: int) -> str:
    return f"{part / whole:.0%}" if whole else "–"


def seconds(value) -> str:
    return f"{value:.1f}s" if value is not None else "–"


def short(name: str | None) -> str:
    return name.split("/")[-1] if name else "unknown"


st.title("How is the app doing?")
st.caption(
    "Live numbers from real visits. Only event types, model names and timings are saved, never "
    f"questions, answers or documents, and they are deleted after {EVENT_DAYS_KEPT} days."
)

days = st.segmented_control(
    "Period", [1, 7, 30], default=7, format_func=lambda d: "Last 24 hours" if d == 1 else f"Last {d} days"
) or 7

try:
    _, chat_models = get_store(rag.loaded_version)
    data = get_summary(days, rag.loaded_version)
except Exception:
    st.error("The numbers can't be loaded right now. Please try again in a minute.")
    st.stop()

counts = data["counts"]
answered = counts.get("question_answered", 0)
if not answered and not counts:
    st.info("No visits in this period yet.")
    st.stop()

by_main = sum(a["answers"] for a in data["answers"] if a["model"] == chat_models[0])
checked = counts.get("answer_checked", 0)
check_attempts = checked + counts.get("check_failed", 0) + counts.get("check_skipped", 0)
answer_failures = sum(f["failures"] for f in data["failures"] if f["role"] == "answer")
all_answers = [a for a in data["answers"] if a["median_first_seconds"] is not None]
# A weighted middle value across models is close enough for a summary tile.
first_words = (
    sum(a["median_first_seconds"] * a["answers"] for a in all_answers) / sum(a["answers"] for a in all_answers)
    if all_answers else None
)

def tiles(*metrics) -> None:
    """Metric tiles two per row, so they line up on wide and narrow screens."""
    for i in range(0, len(metrics), 2):
        for column, (label, value, note) in zip(st.columns(2), metrics[i : i + 2]):
            column.metric(label, value, help=note, border=True)


st.subheader("Answers")
tiles(
    ("Questions answered", answered, None),
    ("Typical wait for first words", seconds(first_words),
     "Average of each model's median time from sending a question to the first words"),
    ("Answered by the main model", percent(by_main, answered),
     "The rest were answered by a backup because the main model failed or was resting"),
    ("Answers checked by the judge", percent(checked, check_attempts), "Refusals and small talk are not checked"),
)

st.subheader("Problems")
tiles(
    ("Chat model failures", answer_failures,
     "Each one handed the question to a backup, so it doesn't mean a visitor saw an error"),
    ("Errors shown to visitors", counts.get("question_failed", 0), None),
    ("Embedding service failures", counts.get("embedding_failed", 0),
     "Search used keywords only until the service came back"),
    ("Judge failures", counts.get("check_failed", 0), None),
)

if data["answers"]:
    st.subheader("Which models answered")
    st.table({
        "Model": [short(a["model"]) for a in data["answers"]],
        "Answers": [a["answers"] for a in data["answers"]],
        "Median time": [seconds(a["median_seconds"]) for a in data["answers"]],
        "First words": [seconds(a["median_first_seconds"]) for a in data["answers"]],
        "Keyword search only": [a["keyword_only"] for a in data["answers"]],
        "Rewritten after a break": [a["restarted"] for a in data["answers"]],
    })

if data["failures"]:
    st.subheader("Model failures")
    st.table({
        "Model": [short(f["model"]) for f in data["failures"]],
        "Used as": [f["role"] for f in data["failures"]],
        "Failures": [f["failures"] for f in data["failures"]],
        "Broke partway": [f["partway"] for f in data["failures"]],
    })
    st.caption("A failed model is skipped for 5 minutes, so one outage shows up as only a few failures.")

if data["judges"]:
    st.subheader("Judges")
    st.table({
        "Judge": [short(j["model"]) for j in data["judges"]],
        "Answers checked": [j["checks"] for j in data["judges"]],
        "Median time": [seconds(j["median_seconds"]) for j in data["judges"]],
    })

st.subheader("Other activity")
st.table({
    "": ["PDFs uploaded", "Small talk replies", "Questions stopped by the daily limit"],
    "Count": [counts.get("upload_ready", 0), counts.get("small_talk", 0), counts.get("daily_limit_reached", 0)],
})
