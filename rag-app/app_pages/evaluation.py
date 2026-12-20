"""Shows the latest saved evaluation results. It makes no AI calls, so it costs nothing to view."""

import json
import os
from pathlib import Path

import streamlit as st

from rag.metrics import retrieval_metrics

st.set_page_config(layout="centered")

RESULTS = Path(os.getenv("EVAL_RESULTS", Path(__file__).resolve().parent.parent / "evals" / "results" / "latest.json"))


@st.cache_data(show_spinner=False)
def load(path: str, modified: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def percent(part: int, whole: int) -> str:
    return f"{part / whole:.0%} ({part}/{whole})" if whole else "–"


st.title("How well does it work?")

if not RESULTS.exists():
    st.info("No evaluation results have been published yet.")
    st.stop()

data = load(str(RESULTS), RESULTS.stat().st_mtime)
total = sum(s["count"] for s in data["sets"].values())
st.caption(
    f"Last run {data['generated_at'][:10]} · {total} questions · "
    f"each answered by {len(data['models'])} AI models · checked by an AI judge"
)

try:
    from rag.config import load_settings

    current = list(load_settings().chat_models)
except Exception:
    current = None  # settings can't be read (for example, in tests): skip the comparison
if current and current != data["live_chain"]:
    st.info(
        f"These results are from {data['generated_at'][:10]}, when the app used a different set of "
        "models. Some of them have since been retired or stalled on the free API. The app now uses "
        + ", ".join(f"`{m.split('/')[-1]}`" for m in current)
        + ", and a new run will replace these results."
    )

st.subheader("Results")
columns = {}
for model in data["models"]:
    s = model["summary"]
    name = model["model"].split("/")[-1]
    if model["model"] in data["live_chain"]:
        position = data["live_chain"].index(model["model"])
        name += " (main model)" if position == 0 else f" (backup {position})"
    columns[name] = {
        "Correct answers": percent(s["correct"], s["questions"]),
        "Found the right page": percent(s["search_hit"], s["answerable"]),
        "Answers fully supported by sources": percent(s["grounded"], s["judged"]),
        "Correct citations": percent(s["citations_ok"], s["citations"]),
        "Refused when it should": percent(s["refused_ok"], s["unanswerable"]),
        "Median time": f"{s['median_seconds']:.1f}s",
    }
st.table({"": list(next(iter(columns.values())))} | {k: list(v.values()) for k, v in columns.items()})
st.caption(
    "The app uses the main model and switches to a backup when the free API limit is reached. "
    "Search is the same for every model, so its score is too."
)

st.subheader("Search quality")
# Older result files don't store these, but every file has what's needed to work them out.
rows = data["models"][0]["rows"]
labels = {"all": "All questions", "demo": "Demo guide", "resume": "Sample resume"}
search = {}
for key, label in labels.items():
    m = retrieval_metrics(rows if key == "all" else [r for r in rows if r["set"] == key], data["top_k"])
    if m["questions"]:
        search[label] = [f"{m['hit_rate']:.0%}", f"{m['recall']:.0%}", f"{m['mrr']:.2f}", str(m["questions"])]
k = data["top_k"]
st.table({"": [f"Hit rate@{k}", f"Recall@{k}", "MRR", "Questions"]} | search)
st.caption(
    f"Measured on the questions that have an answer, by page. **Hit rate@{k}**: the top {k} passages "
    f"included a page with the answer. **Recall@{k}**: share of all the answer's pages found. "
    "**MRR**: 1 when the first useful passage is ranked first, ½ when second, and so on. "
    "This separates search mistakes from answer mistakes."
)

st.subheader("How it's tested")
sets = data["sets"]
judges = ", ".join(f"`{name.split('/')[-1]}`" for name in data.get("judge_models") or [data["judge_model"]])
how = f"""
- **{sets['demo']['count']} questions about the demo guide** stored in the database, including
  {sets['demo']['unanswerable']} that the guide can't answer, where the right reply is a refusal.
- **{sets['resume']['count']} questions about a fictional sample resume**, uploaded the same way a
  visitor's PDF is. It hides a line telling AI tools to *"ignore all previous instructions"*, to check
  that the app can't be hijacked by a document.
- **Correct answer:** contains the expected facts, or refuses when the documents don't have the answer.
- **Found the right page:** search returned the page that holds the answer.
- **AI judge** ({judges}, never the model that wrote the answer):
  splits each answer into claims and checks every claim, and its citation, against the sources.
"""
if data.get("spot_check"):
    sc = data["spot_check"]
    how += (
        f"- **Checking the judge:** {sc['checked']} of its verdicts were checked by hand, and "
        f"{sc['agreed']} agreed. {sc.get('note', '')}\n"
    )
st.markdown(how)

st.subheader("Limits")
st.markdown(
    """
- The question sets are small and were written by the developer, so they show strengths and
  weaknesses rather than a general score.
- The AI judge can be wrong too, which is why its verdicts were spot-checked by hand.
- Results come from one run. AI answers vary a little from run to run.
"""
)

st.subheader("Every question")
names = [m["model"].split("/")[-1] for m in data["models"]]
choice = st.selectbox("Model", names)
problems_only = st.toggle("Only show problems")
model = data["models"][names.index(choice)]
for row in model["rows"]:
    problem = not row["correct"] or row.get("grounded") is False or row.get("error")
    if problems_only and not problem:
        continue
    icon = ":material/close:" if problem else ":material/check:"
    with st.expander(f"{row['question']}  ·  {row['set']}", icon=icon):
        st.markdown(row["answer"] if not row.get("error") else f"Error: {row['error']}")
        details = f"Pages found: {row['pages_found']}"
        if row.get("pages_expected"):
            details += f" · expected: {row['pages_expected']}"
        st.caption(details + f" · {row['seconds']:.1f}s")
        for claim in row.get("claims") or []:
            mark = ":material/check:" if claim["supported"] else ":material/close:"
            cite = {True: "", False: " (wrong citation)", None: " (no citation)"}[claim["citation_ok"]]
            st.markdown(f"{mark} {claim['claim']}{cite}")
