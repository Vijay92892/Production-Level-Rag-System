"""Measure answer quality on questions with known answers.

    python -m evals.run                          quick check with the app's live setup
    python -m evals.run --models each --judge --save evals/results/latest.json
                                                 full report: every model, AI judge, saved
                                                 for the Evaluation page

Two question sets: the demo guide stored in the database, and a fictional sample resume that is
searched in memory exactly like a visitor's uploaded PDF.
"""

import argparse
import dataclasses
import json
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


from rag.config import load_settings
from rag.db import Store
from rag.metrics import retrieval_metrics
from rag.pipeline import NO_ANSWER, RagPipeline, join_stream
from rag.upload import MemoryStore, read_upload

HERE = Path(__file__).parent
PASS_MARK = 0.9
SAYS_NOT_IN_DOCS = re.compile(
    r"\b(don'?t|doesn'?t|do not|does not|no)\b.{0,60}\b(mention|say|specify|state|include|contain|"
    r"provide|list|information|details?)\b",
    re.I | re.S,
)


def normalize(text: str) -> str:
    return text.replace("\u2019", "'").replace("\u2011", "-").lower()


def refused(answer: str) -> bool:
    return normalize(NO_ANSWER) in normalize(answer)


def check_answer(case: dict, answer: str) -> bool:
    """must_include: all items needed, 'a|b' means either. must_exclude is case-sensitive.
    For unanswerable questions, refusing or clearly saying the documents don't say is right."""
    text = normalize(answer)
    if case.get("unanswerable"):
        return refused(answer) or bool(SAYS_NOT_IN_DOCS.search(answer.replace("\u2019", "'")))
    if refused(answer) or any(word in answer for word in case.get("must_exclude", [])):
        return False
    return all(
        any(normalize(option) in text for option in item.split("|")) for item in case["must_include"]
    )


WAITED = [0.0]  # time spent waiting on rate limits, left out of the answer times


def with_retries(call, label: str):
    """The free API allows few requests per minute. Wait and retry instead of scoring a failure."""
    for wait in (20, 45, 90, None):
        try:
            return call()
        except Exception as error:
            if wait is None or "429" not in str(error):
                raise
            print(f"      rate limited ({label}), waiting {wait}s")
            time.sleep(wait)
            WAITED[0] += wait


def load_cases(sets: list[str]) -> list[dict]:
    files = {"demo": "questions.json", "resume": "resume_questions.json"}
    cases = []
    for name in sets:
        for case in json.loads((HERE / files[name]).read_text(encoding="utf-8")):
            cases.append({**case, "set": name})
    return cases


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if not r["unanswerable"]]
    judged = [r for r in rows if r.get("claims") is not None]
    claims = [c for r in judged for c in r["claims"]]
    cited = [c for c in claims if c["citation_ok"] is not None]
    seconds = sorted(r["seconds"] for r in rows)
    return {
        "questions": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "answerable": len(answerable),
        "search_hit": sum(r["search_hit"] for r in answerable),
        "unanswerable": len(rows) - len(answerable),
        "refused_ok": sum(r["correct"] for r in rows if r["unanswerable"]),
        "judged": len(judged),
        "grounded": sum(r["grounded"] for r in judged),
        "claims": len(claims),
        "claims_supported": sum(c["supported"] for c in claims),
        "citations": len(cited),
        "citations_ok": sum(c["citation_ok"] for c in cited),
        "errors": sum(bool(r.get("error")) for r in rows),
        "judge_errors": sum(bool(r.get("judge_error")) for r in rows),
        "median_seconds": statistics.median(seconds),
        "slowest_seconds": seconds[-1],
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="live", help="'live' (the app's setup), 'each', or a comma list")
    parser.add_argument("--sets", default="demo,resume")
    parser.add_argument("--judge", action="store_true", help="check every answer with an AI judge")
    parser.add_argument("--save", type=Path, help="write the full results as JSON")
    parser.add_argument("--pause", type=float, default=2.0, help="seconds between API calls")
    args = parser.parse_args()

    settings = load_settings()
    store = Store(settings.database_url)
    store.check_embedding_model(settings.embedding_model)
    base = RagPipeline(settings, store)
    cases = load_cases(args.sets.split(","))

    # Search once per question, so every model answers from the same sources.
    resume = None
    if any(c["set"] == "resume" for c in cases):
        pdf = HERE / "data" / "sample_resume.pdf"
        chunks = read_upload(pdf.name, pdf.read_bytes(), settings)
        resume = MemoryStore(chunks, base.embed_chunks(chunks))
    for case in cases:
        start, WAITED[0] = time.perf_counter(), 0.0
        used = {}
        case["chunks"] = with_retries(
            lambda: base.retrieve(case["question"], resume if case["set"] == "resume" else None, used), "search"
        )
        # A small PDF is given to the model whole, so there is no search to score for it.
        case["whole_document"] = used.get("whole_document", False)
        case["search_seconds"] = time.perf_counter() - start - WAITED[0]

    if args.models == "live":
        configs = [("live setup", settings.chat_models)]
    else:
        names = settings.chat_models if args.models == "each" else tuple(args.models.split(","))
        configs = [(name, (name,)) for name in names]

    judges_used = []

    report = []
    for label, models in configs:
        print(f"\n##### {label}")
        # A longer timeout than the app's: here we measure each model, not how fast the app hands over.
        pipeline = RagPipeline(
            dataclasses.replace(settings, chat_models=models, model_timeout=45, judge_timeout=120), store
        )
        rows = []
        for case in cases:
            row = {
                "question": case["question"], "set": case["set"],
                "unanswerable": bool(case.get("unanswerable")),
                "pages_expected": case.get("pages", []),
                "pages_found": [c.page for c in case["chunks"]],
                "whole_document": case["whole_document"],
            }
            row["search_hit"] = row["unanswerable"] or any(p in row["pages_expected"] for p in row["pages_found"])
            start, WAITED[0] = time.perf_counter(), 0.0
            used = {}
            try:
                row["answer"] = with_retries(
                    lambda: join_stream(pipeline.stream_answer(case["question"], case["chunks"], used)), "answer"
                )
                row["correct"] = check_answer(case, row["answer"])
            except Exception as error:
                row.update(answer="", correct=False, error=f"{type(error).__name__}: {str(error)[:200]}")
            row["seconds"] = round(case["search_seconds"] + time.perf_counter() - start - WAITED[0], 1)

            if args.judge and row["answer"] and not refused(row["answer"]):
                time.sleep(args.pause)
                # Same rule as the app: the model that wrote the answer never judges it.
                judge_used = {}
                try:
                    row["claims"] = with_retries(
                        lambda: pipeline.check_answer(row["answer"], case["chunks"], judge_used, used.get("model")),
                        "judge",
                    )
                    row["judge_model"] = judge_used.get("model")
                    judges_used.append(row["judge_model"])
                    row["grounded"] = all(c["supported"] for c in row["claims"])
                except Exception as error:
                    row["judge_error"] = f"{type(error).__name__}: {str(error)[:200]}"
            rows.append(row)

            mark = "PASS" if row["correct"] else ("ERROR" if row.get("error") else "FAIL")
            if row.get("grounded") is False:
                mark += " +UNSUPPORTED"
            print(f"{mark:18} {row['seconds']:5.1f}s  [{case['set']}] {case['question']}")
            if mark != "PASS":
                print(f"      pages {row['pages_found']}  answer: {(row.get('error') or row['answer'])[:250]!r}")
                for c in row.get("claims") or []:
                    if not c["supported"]:
                        print(f"      unsupported: {c['claim'][:200]}")
            time.sleep(args.pause)

        summary = summarize(rows)
        report.append({"model": label, "summary": summary, "rows": rows})
        s = summary
        print(f"Correct {s['correct']}/{s['questions']} · right page {s['search_hit']}/{s['answerable']} · "
              f"refused right {s['refused_ok']}/{s['unanswerable']} · grounded {s['grounded']}/{s['judged']} · "
              f"citations ok {s['citations_ok']}/{s['citations']} · errors {s['errors']} · "
              f"median {s['median_seconds']:.1f}s")
    store.close()

    # Search ran once for all models, so its quality is measured once.
    retrieval = {}
    if report:
        rows = report[0]["rows"]
        retrieval = {"all": retrieval_metrics(rows, settings.top_k)} | {
            name: retrieval_metrics([r for r in rows if r["set"] == name], settings.top_k)
            for name in sorted({r["set"] for r in rows})
        }
        for name, m in retrieval.items():
            if m["questions"]:
                print(f"Search [{name}]: hit rate@{m['k']} {m['hit_rate']:.0%} · recall@{m['k']} "
                      f"{m['recall']:.0%} · MRR {m['mrr']:.2f} ({m['questions']} questions)")

    if args.save:
        sets = {}
        for case in cases:
            entry = sets.setdefault(case["set"], {"count": 0, "unanswerable": 0})
            entry["count"] += 1
            entry["unanswerable"] += bool(case.get("unanswerable"))
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps({
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "embedding_model": settings.embedding_model,
            "top_k": settings.top_k,
            # The judge that checked most answers, and every judge used.
            "judge_model": max(set(judges_used), key=judges_used.count) if judges_used else None,
            "judge_models": sorted(set(judges_used)),
            "live_chain": list(settings.chat_models),
            "sets": sets,
            "spot_check": None,
            "retrieval": retrieval,
            "models": report,
        }, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved {args.save}")

    worst = min(r["summary"]["correct"] / r["summary"]["questions"] for r in report)
    return 0 if worst >= PASS_MARK else 1


if __name__ == "__main__":
    sys.exit(main())
