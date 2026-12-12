"""Measure quality on questions with known answers. Run it after every change.

    python -m evals.run

Search score: did a page with the answer get retrieved?
Answer score: does the reply contain the key facts, or correctly say it doesn't know?
The checks look for key words, so read the failures before trusting the number.
"""

import json
import sys
import time
from pathlib import Path

from rag.config import load_settings
from rag.db import Store
from rag.pipeline import NO_ANSWER, RagPipeline

PASS_MARK = 0.9
PAUSE_SECONDS = 2  # stay under the free API's requests-per-minute limit


def normalize(text: str) -> str:
    return text.replace("’", "'").replace("‑", "-").lower()


def check_answer(case: dict, answer: str) -> bool:
    """Every item in must_include is required. 'a|b' means either one is fine."""
    answer = normalize(answer)
    refused = normalize(NO_ANSWER) in answer
    if case.get("unanswerable"):
        return refused
    return not refused and all(
        any(normalize(option) in answer for option in item.split("|"))
        for item in case["must_include"]
    )


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    cases = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
    settings = load_settings()
    store = Store(settings.database_url)
    store.check_embedding_model(settings.embedding_model)
    pipeline = RagPipeline(settings, store)

    found = searchable = correct = errors = 0
    times = []
    for case in cases:
        question, pages, answer, status = case["question"], [], "", "FAIL"
        start = time.perf_counter()
        try:
            chunks = pipeline.retrieve(question)
            pages = [c.page for c in chunks]
            answer = "".join(pipeline.stream_answer(question, chunks))
            if check_answer(case, answer):
                status = "PASS"
                correct += 1
        except Exception as error:
            status, answer = "ERROR", f"{type(error).__name__}: {error}"
            errors += 1
        times.append(time.perf_counter() - start)

        hit = case.get("unanswerable") or any(p in case["pages"] for p in pages)
        if not case.get("unanswerable"):
            searchable += 1
            found += hit
        print(f"{status:5} {times[-1]:5.1f}s  {question}")
        if status != "PASS" or not hit:
            print(f"      pages found: {pages}  answer: {answer[:300]!r}")
        time.sleep(PAUSE_SECONDS)
    store.close()

    print(f"\nModels: {', '.join(settings.chat_models)}")
    print(f"Search: {found}/{searchable} questions found a page with the answer")
    print(f"Answers: {correct}/{len(cases)} correct, {errors} errors")
    print(f"Time: median {sorted(times)[len(times) // 2]:.1f}s, slowest {max(times):.1f}s")
    return 0 if correct / len(cases) >= PASS_MARK else 1


if __name__ == "__main__":
    sys.exit(main())
