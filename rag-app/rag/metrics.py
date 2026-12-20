"""Search-quality metrics for the evaluation. Plain functions, so the Evaluation page can show
them from saved results without any AI calls.

Relevance is judged by page: a found passage counts if it is on a page the question's answer
is on. That is coarser than judging each passage, but it matches how the test set is labelled.
"""

from collections.abc import Sequence


def first_hit_rank(expected: Sequence[int], found: Sequence[int]) -> int | None:
    """1-based position of the first found passage on an expected page, or None."""
    return next((rank for rank, page in enumerate(found, start=1) if page in expected), None)


def retrieval_metrics(rows: Sequence[dict], k: int = 5) -> dict:
    """Hit rate, recall and MRR over the answerable questions in `rows`.

    - hit_rate: share of questions where the top k found at least one expected page.
    - recall: share of each question's expected pages that the top k found, averaged.
    - mrr: mean of 1 / (position of the first relevant passage), 0 when none was found.
    """
    # Questions on a PDF that was read whole had no search, so there is nothing to score.
    scored = [r for r in rows if not r["unanswerable"] and r["pages_expected"] and not r.get("whole_document")]
    if not scored:
        return {"questions": 0, "k": k, "hit_rate": None, "recall": None, "mrr": None}
    hits, recall, reciprocal = 0, 0.0, 0.0
    for row in scored:
        expected, found = set(row["pages_expected"]), row["pages_found"][:k]
        rank = first_hit_rank(expected, found)
        hits += rank is not None
        recall += len(expected & set(found)) / len(expected)
        reciprocal += 1 / rank if rank else 0.0
    n = len(scored)
    return {"questions": n, "k": k, "hit_rate": hits / n, "recall": recall / n, "mrr": reciprocal / n}
