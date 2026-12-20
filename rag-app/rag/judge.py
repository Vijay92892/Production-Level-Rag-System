"""An AI judge that checks whether each claim in an answer is supported by the sources."""

import json
import re

from langchain_core.prompts import ChatPromptTemplate

JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You check answers written by a document assistant. You get numbered sources and an answer.\n"
            "Split the answer into its claims, ignoring formatting. For each claim decide:\n"
            '- "kind": "fact" for something the answer presents as true about the documents, or '
            '"opinion" for the answer\'s own assessment, comparison, recommendation or conclusion '
            '(for example "the strongest project is X" or "this suggests she is a good fit").\n'
            '- "supported": for a fact, true if the sources state it or directly imply it. Statements '
            "about what the sources do or don't contain count as supported when they are true of the "
            "sources. For an opinion, true if the facts in the sources reasonably back it up, false if "
            "it goes beyond them or contradicts them.\n"
            '- "citation_ok": true if the source numbers cited for that claim support it, false if they '
            "don't, null if the claim has no citation.\n"
            "Reply with JSON only, no other text:\n"
            '{{"claims": [{{"claim": "...", "kind": "fact", "supported": true, "citation_ok": true}}]}}',
        ),
        ("human", "<sources>\n{sources}\n</sources>\n\n<answer>\n{answer}\n</answer>"),
    ]
)


MAX_CLAIMS = 50  # far more than any answer here has; more means the judge went off the rails


def parse_verdict(text: str) -> list[dict]:
    """Read the judge's JSON, even with reasoning text or code fences around it.

    Anything that doesn't match the expected shape exactly raises ValueError, so the caller
    can hand the check to another judge instead of showing a wrong verdict."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON in judge reply")
    data = json.loads(text[start : end + 1])  # JSONDecodeError is a ValueError
    if not isinstance(data, dict) or not isinstance(data.get("claims"), list):
        raise ValueError("reply has no list of claims")
    if len(data["claims"]) > MAX_CLAIMS:
        raise ValueError("too many claims")
    cleaned = []
    for claim in data["claims"]:
        if not isinstance(claim, dict):
            raise ValueError("claim is not an object")
        words = claim.get("claim")
        if not isinstance(words, str) or not words.strip():
            raise ValueError("claim has no text")
        # A missing citation_ok means the same as null: the claim has no citation.
        if not isinstance(claim.get("supported"), bool) or claim.get("citation_ok") not in (True, False, None):
            raise ValueError("claim has wrong field types")
        kind = claim.get("kind", "fact")  # older judges and replies leave it out
        if kind not in ("fact", "opinion"):
            raise ValueError("claim has an unknown kind")
        cleaned.append({
            "claim": words.strip(), "kind": kind,
            "supported": claim["supported"], "citation_ok": claim.get("citation_ok"),
        })
    return cleaned

