"""An AI judge that checks whether each claim in an answer is supported by the sources."""

import json
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You check answers written by a document assistant. You get numbered sources and an answer.\n"
            "Split the answer into its factual claims, ignoring formatting. For each claim decide:\n"
            '- "supported": true if the sources state it or directly imply it. Statements about what '
            "the sources do or don't contain count as supported when they are true of the sources.\n"
            '- "citation_ok": true if the source numbers cited for that claim support it, false if they '
            "don't, null if the claim has no citation.\n"
            "Reply with JSON only, no other text:\n"
            '{{"claims": [{{"claim": "...", "supported": true, "citation_ok": true}}]}}',
        ),
        ("human", "<sources>\n{sources}\n</sources>\n\n<answer>\n{answer}\n</answer>"),
    ]
)


def parse_verdict(text: str) -> list[dict]:
    """Read the judge's JSON, even with reasoning text or code fences around it."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON in judge reply")
    claims = json.loads(text[start : end + 1])["claims"]
    if not isinstance(claims, list):
        raise ValueError("claims is not a list")
    cleaned = []
    for claim in claims:
        if not isinstance(claim.get("supported"), bool) or claim.get("citation_ok") not in (True, False, None):
            raise ValueError("claim has wrong field types")
        cleaned.append(
            {"claim": str(claim["claim"]), "supported": claim["supported"], "citation_ok": claim["citation_ok"]}
        )
    return cleaned


def make_judge(llm=None, ask=None):
    """A judge from one chat model, or from `ask`, a function that sends the prompt's inputs
    to a model and returns its reply (the app uses that to hand over between judge models)."""
    if ask is None:
        ask = (JUDGE_PROMPT | llm | StrOutputParser()).invoke

    def judge(sources: str, answer: str) -> list[dict]:
        try:
            return parse_verdict(ask({"sources": sources, "answer": answer}))
        except ValueError:  # one retry: judges sometimes break their JSON
            return parse_verdict(ask({"sources": sources, "answer": answer}))

    return judge
