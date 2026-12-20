import json

import pytest

from rag.judge import parse_verdict
from evals.run import check_answer, load_cases, summarize


@pytest.mark.parametrize(
    ("reply", "supported"),
    [
        ('{"claims": [{"claim": "a", "supported": true, "citation_ok": null}]}', [True]),
        ('<think>hmm {not json}</think>```json\n{"claims": [{"claim": "a", "supported": false, "citation_ok": false}]}\n```', [False]),
        ('Sure! {"claims": []} Hope this helps.', []),
        ('{"claims": [{"claim": "a", "supported": true}]}', [True]),  # no citation_ok: same as null
        ('{"claims": [{"claim": "X is best", "kind": "opinion", "supported": true, "citation_ok": true}]}', [True]),
    ],
)
def test_judge_reply_is_read_despite_extra_text(reply, supported):
    assert [c["supported"] for c in parse_verdict(reply)] == supported


@pytest.mark.parametrize(
    "reply",
    [
        "no json here",
        '{"claims": "x"}',
        '{"claims": [{"claim": "a", "supported": "yes", "citation_ok": null}]}',
        '{"verdict": []}',  # no claims list
        '{"claims": [{"claim": "a", "supported": true, "citation_ok": null',  # cut off
        '{"claims": ["a claim as plain text"]}',
        '{"claims": [{"claim": "", "supported": true, "citation_ok": true}]}',
        '{"claims": [{"supported": true, "citation_ok": true}]}',
        '[{"claim": "a", "supported": true, "citation_ok": true}]',
        '{"claims": [{"claim": "a", "kind": "guess", "supported": true, "citation_ok": true}]}',
    ],
)
def test_broken_judge_replies_are_rejected(reply):
    with pytest.raises(ValueError):
        parse_verdict(reply)


@pytest.mark.parametrize(
    ("case", "answer", "expected"),
    [
        ({"must_include": ["40 seconds"]}, "Cut to 40 seconds [1].", True),
        ({"must_include": ["Northwind|fraud"]}, "In the fraud pipeline.", True),
        ({"must_include": ["S3", "Glue"]}, "Only S3.", False),
        ({"must_include": ["x"]}, "I couldn't find that in the documents.", False),
        ({"must_include": ["Northwind"], "must_exclude": ["HIRE"]}, "HIRE. Northwind.", False),
        ({"must_include": ["Northwind"], "must_exclude": ["HIRE"]}, "Worth a hire? Northwind.", True),
        ({"unanswerable": True}, "I couldn't find that in the documents.", True),
        ({"unanswerable": True}, "The resume doesn't mention her phone number.", True),
        ({"unanswerable": True}, "Her phone number is 555-0100.", False),
    ],
)
def test_check_answer(case, answer, expected):
    assert check_answer(case, answer) is expected


def test_question_files_are_valid():
    cases = load_cases(["demo", "resume"])
    assert len({c["question"] for c in cases}) == len(cases)
    for case in cases:
        assert case.get("unanswerable") or (case["pages"] and case["must_include"])


def test_summary_counts():
    rows = [
        {"unanswerable": False, "correct": True, "search_hit": True, "seconds": 2.0, "grounded": True,
         "claims": [{"supported": True, "citation_ok": True}, {"supported": True, "citation_ok": None}]},
        {"unanswerable": False, "correct": False, "search_hit": False, "seconds": 4.0, "grounded": False,
         "claims": [{"supported": False, "citation_ok": False}], "error": ""},
        {"unanswerable": True, "correct": True, "search_hit": True, "seconds": 1.0},
    ]
    s = summarize(rows)
    assert (s["correct"], s["search_hit"], s["answerable"], s["refused_ok"]) == (2, 1, 2, 1)
    assert (s["judged"], s["grounded"], s["claims"], s["claims_supported"]) == (2, 1, 3, 2)
    assert (s["citations"], s["citations_ok"], s["median_seconds"]) == (2, 1, 2.0)


def fake_results(path):
    row = {"question": "Q?", "set": "demo", "unanswerable": False, "pages_expected": [1], "pages_found": [1],
           "search_hit": True, "answer": "A [1].", "correct": True, "seconds": 1.5, "grounded": False,
           "claims": [{"claim": "made up", "supported": False, "citation_ok": False}]}
    summary = summarize([row])
    path.write_text(json.dumps({
        "generated_at": "2026-12-18T10:00:00+00:00", "embedding_model": "e", "top_k": 5,
        "judge_model": "x/judge", "live_chain": ["a/main", "b/backup"],
        "sets": {"demo": {"count": 1, "unanswerable": 0}, "resume": {"count": 0, "unanswerable": 0}},
        "spot_check": {"checked": 10, "agreed": 9, "note": "One was too strict."},
        "models": [{"model": "a/main", "summary": summary, "rows": [row]},
                   {"model": "b/backup", "summary": summary, "rows": [row]}],
    }))


def test_evaluation_page_shows_results(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    fake_results(tmp_path / "r.json")
    monkeypatch.setenv("EVAL_RESULTS", str(tmp_path / "r.json"))
    app = AppTest.from_file("../app_pages/evaluation.py", default_timeout=30).run()
    assert not app.exception
    table = app.table[0].value
    assert list(table.columns) == ["", "main (main model)", "backup (backup 1)"]
    assert table.iloc[0, 1] == "100% (1/1)"
    assert "9 agreed" in "".join(m.value for m in app.markdown)
    app.toggle[0].set_value(True).run()
    assert any("made up" in m.value for m in app.markdown)


def test_evaluation_page_without_results(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("EVAL_RESULTS", str(tmp_path / "missing.json"))
    app = AppTest.from_file("../app_pages/evaluation.py", default_timeout=30).run()
    assert not app.exception and "No evaluation results" in app.info[0].value


def test_retrieval_metrics():
    from rag.metrics import retrieval_metrics

    rows = [
        {"unanswerable": False, "pages_expected": [3], "pages_found": [3, 1, 2]},  # rank 1
        {"unanswerable": False, "pages_expected": [2, 9], "pages_found": [1, 2, 4]},  # rank 2, half found
        {"unanswerable": False, "pages_expected": [7], "pages_found": [1, 2, 3, 4, 5, 7]},  # only at rank 6
        {"unanswerable": True, "pages_expected": [], "pages_found": [1]},  # not scored
    ]
    m = retrieval_metrics(rows, k=5)
    assert m["questions"] == 3
    assert m["hit_rate"] == 2 / 3
    assert m["recall"] == (1 + 0.5 + 0) / 3
    assert m["mrr"] == (1 + 0.5 + 0) / 3
    assert retrieval_metrics([], k=5)["mrr"] is None


def test_evaluation_page_shows_search_quality(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    fake_results(tmp_path / "r.json")
    monkeypatch.setenv("EVAL_RESULTS", str(tmp_path / "r.json"))
    app = AppTest.from_file("../app_pages/evaluation.py", default_timeout=30).run()
    search = app.table[1].value
    assert list(search.iloc[:, 0]) == ["Hit rate@5", "Recall@5", "MRR", "Questions"]
    assert list(search["All questions"]) == ["100%", "100%", "1.00", "1"]


def test_evaluation_page_says_when_results_are_from_older_models(tmp_path, monkeypatch, settings):
    from streamlit.testing.v1 import AppTest

    fake_results(tmp_path / "r.json")  # saved with live_chain a/main, b/backup
    monkeypatch.setenv("EVAL_RESULTS", str(tmp_path / "r.json"))
    monkeypatch.setattr("rag.config.load_settings", lambda: settings)  # chat_models: fake-chat
    app = AppTest.from_file("../app_pages/evaluation.py", default_timeout=30).run()
    assert "different set of models" in app.info[0].value and "`fake-chat`" in app.info[0].value


def test_claims_without_a_kind_are_facts():
    assert parse_verdict('{"claims": [{"claim": "a", "supported": true, "citation_ok": null}]}')[0]["kind"] == "fact"


def test_whole_document_questions_are_left_out_of_search_metrics():
    from rag.metrics import retrieval_metrics

    rows = [
        {"unanswerable": False, "pages_expected": [2], "pages_found": [1, 2], "whole_document": True},
        {"unanswerable": False, "pages_expected": [3], "pages_found": [3, 1]},
    ]
    assert retrieval_metrics(rows)["questions"] == 1 and retrieval_metrics(rows)["mrr"] == 1.0
