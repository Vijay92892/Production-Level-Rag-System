import dataclasses
from concurrent.futures import ThreadPoolExecutor

import pytest
from langchain_core.language_models import FakeListChatModel

from ingest import find_files, ingest_file
from rag.config import ConfigError
from rag.db import Chunk
from rag.documents import clean_text, make_chunks
from rag.pipeline import NO_ANSWER, ModelRouter, NoModelLeft, RagPipeline, cited_sources


@pytest.fixture
def products(tmp_path):
    path = tmp_path / "products.txt"
    path.write_text(
        "Product SKU-7742X is our flagship router with gigabit speeds.\n\n"
        + "The office is open from nine to five on weekdays. " * 4
        + "\n\nError code E_CONN_REFUSED means the server rejected the connection.",
        encoding="utf-8",
    )
    return path


def test_clean_text_repairs_what_postgres_rejects():
    assert clean_text("a\ud83e b\x00c\n\n\n\nd  \n") == "a bc\n\nd"
    assert clean_text("😀 ok") == "\U0001f600 ok"


def test_clean_text_fixes_pdf_bullets():
    assert clean_text(chr(0xF0B7) + " item") == chr(0x2022) + " item"


def test_empty_file_is_rejected(tmp_path):
    (tmp_path / "empty.txt").write_text("  ")
    with pytest.raises(ValueError, match="no text found"):
        make_chunks(tmp_path / "empty.txt", 200, 20)


def test_duplicate_file_names_are_rejected(tmp_path):
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "same.txt").write_text("text")
    with pytest.raises(ValueError, match="same.txt"):
        find_files([tmp_path])


def test_ingest_skips_unchanged_and_replaces_changed(pipeline, products):
    assert ingest_file(products, pipeline).startswith("saved")
    assert ingest_file(products, pipeline) == "unchanged, skipped"

    products.write_text("Only this sentence is left.", encoding="utf-8")
    assert ingest_file(products, pipeline) == "saved 1 chunks"
    assert pipeline.store.list_documents() == [("products.txt", 1)]


def test_failed_save_keeps_the_old_version(pipeline, products):
    ingest_file(products, pipeline)
    before = pipeline.store.list_documents()
    with pytest.raises(ValueError):
        pipeline.store.replace_document(
            "products.txt", "new", [Chunk("products.txt", 1, "x")], [], "fake-embedding"
        )
    assert pipeline.store.list_documents() == before


@pytest.mark.parametrize(
    ("question", "expected"),
    [("SKU-7742X specifications", "SKU-7742X"), ("what is e_conn_refused?", "E_CONN_REFUSED")],
)
def test_search_finds_exact_codes_in_any_case(pipeline, products, question, expected):
    ingest_file(products, pipeline)
    assert expected in pipeline.retrieve(question)[0].content


@pytest.mark.parametrize("question", ["???", "the", "a & b | !c", "'; DROP TABLE rag_chunks; --"])
def test_search_survives_odd_questions(pipeline, products, question):
    ingest_file(products, pipeline)
    assert pipeline.retrieve(question)


def test_mixing_embedding_models_is_refused(pipeline, products):
    ingest_file(products, pipeline)
    pipeline.store.check_embedding_model("fake-embedding")
    with pytest.raises(ConfigError, match="--reset"):
        pipeline.store.check_embedding_model("another-model")


def test_daily_limit_holds_when_many_people_ask_at_once(store):
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: store.use_daily_question(5), range(20)))
    assert results.count(True) == 5
    assert store.use_daily_question(0) is False


def test_answer_and_sources(pipeline, products):
    ingest_file(products, pipeline)
    answer, chunks = pipeline.answer("router speed")
    assert answer == "The router is fast [1]."
    assert cited_sources(answer, chunks) == [(1, chunks[0])]
    assert cited_sources("made up [9] and [0]", chunks) == []


def test_no_documents_means_no_llm_call(pipeline):
    assert pipeline.answer("anything") == (NO_ANSWER, [])


def test_documents_containing_braces_do_not_break_the_prompt(pipeline, tmp_path):
    path = tmp_path / "code.txt"
    path.write_text('print(f"{value}") and {"key": 1}')
    ingest_file(path, pipeline)
    assert pipeline.answer("print value")[0]


def test_follow_up_is_rewritten_only_with_history(settings, store):
    from langchain_core.language_models import FakeListChatModel

    llm = FakeListChatModel(responses=["How do I install LangChain?"])
    short = dataclasses.replace(settings, max_question_chars=15)
    pipeline = RagPipeline(settings, store, embeddings=object(), llm=llm)
    assert pipeline.standalone_question("How do I install it?", []) == "How do I install it?"
    history = [("What is LangChain?", "A framework.")]
    assert pipeline.standalone_question("How do I install it?", history) == "How do I install LangChain?"
    limited = RagPipeline(short, store, embeddings=object(), llm=llm)
    assert len(limited.standalone_question("it?", history)) == 15
    # A question that stands on its own skips the extra AI call.
    assert pipeline.standalone_question("What is a vector store in LangChain?", history) == (
        "What is a vector store in LangChain?"
    )


def test_router_moves_on_and_remembers_a_stuck_model():
    from langchain_core.language_models import FakeListChatModel
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnableLambda

    from rag.pipeline import ModelRouter

    calls = []

    def stuck(_):
        calls.append("main")
        raise TimeoutError("no reply")

    router = ModelRouter(
        [("main", RunnableLambda(stuck)), ("backup", FakeListChatModel(responses=["Fine [1]."]))]
    )
    prompt = ChatPromptTemplate.from_messages([("human", "{q}")])

    used = {}
    assert "".join(router.stream(prompt, {"q": "x"}, used)) == "Fine [1]."
    assert used["model"] == "backup" and calls == ["main"]

    # The stuck model now waits at the back, so the next question doesn't wait for it.
    assert router.invoke(prompt, {"q": "x"}) == "Fine [1]."
    assert calls == ["main"]

    # After the rest period it gets another chance.
    router.failed_at["main"] -= router.cooldown + 1
    router.invoke(prompt, {"q": "x"})
    assert calls == ["main", "main"]


def test_router_treats_an_empty_answer_as_a_failure():
    from langchain_core.language_models import FakeListChatModel
    from langchain_core.prompts import ChatPromptTemplate

    from rag.pipeline import ModelRouter

    router = ModelRouter(
        [("main", FakeListChatModel(responses=["   "])), ("backup", FakeListChatModel(responses=["Hi."]))]
    )
    used = {}
    assert "".join(router.stream(ChatPromptTemplate.from_messages([("human", "q")]), {}, used)) == "Hi."
    assert used["model"] == "backup"


def test_search_falls_back_to_keywords_when_embeddings_are_down(pipeline, products, monkeypatch):
    ingest_file(products, pipeline)
    calls = []

    def down(_self, _text):
        calls.append(1)
        raise RuntimeError("DEGRADED function cannot be invoked")

    monkeypatch.setattr(type(pipeline.embeddings), "embed_query", down)
    for _ in range(2):
        used = {}
        assert "SKU-7742X" in pipeline.retrieve("SKU-7742X specifications", used=used)[0].content
        assert used["keyword_only"]
    assert len(calls) == 1  # the broken service is skipped for a while, not asked every time


@pytest.mark.parametrize(
    ("message", "kind"),
    [
        ("hii", "greeting"), ("Hello!", "greeting"), ("how are you doing", "greeting"),
        ("Hi, how are you?", "greeting"), ("What's up", "greeting"), ("ok thanks", "thanks"),
        ("Thank you so much!", "thanks"), ("bye", "bye"),
        ("How do I load a PDF?", None), ("hi, what is RAG?", None), ("Where does she work?", None),
        ("thanks, and what about FAISS?", None), ("???", None), ("", None),
    ],
)
def test_small_talk_is_recognised_but_questions_are_not(message, kind):
    from rag.pipeline import small_talk

    assert small_talk(message) == kind


# --- shared embedding health ---


def test_an_upload_failure_makes_questions_skip_embeddings_too(pipeline, monkeypatch):
    calls = []

    def down(*_):
        calls.append(1)
        raise RuntimeError("DEGRADED function cannot be invoked")

    monkeypatch.setattr(type(pipeline.embeddings), "embed_documents", down)
    monkeypatch.setattr(type(pipeline.embeddings), "embed_query", down)
    chunks = [Chunk("cv.pdf", 1, "Python and Go")]
    assert pipeline.embed_chunks(chunks) is None
    assert pipeline.embed_chunks(chunks) is None  # a second upload doesn't wait for the service
    assert pipeline.embed_question("What languages?") is None
    assert len(calls) == 1


def test_embeddings_are_tried_again_after_the_cooldown(pipeline, monkeypatch):
    original = type(pipeline.embeddings).embed_query
    monkeypatch.setattr(type(pipeline.embeddings), "embed_query", lambda *_: 1 / 0)
    assert pipeline.embed_question("hello there") is None
    monkeypatch.setattr(type(pipeline.embeddings), "embed_query", original)
    assert pipeline.embed_question("hello there") is None  # still resting
    pipeline.embedding_health.failed_at -= pipeline.embedding_health.cooldown
    assert pipeline.embed_question("hello there") is not None
    assert pipeline.embedding_health.failed_at is None  # recovered


# --- independent judge ---


def judges(*names):
    from tests.conftest import JUDGE_REPLY

    return ModelRouter([(name, FakeListChatModel(responses=[JUDGE_REPLY])) for name in names])


@pytest.mark.parametrize(
    ("answered_by", "expected_judge"),
    [("x/inkling-2-mini", "y/qwen"), ("n/nemotron", "x/inkling-2-mini"), (None, "x/inkling-2-mini")],
)
def test_the_judge_is_never_the_model_that_answered(pipeline, answered_by, expected_judge):
    pipeline.judge_router = judges("x/inkling-2-mini", "y/qwen")
    used = {}
    claims = pipeline.check_answer("The router is fast [1].", [Chunk("a.txt", 1, "fast")], used, answered_by)
    assert claims and used["model"] == expected_judge


def test_no_check_when_the_only_judge_wrote_the_answer(pipeline):
    pipeline.judge_router = judges("x/inkling-2-mini")
    with pytest.raises(NoModelLeft):
        pipeline.check_answer("The router is fast [1].", [Chunk("a.txt", 1, "fast")], {}, "x/inkling-2-mini")


# --- models that break partway through an answer ---


def broken(text="Half of an answer that never ends"):
    return FakeListChatModel(responses=[text], error_on_chunk_number=6)


def ask_router(router, used):
    from langchain_core.prompts import ChatPromptTemplate

    return list(router.stream(ChatPromptTemplate.from_messages([("human", "q")]), {}, used))


def test_a_model_that_breaks_partway_is_replaced_by_a_full_backup_answer():
    from rag.pipeline import RESTART, join_stream

    router = ModelRouter([("a", broken()), ("b", FakeListChatModel(responses=["Complete answer [1]."]))])
    used = {}
    pieces = ask_router(router, used)
    assert RESTART in pieces and "".join(p for p in pieces if p is not RESTART).startswith("Half o")
    assert join_stream(pieces) == "Complete answer [1]."
    assert used == {"model": "b", "restarts": 1}
    assert [name for name, _ in router.order()] == ["b", "a"]  # the broken model rests


def test_each_broken_backup_is_replaced_by_the_next():
    from rag.pipeline import join_stream

    router = ModelRouter([("a", broken()), ("b", broken()), ("c", FakeListChatModel(responses=["Done."]))])
    used = {}
    assert join_stream(ask_router(router, used)) == "Done."
    assert used == {"model": "c", "restarts": 2}


def test_when_every_model_breaks_the_error_is_raised():
    from langchain_core.language_models.fake_chat_models import FakeListChatModelError

    router = ModelRouter([("a", broken()), ("b", broken())])
    with pytest.raises(FakeListChatModelError):
        ask_router(router, {})


def test_the_judge_also_survives_a_judge_that_breaks_partway(pipeline):
    from tests.conftest import JUDGE_REPLY

    pipeline.judge_router = ModelRouter(
        [("j1", broken(JUDGE_REPLY)), ("j2", FakeListChatModel(responses=[JUDGE_REPLY]))]
    )
    used = {}
    assert pipeline.check_answer("The router is fast [1].", [Chunk("a.txt", 1, "fast")], used)
    assert used["model"] == "j2"


# --- judges whose reply is broken ---


def test_a_judge_with_broken_json_hands_the_check_to_the_next_judge(pipeline):
    from tests.conftest import JUDGE_REPLY

    failures = []
    pipeline.judge_router = ModelRouter([
        ("j1", FakeListChatModel(responses=["Sure! The claims look fine."])),
        ("j2", FakeListChatModel(responses=[JUDGE_REPLY])),
    ])
    pipeline.judge_router.on_failure = lambda name, error, partway: failures.append((name, type(error).__name__))
    used = {}
    claims = pipeline.check_answer("The router is fast [1].", [Chunk("a.txt", 1, "fast")], used)
    assert claims[0]["supported"] is True and used["model"] == "j2"
    assert failures == [("j1", "ValueError")]
    assert [name for name, _ in pipeline.judge_router.order()] == ["j2", "j1"]  # j1 rests


def test_when_every_judge_replies_badly_the_check_fails_with_a_value_error(pipeline):
    pipeline.judge_router = ModelRouter([
        ("j1", FakeListChatModel(responses=["not json"])),
        ("j2", FakeListChatModel(responses=['{"claims": "x"}'])),
    ])
    with pytest.raises(ValueError):  # shown as "Couldn't check", not as "no independent judge"
        pipeline.check_answer("The router is fast [1].", [Chunk("a.txt", 1, "fast")], {}, "other-model")


def test_questions_get_a_shorter_embedding_timeout_than_uploads(settings, store):
    import dataclasses

    pipeline = RagPipeline(dataclasses.replace(settings, model_timeout=15, embedding_timeout=5), store)
    assert pipeline.query_embeddings._client.timeout == 5
    assert pipeline.embeddings._client.timeout == 15
