import dataclasses
import io

import pytest
from pypdf import PdfReader, PdfWriter

from rag.upload import MemoryStore, UploadError, read_upload


def make_pdf(*pages: str) -> bytes:
    """A tiny hand-written PDF, so tests need no extra PDF library."""
    objects = [b"<</Type/Catalog/Pages 2 0 R>>", b""]
    objects.append(b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>")
    kids = []
    for text in pages:
        stream = b"BT /F1 12 Tf 50 700 Td (" + text.encode() + b") Tj ET"
        objects.append(b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream))
        objects.append(
            b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents %d 0 R"
            b"/Resources<</Font<</F1 3 0 R>>>>>>" % len(objects)
        )
        kids.append(b"%d 0 R" % len(objects))
    objects[1] = b"<</Type/Pages/Count %d/Kids[%s]>>" % (len(kids), b" ".join(kids))
    out, offsets = io.BytesIO(), []
    out.write(b"%PDF-1.4\n")
    for number, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj%s endobj\n" % (number, body))
    start = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for offset in offsets:
        out.write(b"%010d 00000 n \n" % offset)
    out.write(b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, start))
    return out.getvalue()


def locked_pdf() -> bytes:
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf("secret"))))
    writer.encrypt("password", algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_upload_keeps_page_numbers_and_finds_exact_codes(pipeline, settings):
    pipeline.settings = dataclasses.replace(settings, whole_document_chunks=0)  # searched, not read whole
    data = make_pdf("The office opens at nine.", "Error E_42 means the disk is full.", "Goodbye.")
    chunks = read_upload("mine.pdf", data, settings)
    assert [c.page for c in chunks] == [1, 2, 3]
    found = pipeline.retrieve("what is e_42?", MemoryStore(chunks, pipeline.embed_chunks(chunks)))
    assert (found[0].document, found[0].page) == ("mine.pdf", 2)


def test_a_small_upload_is_read_whole_without_embeddings(pipeline, settings, monkeypatch):
    monkeypatch.setattr(type(pipeline.embeddings), "embed_query", lambda *_: 1 / 0)  # must not be called
    data = make_pdf("Projects: a RAG system.", "Projects: a QR scanner.", "Skills: Python.")
    chunks = read_upload("cv.pdf", data, settings)
    used = {}
    found = pipeline.retrieve("Which project is the best?", MemoryStore(chunks, None), used)
    assert [c.page for c in found] == [1, 2, 3]  # every page, in order, beyond top_k=3 if needed
    assert used == {"keyword_only": False, "whole_document": True}
    assert pipeline.embedding_health.available()


def test_big_uploads_and_shared_documents_are_still_searched(pipeline, settings):
    pipeline.settings = dataclasses.replace(settings, whole_document_chunks=2)
    chunks = read_upload("long.pdf", make_pdf("one", "two", "three"), settings)
    assert not pipeline.reads_whole(MemoryStore(chunks, None))
    assert not pipeline.reads_whole(pipeline.store)


def test_upload_is_not_saved_to_the_database(pipeline, settings):
    chunks = read_upload("mine.pdf", make_pdf("private text"), settings)
    store = MemoryStore(chunks, pipeline.embed_chunks(chunks))
    assert pipeline.retrieve("private", store)
    assert pipeline.store.list_documents() == [] and pipeline.retrieve("private") == []


@pytest.mark.parametrize(
    ("data", "limits", "message"),
    [
        (b"hello, not a pdf", {}, "doesn't look like a PDF"),
        (b"%PDF-1.4 broken", {}, "couldn't be read"),
        (b"", {}, "doesn't look like a PDF"),
        (make_pdf("x"), {"upload_max_mb": 0}, "too big"),
        (make_pdf("a", "b", "c"), {"upload_max_pages": 2}, "3 pages"),
        (make_pdf("a", "b", "c"), {"upload_max_chunks": 2}, "too much text"),
        (make_pdf(""), {}, "No text found"),
        (locked_pdf(), {}, "password-protected"),
    ],
)
def test_bad_files_get_a_clear_message(settings, data, limits, message):
    with pytest.raises(UploadError, match=message):
        read_upload("bad.pdf", data, dataclasses.replace(settings, **limits))


def test_memory_store_rejects_missing_embeddings():
    with pytest.raises(ValueError):
        MemoryStore([], [])


def test_keyword_only_upload_still_shows_the_model_the_whole_short_pdf(settings):
    chunks = read_upload("cv.pdf", make_pdf("Skills: Python and Go.", "Works at Lumen Payments."), settings)
    store = MemoryStore(chunks, None)
    found = store.search("What languages does she code in?", None, top_k=3)
    assert [c.page for c in found] == [1, 2]
    found = store.search("Where is Lumen?", None, top_k=1)
    assert [c.page for c in found] == [2]  # a keyword match still comes first
