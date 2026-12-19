"""A visitor's own PDF, kept in memory for their visit only. Nothing is saved to the database."""

import io
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from pypdf import PdfReader

from rag.config import Settings
from rag.db import Chunk
from rag.documents import clean_text, split_pages

RRF_K = 60  # same value as the SQL search in db.py


class UploadError(ValueError):
    """A problem with the file. The message is safe to show to the visitor."""


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


class MemoryStore:
    """Hybrid search over a few hundred chunks, using the same idea as the SQL version.

    Without embeddings (the embedding service was down), it searches by keywords only.
    """

    def __init__(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]] | None):
        if not chunks or (embeddings is not None and len(chunks) != len(embeddings)):
            raise ValueError("every chunk needs one embedding")
        self.chunks = list(chunks)
        self._vectors = (
            None if embeddings is None else self._normalize(np.asarray(embeddings, dtype=np.float32))
        )
        self._words = [_words(c.content) for c in self.chunks]

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)

    @property
    def keyword_only(self) -> bool:
        return self._vectors is None

    def search(self, question: str, embedding: Sequence[float] | None, top_k: int) -> list[Chunk]:

        # Rare words count more, so "the" barely matters and an exact code matters a lot.
        keyword = np.zeros(len(self.chunks))
        for word in _words(question):
            matches = [i for i, words in enumerate(self._words) if word in words]
            if matches:
                keyword[matches] += math.log(1 + len(self.chunks) / len(matches))

        scores = np.zeros(len(self.chunks))
        if self._vectors is not None and embedding is not None:
            meaning = self._vectors @ self._normalize(np.asarray(embedding, dtype=np.float32))
            for rank, i in enumerate(np.argsort(-meaning, kind="stable")[:20], start=1):
                scores[i] += 1 / (RRF_K + rank)
        for rank, i in enumerate(np.argsort(-keyword, kind="stable")[:20], start=1):
            if keyword[i] > 0:
                scores[i] += 1 / (RRF_K + rank)
        best = [int(i) for i in np.argsort(-scores, kind="stable")[:top_k] if scores[i] > 0]
        if self._vectors is None or embedding is None:
            # Keywords alone miss reworded questions. A visitor's PDF is small, so fill the
            # free places with the rest of it, in page order.
            best += [i for i in range(len(self.chunks)) if i not in best][: top_k - len(best)]
        return [replace(self.chunks[i], score=float(scores[i])) for i in best]


def read_upload(name: str, data: bytes, settings: Settings) -> list[Chunk]:
    """Check the file and split it. Limits protect the free server and the API quota."""
    if len(data) > settings.upload_max_mb * 1024 * 1024:
        raise UploadError(f"This file is too big. The limit is {settings.upload_max_mb} MB.")
    if not data[:1024].lstrip().startswith(b"%PDF"):
        raise UploadError("This doesn't look like a PDF file.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise UploadError("This PDF is password-protected. Please upload an unlocked copy.")
        count = len(reader.pages)
        if count > settings.upload_max_pages:
            raise UploadError(
                f"This PDF has {count} pages. The limit is {settings.upload_max_pages}."
            )
        pages = [clean_text(page.extract_text() or "") for page in reader.pages]
    except UploadError:
        raise
    except Exception as error:  # broken PDFs fail in many different ways
        logging.getLogger("rag_app").info("unreadable upload: %s", type(error).__name__)
        raise UploadError("This PDF couldn't be read. It may be damaged.") from error

    chunks = split_pages(name, pages, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise UploadError("No text found. Scanned pages and photos aren't supported.")
    if len(chunks) > settings.upload_max_chunks:
        raise UploadError("This PDF has too much text. Please try a shorter one.")
    return chunks


def build_store(chunks: Sequence[Chunk], embeddings) -> MemoryStore:
    """Embed the chunks. If the embedding service is down, the PDF is still usable by keywords."""
    try:
        vectors = embeddings.embed_documents([c.content for c in chunks])
    except Exception as error:
        logging.getLogger("rag_app").warning("embedding failed, keyword search only: %s", type(error).__name__)
        vectors = None
    return MemoryStore(chunks, vectors)
