"""Turn files into clean chunks that remember their page number."""

import hashlib
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from rag.db import Chunk

SUPPORTED = {".pdf", ".txt", ".md"}


def clean_text(text: str) -> str:
    """Repair broken characters that PDFs often contain and Postgres refuses to store."""
    text = text.encode("utf-16", "surrogatepass").decode("utf-16", "ignore")
    text = text.replace("\x00", "").replace("�", "")
    # Word's bullet points come out of PDFs as private symbols that show up as empty boxes.
    text = re.sub(r"[\uf000-\uf0ff]", "\u2022", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def read_pages(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"{path.name}: unsupported type. Use one of {sorted(SUPPORTED)}.")
    if suffix == ".pdf":
        return [clean_text(page.extract_text() or "") for page in PdfReader(path).pages]
    return [clean_text(path.read_text(encoding="utf-8", errors="replace"))]


def split_pages(name: str, pages: list[str], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Split page by page, so every chunk can be cited with one exact page."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [
        Chunk(document=name, page=number, content=piece)
        for number, page in enumerate(pages, start=1)
        for piece in splitter.split_text(page)
    ]


def make_chunks(path: Path, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    chunks = split_pages(path.name, read_pages(path), chunk_size, chunk_overlap)
    if not chunks:
        raise ValueError(f"{path.name}: no text found. Scanned PDFs need OCR first.")
    return chunks


def fingerprint(path: Path, chunk_size: int, chunk_overlap: int) -> str:
    """Changes when the file or the chunk settings change, so we know when to re-embed."""
    digest = hashlib.sha256(path.read_bytes())
    digest.update(f"|{chunk_size}|{chunk_overlap}".encode())
    return digest.hexdigest()
