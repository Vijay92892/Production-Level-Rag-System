"""Add documents to the database.

    python ingest.py ../docs/langchain_demo.pdf     add or update files (or whole folders)
    python ingest.py --list                         show what is stored
    python ingest.py --delete langchain_demo.pdf    remove one document
    python ingest.py --reset ../docs                delete everything, then add these files
"""

import argparse
import sys
from pathlib import Path

from rag.config import ConfigError, load_settings
from rag.db import Store
from rag.documents import SUPPORTED, fingerprint, make_chunks
from rag.pipeline import RagPipeline


def find_files(paths: list[Path]) -> list[Path]:
    files = []
    for path in paths:
        if path.is_dir():
            files += sorted(f for f in path.rglob("*") if f.suffix.lower() in SUPPORTED)
        elif path.is_file():
            files.append(path)
        else:
            raise ValueError(f"Not found: {path}")
    names = [f.name for f in files]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f"File names must be unique: {', '.join(repeated)}")
    return files


def ingest_file(path: Path, pipeline: RagPipeline) -> str:
    settings, store = pipeline.settings, pipeline.store
    mark = fingerprint(path, settings.chunk_size, settings.chunk_overlap)
    if store.fingerprint(path.name) == mark:
        return "unchanged, skipped"
    chunks = make_chunks(path, settings.chunk_size, settings.chunk_overlap)
    vectors = pipeline.embeddings.embed_documents([c.content for c in chunks])
    store.replace_document(path.name, mark, chunks, vectors, settings.embedding_model)
    return f"saved {len(chunks)} chunks"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--delete", metavar="NAME")
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    if not (args.paths or args.list or args.delete):
        parser.error("give at least one file, or use --list or --delete")
    if args.reset and not args.paths:
        parser.error("--reset needs the files to add afterwards")

    try:
        settings = load_settings()
        files = find_files(args.paths)  # check the paths before touching the database
        store = Store(settings.database_url)
    except (ConfigError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1

    failed = False
    try:
        store.create_schema()
        if args.delete:
            print("deleted" if store.delete_document(args.delete) else "no document with that name")
        if args.reset:
            store.delete_all_documents()
        if files:
            store.check_embedding_model(settings.embedding_model)
            pipeline = RagPipeline(settings, store)
            for path in files:
                try:
                    print(f"{path.name}: {ingest_file(path, pipeline)}")
                except Exception as error:  # keep going with the other files
                    failed = True
                    print(f"{path.name}: FAILED, {error}", file=sys.stderr)
        if args.list:
            for name, count in store.list_documents():
                print(f"{name}: {count} chunks")
    except ConfigError as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        store.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
