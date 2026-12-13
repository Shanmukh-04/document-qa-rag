"""Turn several PDF files into chunks.

Command line check (add -q "question" to test retrieval):

    python -m rag.ingest path/to/file.pdf [more.pdf ...] [-q "question"]
"""

import argparse
import logging
import sys
from collections.abc import Iterable
from pathlib import Path

from langchain_core.documents import Document

from rag.chunking import split_documents
from rag.embeddings import Embedder
from rag.pdf_loader import PDFProcessingError, load_pdf
from rag.vector_store import VectorStore


def ingest_pdfs(
    paths: Iterable[str | Path], embedder: Embedder | None = None
) -> tuple[list[Document], list[str]]:
    """Return ``(chunks, errors)``; one bad file does not stop the others.

    A file whose content was already seen is skipped, so uploading the same PDF
    twice cannot fill the search results with duplicates. Give the ``embedder``
    that will index the chunks so that none exceeds its token limit.
    """
    limits = {}
    if embedder:
        limits = {"count_tokens": embedder.count_tokens, "max_tokens": embedder.max_tokens}
    chunks: list[Document] = []
    errors: list[str] = []
    seen: set[str] = set()
    for path in paths:
        try:
            pages = load_pdf(path)
        except PDFProcessingError as error:
            errors.append(str(error))
            continue
        file_hash = pages[0].metadata["file_hash"]
        if file_hash not in seen:
            seen.add(file_hash)
            chunks.extend(split_documents(pages, **limits))
    return chunks, errors


def main(argv: list[str] | None = None) -> int:
    """Print the chunks from the given files, or the best matches for a question."""
    parser = argparse.ArgumentParser(prog="python -m rag.ingest")
    parser.add_argument("files", nargs="+", help="PDF files")
    parser.add_argument("-q", "--question", help="show the chunks retrieved for it")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    embedder = Embedder()
    chunks, errors = ingest_pdfs(args.files, embedder)
    for error in errors:
        print("ERROR:", error)
    print(f"{len(chunks)} chunks created")
    if not chunks:
        return 1

    # ascii() keeps printing safe on Windows consoles with limited encodings.
    if args.question:
        store = VectorStore(embedder)
        store.add(chunks)
        for result in store.search(args.question):
            meta = result.document.metadata
            print(f"{result.score:.3f}  {ascii(meta['source'])} page {meta['page']}  "
                  f"{ascii(result.document.page_content[:150])}")
    else:
        for chunk in chunks[:3]:
            print(chunk.metadata, ascii(chunk.page_content[:150]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
