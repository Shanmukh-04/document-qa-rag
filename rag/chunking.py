"""Splitting page documents into overlapping chunks."""

from collections.abc import Callable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import CHUNK_OVERLAP, CHUNK_SIZE


def _splitter(size: int, overlap: int, **options) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
        **options,
    )


def split_documents(
    pages: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    count_tokens: Callable[[str], int] | None = None,
    max_tokens: int | None = None,
) -> list[Document]:
    """Split pages into chunks and give each a unique ``chunk_id``.

    Pages are split one at a time, so a chunk never spans two pages and its
    page number is always exact.

    Pass ``count_tokens`` and ``max_tokens`` to also split any chunk that is
    too long for the embedding model. Tables and code use far more tokens per
    character than prose, and the model silently ignores the excess.
    """
    chunks = _splitter(chunk_size, chunk_overlap).split_documents(pages)
    if count_tokens and max_tokens:
        by_tokens = _splitter(max_tokens, max_tokens // 8, length_function=count_tokens)
        chunks = [
            part
            for chunk in chunks
            for part in (
                by_tokens.split_documents([chunk])
                if count_tokens(chunk.page_content) > max_tokens
                else [chunk]
            )
        ]

    counts: dict[tuple[str, int], int] = {}
    for chunk in chunks:
        key = (chunk.metadata["file_hash"], chunk.metadata["page"])
        counts[key] = counts.get(key, 0) + 1
        chunk.metadata["chunk_id"] = f"{key[0]}-p{key[1]}-c{counts[key]}"
    return chunks
