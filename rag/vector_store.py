"""In-memory FAISS index over document chunks."""

from dataclasses import dataclass

import faiss
from langchain_core.documents import Document

from rag.config import TOP_K
from rag.embeddings import Embedder


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk and its cosine similarity to the query (-1 to 1)."""

    document: Document
    score: float


class VectorStore:
    """Exact nearest-neighbour search that keeps each chunk's text and metadata.

    FAISS stores only vectors. Row ``i`` of the index belongs to
    ``self._documents[i]``, which is how a match is mapped back to its page.
    """

    def __init__(self, embedder: Embedder):
        self._embedder = embedder
        # Inner product of unit vectors equals cosine similarity.
        self._index = faiss.IndexFlatIP(embedder.dimension)
        self._documents: list[Document] = []

    def __len__(self) -> int:
        return len(self._documents)

    def add(self, documents: list[Document]) -> None:
        """Embed and index the chunks."""
        if not documents:
            return
        self._index.add(self._embedder.embed([d.page_content for d in documents]))
        self._documents.extend(documents)

    def search(self, query: str, k: int = TOP_K) -> list[SearchResult]:
        """Return up to ``k`` chunks, most similar first.

        Similar does not mean relevant: an unrelated question still gets
        results, only with low scores.
        """
        if not query.strip():
            raise ValueError("The question is empty.")
        if k < 1:
            raise ValueError("k must be at least 1.")
        if not self._documents:
            return []
        scores, rows = self._index.search(
            self._embedder.embed([query]), min(k, len(self._documents))
        )
        return [
            SearchResult(self._documents[row], float(score))
            for score, row in zip(scores[0], rows[0])
        ]
