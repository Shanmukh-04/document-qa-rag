"""Phase 2 tests: embeddings, token limits and FAISS search.

These load the real embedding model (downloaded on first use).
"""

import unittest

import numpy as np
from langchain_core.documents import Document

from rag.chunking import split_documents
from rag.embeddings import Embedder
from rag.vector_store import VectorStore


def setUpModule():
    global embedder
    embedder = Embedder(device="cpu")


def chunk(text, page):
    return Document(page_content=text, metadata={"source": "a.pdf", "page": page})


class EmbeddingTests(unittest.TestCase):
    def test_shape_type_and_unit_length(self):
        vectors = embedder.embed(["one", "two words"])
        self.assertEqual(embedder.dimension, 384)
        self.assertEqual(vectors.shape, (2, 384))
        self.assertEqual(vectors.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)

    def test_dense_text_is_split_to_fit_the_model(self):
        text = "2023 4,512.77 18.4% 9,001.02 -3.1% " * 100
        page = Document(page_content=text, metadata={"file_hash": "x", "page": 1})
        chunks = split_documents(
            [page], count_tokens=embedder.count_tokens, max_tokens=embedder.max_tokens
        )
        counts = [embedder.count_tokens(c.page_content) for c in chunks]
        self.assertLessEqual(max(counts), embedder.max_tokens)
        ids = [c.metadata["chunk_id"] for c in chunks]
        self.assertEqual(len(ids), len(set(ids)))


class VectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = VectorStore(embedder)
        self.store.add([
            chunk("Employees receive twenty days of paid annual leave.", 1),
            chunk("The server room must be kept below 24 degrees Celsius.", 2),
            chunk("Our cafeteria serves vegetarian lunches on Fridays.", 3),
        ])

    def test_finds_by_meaning_and_keeps_metadata(self):
        best = self.store.search("How much vacation do staff get?", k=1)[0]
        self.assertEqual((best.document.metadata["source"], best.document.metadata["page"]), ("a.pdf", 1))

    def test_results_are_ordered_and_limited_to_store_size(self):
        scores = [r.score for r in self.store.search("lunch", k=10)]
        self.assertEqual(len(scores), 3)
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_adding_twice_keeps_rows_aligned(self):
        self.store.add([chunk("The warranty on laptops lasts three years.", 4)])
        best = self.store.search("laptop guarantee period", k=1)[0]
        self.assertEqual(best.document.metadata["page"], 4)

    def test_empty_store_returns_nothing(self):
        self.assertEqual(VectorStore(embedder).search("anything"), [])

    def test_rejects_blank_question_and_bad_k(self):
        for query, k in (("  ", 1), ("ok", 0)):
            with self.assertRaises(ValueError):
                self.store.search(query, k)


if __name__ == "__main__":
    unittest.main()
