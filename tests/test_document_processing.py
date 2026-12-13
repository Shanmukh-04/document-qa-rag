"""Phase 1 tests: extraction, cleaning, chunking and metadata."""

import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document

from rag.chunking import split_documents
from rag.ingest import ingest_pdfs
from rag.pdf_loader import PDFProcessingError, load_pdf
from rag.preprocessing import clean_text
from tests.pdf_factory import make_pdf


class CleanTextTests(unittest.TestCase):
    def test_collapses_spaces_and_blank_lines(self):
        self.assertEqual(clean_text("  a \t b  \r\n\n\n\n c "), "a b\n\nc")

    def test_rejoins_hyphenated_word(self):
        self.assertEqual(clean_text("retrie-\nval"), "retrieval")

    def test_removes_control_characters_and_surrogates(self):
        self.assertEqual(clean_text("a\x00b\x07c\ud800"), "abc")

    def test_expands_ligatures(self):
        self.assertEqual(clean_text("ﬁle"), "file")


class PDFTestCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)


class LoadPDFTests(PDFTestCase):
    def test_page_numbers_survive_blank_pages(self):
        path = make_pdf(self.folder / "a.pdf", ["First page", "", "Third page"])
        pages = load_pdf(path)
        self.assertEqual([p.metadata["page"] for p in pages], [1, 3])
        self.assertEqual(pages[1].page_content, "Third page")
        self.assertEqual(pages[0].metadata["source"], "a.pdf")

    def assert_rejected(self, path, message):
        with self.assertRaisesRegex(PDFProcessingError, message):
            load_pdf(path)

    def test_rejects_zero_byte_file(self):
        path = self.folder / "empty.pdf"
        path.touch()
        self.assert_rejected(path, "empty")

    def test_rejects_corrupt_file(self):
        path = self.folder / "bad.pdf"
        path.write_bytes(b"this is not a pdf")
        self.assert_rejected(path, "could not open")

    def test_rejects_wrong_extension(self):
        self.assert_rejected(self.folder / "notes.txt", "not a .pdf")

    def test_rejects_missing_file(self):
        self.assert_rejected(self.folder / "missing.pdf", "file not found")

    def test_rejects_pdf_without_text(self):
        self.assert_rejected(make_pdf(self.folder / "scan.pdf", [""]), "no extractable text")

    def test_rejects_password_protected_pdf(self):
        path = make_pdf(self.folder / "locked.pdf", ["secret"], password="pw")
        self.assert_rejected(path, "password")


class ChunkingTests(unittest.TestCase):
    def setUp(self):
        text = " ".join(f"word{i}" for i in range(200))
        metadata = {"source": "a.pdf", "file_hash": "abc"}
        self.pages = [
            Document(page_content=text, metadata={**metadata, "page": n}) for n in (1, 2)
        ]
        self.chunks = split_documents(self.pages, chunk_size=200, chunk_overlap=50)

    def test_respects_chunk_size(self):
        self.assertGreater(len(self.chunks), 2)
        self.assertTrue(all(len(c.page_content) <= 200 for c in self.chunks))

    def test_neighbouring_chunks_overlap(self):
        first, second = self.chunks[0].page_content, self.chunks[1].page_content
        self.assertIn(second.split()[0], first.split())

    def test_no_words_are_lost(self):
        for page in self.pages:
            words = set()
            for chunk in self.chunks:
                if chunk.metadata["page"] == page.metadata["page"]:
                    words.update(chunk.page_content.split())
            self.assertEqual(words, set(page.page_content.split()))

    def test_metadata_kept_and_ids_unique(self):
        ids = [c.metadata["chunk_id"] for c in self.chunks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(c.metadata["source"] == "a.pdf" for c in self.chunks))
        self.assertEqual({c.metadata["page"] for c in self.chunks}, {1, 2})


class IngestTests(PDFTestCase):
    def test_multiple_files_with_one_bad_file(self):
        a = make_pdf(self.folder / "a.pdf", ["Alpha"])
        b = make_pdf(self.folder / "b.pdf", ["Beta"])
        bad = self.folder / "bad.pdf"
        bad.touch()
        chunks, errors = ingest_pdfs([a, bad, b])
        self.assertEqual([c.metadata["source"] for c in chunks], ["a.pdf", "b.pdf"])
        self.assertEqual(len(errors), 1)

    def test_duplicate_upload_is_skipped(self):
        a = make_pdf(self.folder / "a.pdf", ["Alpha"])
        chunks, errors = ingest_pdfs([a, a])
        self.assertEqual((len(chunks), errors), (1, []))


if __name__ == "__main__":
    unittest.main()
