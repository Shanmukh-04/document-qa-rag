"""Phase 4 tests: the web app's event handlers, with a stand-in model."""

import tempfile
import unittest
from pathlib import Path

import gradio as gr

import app
from rag.embeddings import Embedder
from rag.pipeline import NOT_FOUND
from tests.pdf_factory import make_pdf
from tests.test_pipeline import FakeLLM


def setUpModule():
    global embedder, folder, good, empty
    embedder = Embedder(device="cpu")
    folder = tempfile.TemporaryDirectory()
    good = make_pdf(Path(folder.name) / "leave.pdf", ["Employees get twenty days of annual leave."])
    empty = Path(folder.name) / "empty.pdf"
    empty.touch()


def tearDownModule():
    folder.cleanup()


def index(paths):
    return app.index_files(embedder, FakeLLM(), paths, progress=lambda *a, **k: None)


class AppHandlerTests(unittest.TestCase):
    def test_bad_file_is_reported_and_good_file_enables_asking(self):
        pipeline, status, history, _, box, button = index([good, empty])
        self.assertIsNotNone(pipeline)
        self.assertIn("Skipped: empty.pdf", status)
        self.assertIn("Ready", status)
        self.assertEqual(history, [])
        self.assertTrue(box["interactive"] and button["interactive"])

    def test_no_usable_file_keeps_asking_disabled(self):
        for paths in ([empty], None):
            pipeline, _, _, _, box, button = index(paths)
            self.assertIsNone(pipeline)
            self.assertFalse(box["interactive"] or button["interactive"])

    def test_history_grows_with_answers_and_page_references(self):
        pipeline = index([good])[0]
        history = []
        for _ in range(2):
            steps = list(app.answer_question(pipeline, "How much annual leave?", history))
            self.assertEqual(steps[0][0][-1]["role"], "user")
            history, passages, box = steps[-1]
        self.assertEqual([m["role"] for m in history], ["user", "assistant"] * 2)
        self.assertIn("leave.pdf, page 1", history[-1]["content"])
        self.assertIn("similarity", passages)
        self.assertEqual(box, "")

    def test_unrelated_question_lists_no_pages(self):
        pipeline = index([good])[0]
        history, passages, _ = list(
            app.answer_question(pipeline, "Who won the 2018 football world cup?", [])
        )[-1]
        self.assertEqual(history[-1]["content"], NOT_FOUND)
        self.assertIn("No passage", passages)

    def test_rejects_missing_documents_and_blank_question(self):
        with self.assertRaises(gr.Error):
            next(app.answer_question(None, "hi", []))
        with self.assertRaises(gr.Error):
            next(app.answer_question(index([good])[0], "  ", []))


if __name__ == "__main__":
    unittest.main()
