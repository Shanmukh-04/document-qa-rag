"""Phase 3 tests: pipeline logic, with a stand-in for the language model.

Answer quality with the real model is measured by evaluation/answer_eval.py.
"""

import tempfile
import unittest
from pathlib import Path

from rag.embeddings import Embedder
from rag.pipeline import NOT_FOUND, RAGPipeline
from tests.pdf_factory import make_pdf


class FakeLLM:
    def __init__(self, reply="Twenty days."):
        self.reply = reply
        self.calls = []

    def generate(self, messages):
        self.calls.append(messages)
        return self.reply


def setUpModule():
    global embedder, folder, handbook, other
    embedder = Embedder(device="cpu")
    folder = tempfile.TemporaryDirectory()
    handbook = make_pdf(Path(folder.name) / "handbook.pdf", [
        "Employees receive twenty days of paid annual leave.",
        "The server room must be kept below 24 degrees Celsius.",
    ])
    other = make_pdf(Path(folder.name) / "other.pdf", ["The cafeteria opens at noon."])


def tearDownModule():
    folder.cleanup()


class PipelineTests(unittest.TestCase):
    def pipeline(self, reply="Twenty days."):
        self.llm = FakeLLM(reply)
        pipeline = RAGPipeline(embedder, self.llm)
        self.assertEqual(pipeline.load_pdfs([handbook]), [])
        return pipeline

    def test_answer_has_sources_and_prompt_has_context(self):
        answer = self.pipeline().ask("How much annual leave is there?")
        self.assertTrue(answer.found)
        self.assertEqual(answer.pages[0], ("handbook.pdf", 1))
        prompt = self.llm.calls[0][1]["content"]
        self.assertIn("[handbook.pdf, page 1]", prompt)
        self.assertIn("twenty days", prompt)

    def test_unrelated_question_does_not_reach_the_model(self):
        answer = self.pipeline().ask("Who won the 2018 football world cup?")
        self.assertEqual((answer.text, answer.sources), (NOT_FOUND, []))
        self.assertEqual(self.llm.calls, [])

    def test_model_refusal_shows_no_sources(self):
        answer = self.pipeline("I could not find this information.").ask("annual leave?")
        self.assertEqual((answer.text, answer.found), (NOT_FOUND, False))

    def test_new_upload_replaces_old_documents(self):
        pipeline = self.pipeline()
        pipeline.load_pdfs([other])
        self.assertEqual(pipeline.chunk_count, 1)
        self.assertEqual(pipeline.ask("When does the cafeteria open?").pages, [("other.pdf", 1)])

    def test_requires_documents_and_a_question(self):
        with self.assertRaisesRegex(ValueError, "Upload"):
            RAGPipeline(embedder, FakeLLM()).ask("anything")
        with self.assertRaisesRegex(ValueError, "empty"):
            self.pipeline().ask("  ")


if __name__ == "__main__":
    unittest.main()
