"""Measure answers from the real language model, including refusals.

Run:  python -m evaluation.answer_eval [--model NAME]

An answer passes if it contains the expected words; a question the documents
cannot answer passes only if the pipeline refuses. HELD_OUT questions were
written before any prompt tuning and must not be used to tune it.
"""

import argparse
import tempfile
import time
from pathlib import Path

from evaluation.retrieval_eval import CORPUS
from rag.config import LLM_MODEL
from rag.embeddings import Embedder
from rag.llm import LocalLLM
from rag.pipeline import RAGPipeline
from tests.pdf_factory import make_pdf

# (question, words the answer must contain; None means it must refuse)
DEVELOPMENT = [
    ("How many vacation days do I get?", "20"),
    ("Am I allowed to work from home?", "three days"),
    ("What is the deadline for claiming costs?", "30 days"),
    ("How long does the sensor battery last?", "18 months"),
    ("Is it covered if it gets wet?", "not covered"),
    ("Who won the 2018 football world cup?", None),
    ("How much does the X200 sensor cost?", None),
    ("How many days of sick leave do employees get?", None),
]
HELD_OUT = [
    ("What is the minimum password length?", "14"),
    ("How quickly must a lost laptop be reported?", "hour"),
    ("How high should the sensor be mounted?", "1.5"),
    ("What is the range to the gateway?", "2 kilomet"),
    ("What are the core hours?", "10:00"),
    ("How many unused leave days can be carried over?", "5"),
    ("What is the capital of Australia?", None),
    ("What colour is the X200 sensor?", None),
    ("What is the hotel allowance per night?", None),
    ("What is the company's pension contribution?", None),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=LLM_MODEL)
    model = parser.parse_args().model

    start = time.perf_counter()
    pipeline = RAGPipeline(Embedder(), LocalLLM(model))
    print(f"{model}: loaded in {time.perf_counter() - start:.0f} s")
    with tempfile.TemporaryDirectory() as folder:
        paths = [make_pdf(Path(folder) / name, pages) for name, pages in CORPUS.items()]
        assert not pipeline.load_pdfs(paths)

    for title, cases in (("Development", DEVELOPMENT), ("Held out", HELD_OUT)):
        passed = 0
        print(title)
        for question, expected in cases:
            start = time.perf_counter()
            answer = pipeline.ask(question)
            ok = (not answer.found if expected is None
                  else answer.found and expected in answer.text.lower())
            passed += ok
            print(f"  {'PASS' if ok else 'FAIL'} {time.perf_counter() - start:5.1f} s  "
                  f"{question} -> {ascii(answer.text)}", flush=True)
        print(f"  {passed}/{len(cases)} passed")


if __name__ == "__main__":
    main()
