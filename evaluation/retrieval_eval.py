"""Measure retrieval on a small synthetic corpus.

Run:  python -m evaluation.retrieval_eval
"""

import tempfile
from pathlib import Path

from rag.embeddings import Embedder
from rag.ingest import ingest_pdfs
from rag.vector_store import VectorStore
from tests.pdf_factory import make_pdf

CORPUS = {
    "handbook.pdf": [
        "Annual leave\nFull-time employees receive 20 days of paid annual leave each year.\n"
        "Up to 5 unused days may be carried into the next year.",
        "Remote work\nStaff may work from home up to three days per week with their\n"
        "manager's approval. Core hours are 10:00 to 16:00.",
        "Expenses\nClaims must be submitted within 30 days with receipts.\n"
        "Meals during travel are reimbursed up to 40 dollars per day.",
        "Security\nPasswords must be at least 14 characters long. Report a lost\n"
        "laptop to the IT desk within one hour.",
    ],
    "product.pdf": [
        "Battery\nThe X200 sensor runs for 18 months on two AA cells when it\n"
        "sends one reading every ten minutes.",
        "Installation\nMount the sensor at least 1.5 metres above the floor and\n"
        "away from direct sunlight.",
        "Warranty\nThe device is covered for two years against manufacturing\n"
        "defects. Water damage is not covered.",
        "Connectivity\nReadings are sent over LoRaWAN to a gateway with a range\n"
        "of about 2 kilometres in open land.",
    ],
}

# (question, expected file, expected page)
ANSWERABLE = [
    ("How many vacation days do I get?", "handbook.pdf", 1),
    ("Can unused holiday be moved to next year?", "handbook.pdf", 1),
    ("Am I allowed to work from home?", "handbook.pdf", 2),
    ("What is the deadline for claiming costs?", "handbook.pdf", 3),
    ("What is the daily food allowance on business trips?", "handbook.pdf", 3),
    ("What should I do if my computer is stolen?", "handbook.pdf", 4),
    ("How long does the sensor battery last?", "product.pdf", 1),
    ("Where should the device be installed?", "product.pdf", 2),
    ("Is it covered if it gets wet?", "product.pdf", 3),
    ("How far away can the gateway be?", "product.pdf", 4),
]

# Questions the corpus cannot answer, from unrelated to deceptively close.
UNANSWERABLE = [
    "Who won the 2018 football world cup?",
    "How do I bake a chocolate cake?",
    "What is the capital of Australia?",
    "How much does the X200 sensor cost?",
    "How many days of sick leave do employees get?",
    "What is the company's pension contribution?",
]


def main() -> None:
    embedder = Embedder()
    with tempfile.TemporaryDirectory() as folder:
        paths = [make_pdf(Path(folder) / name, pages) for name, pages in CORPUS.items()]
        chunks, errors = ingest_pdfs(paths, embedder)
    assert not errors, errors
    store = VectorStore(embedder)
    store.add(chunks)

    hits_at_1 = hits_at_k = 0
    print("Answerable questions (top score, rank of the correct page)")
    for question, source, page in ANSWERABLE:
        results = store.search(question)
        found = [(r.document.metadata["source"], r.document.metadata["page"]) for r in results]
        rank = found.index((source, page)) + 1 if (source, page) in found else None
        hits_at_1 += rank == 1
        hits_at_k += rank is not None
        print(f"  {results[0].score:.3f}  rank={rank}  {question}")

    print("Unanswerable questions (top score)")
    for question in UNANSWERABLE:
        print(f"  {store.search(question)[0].score:.3f}  {question}")

    total = len(ANSWERABLE)
    print(f"\n{len(chunks)} chunks | hit@1 {hits_at_1}/{total} | hit@{len(results)} {hits_at_k}/{total}")


if __name__ == "__main__":
    main()
