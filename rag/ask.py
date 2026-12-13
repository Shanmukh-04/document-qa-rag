"""Ask questions about PDF files from the command line.

    python -m rag.ask file.pdf [more.pdf ...]
"""

import argparse
import sys

from rag.embeddings import Embedder
from rag.llm import LocalLLM
from rag.pipeline import RAGPipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag.ask")
    parser.add_argument("files", nargs="+", help="PDF files")
    files = parser.parse_args(argv).files

    print("Loading models...")
    pipeline = RAGPipeline(Embedder(), LocalLLM())
    for error in pipeline.load_pdfs(files):
        print("ERROR:", error)
    if not pipeline.chunk_count:
        return 1

    print("Ask a question, or press Enter to quit.")
    while question := input("\n> ").strip():
        answer = pipeline.ask(question)
        # Replace characters the Windows console cannot print.
        encoding = sys.stdout.encoding or "utf-8"
        print(answer.text.encode(encoding, "replace").decode(encoding))
        for source, page in answer.pages:
            print(f"  source: {source.encode(encoding, 'replace').decode(encoding)}, page {page}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
