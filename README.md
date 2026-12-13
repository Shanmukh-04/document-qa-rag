# Document Q&A

Ask questions about your PDF files and see which pages the answer came from.
Everything runs on your own computer with free, open-source models: no API keys,
and your documents are not sent to an outside service.

![The app answering questions about a sample handbook](docs/screenshots/app-chat.png)

## What it does

- Reads one or more PDFs and keeps the file name and page number of every passage.
- Finds the passages closest in meaning to your question.
- Writes an answer from those passages only, and says so when it cannot find one.
- Shows the source pages and the text the answer was based on.

It is a retrieval-augmented generation (RAG) application. Answers can still be
wrong, so check anything important against the source text.

## Setup

Tested on Windows 11 with Python 3.14.7, CPU only. You need about 3 GB of disk
space for the libraries and models, and about 4 GB of free RAM.

```powershell
git clone https://github.com/Shanmukh-04/document-qa-rag.git
cd document-qa-rag
python -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python app.py
```

On Linux or macOS use `venv/bin/python`. Open <http://127.0.0.1:7860>. The first
start downloads the two models from Hugging Face.

## Using it

1. Drop PDF files into the **Files** box. The text must be selectable; scanned
   pages cannot be read.
2. Wait for the status to say `Ready`.
3. Ask a question and press Enter.
4. Open **Source text** to check the passages.

Each question is answered on its own. A follow-up such as "and the year after?"
needs to be written out in full.

The same pipeline works from the command line:

```powershell
venv\Scripts\python -m rag.ask path\to\file.pdf
venv\Scripts\python -m rag.ingest path\to\file.pdf -q "your question"   # retrieval only
```

## Architecture

```mermaid
flowchart LR
    UI["app.py<br>Gradio interface"] --> P["pipeline.py<br>RAGPipeline"]
    P --> I["ingest.py"]
    I --> L["pdf_loader.py<br>PyPDF"]
    L --> C["preprocessing.py<br>cleaning"]
    I --> K["chunking.py<br>text splitter"]
    P --> V["vector_store.py<br>FAISS"]
    V --> E["embeddings.py<br>all-MiniLM-L6-v2"]
    P --> M["llm.py<br>Qwen2.5 Instruct"]
```

## RAG workflow

```mermaid
flowchart TD
    subgraph Indexing["When files are added"]
        A[PDF files] --> B[Extract and clean text, page by page]
        B --> C[Split into overlapping chunks]
        C --> D[Embed each chunk]
        D --> F[(FAISS index)]
    end
    subgraph Asking["When a question is asked"]
        Q[Question] --> R[Embed the question]
        R --> S[Take the 4 closest chunks]
        S --> T{Any score 0.15 or higher?}
        T -- No --> N[Say the information was not found]
        T -- Yes --> U[Prompt: rules, passages, question]
        U --> W[Language model]
        W --> X{Model found an answer?}
        X -- No --> N
        X -- Yes --> Y[Answer with source pages]
    end
    F --> S
```

## Design choices

| Choice | Reason |
|---|---|
| Chunks of 800 characters with 150 overlap | Prose fits well inside the embedding model's 256-token limit |
| Dense chunks split again by token count | Tables and code reached 760 tokens, and the excess was silently ignored |
| One page per chunk at most | The page reference is always exact |
| Exact FAISS search (inner product on unit vectors) | Cosine similarity, fast enough for thousands of chunks |
| Two checks for missing answers | A score cutoff rejects unrelated questions; the prompt handles related ones |
| Plain-text display | Text quoted from a PDF cannot add links or images to the page |

Settings are in [`rag/config.py`](rag/config.py).

## Choosing the model

| Model | Answer test | Time per answer | Notes |
|---|---|---|---|
| `Qwen2.5-0.5B-Instruct` (default) | 14 of 18 | 5 to 16 s | Faster, makes more mistakes |
| `Qwen2.5-1.5B-Instruct` | 18 of 18 | 13 to 34 s | Needs about 6 GB of free RAM |

Times are from a Ryzen 5 7520U without a GPU. To switch, change `LLM_MODEL` in
`rag/config.py`. The test uses short sample documents; see
[testing](docs/TESTING.md) for what it does and does not show.

## Tests

```powershell
venv\Scripts\python -m unittest discover -s tests -t .
venv\Scripts\python -m evaluation.retrieval_eval
venv\Scripts\python -m evaluation.answer_eval
```

Test cases and results are in [docs/TESTING.md](docs/TESTING.md).

## Project layout

```text
app.py            Web interface
rag/              PDF loading, chunking, embeddings, search, model, pipeline
tests/            Automated tests
evaluation/       Retrieval and answer quality measurements
notebook/         Walkthrough for Jupyter or Google Colab
docs/             Testing notes and screenshots
```

## Limitations

- No OCR, so scanned PDFs are rejected.
- Tables are read as plain text, and the model can take a value from the wrong column.
- A sentence that runs over a page break is split in two.
- Page numbers count from the start of the file, not the number printed on the page.
- AES-encrypted PDFs are reported as unreadable.
- Documents are held in memory and lost when the tab is closed.

## Possible improvements

- OCR for scanned pages.
- Table-aware extraction.
- Follow-up questions that use the chat history.
- Combined keyword and vector search for names, codes and numbers.
- A re-ranking step before passages reach the model.
- A saved index so large collections are not processed again.
- Streaming answers as they are generated.
