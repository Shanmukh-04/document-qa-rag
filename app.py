"""Gradio web app:  python app.py"""

import logging
from functools import partial
from pathlib import Path

import gradio as gr

from rag.config import LLM_MODEL, MAX_FILE_SIZE
from rag.embeddings import Embedder
from rag.llm import LocalLLM
from rag.pipeline import Answer, RAGPipeline

logger = logging.getLogger(__name__)

TITLE = "Document Q&A"
NO_DOCUMENTS = "No files added."
NO_PASSAGES = "Nothing to show yet."

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.emerald,
    neutral_hue=gr.themes.colors.stone,
    radius_size=gr.themes.sizes.radius_sm,
    # Fonts already on the computer, so the page fetches nothing from outside.
    font=["Segoe UI", "system-ui", "sans-serif"],
    font_mono=["Consolas", "monospace"],
).set(
    button_primary_background_fill="#1f5c4d",
    button_primary_background_fill_hover="#174739",
    button_primary_background_fill_dark="#2b7a67",
    button_primary_background_fill_hover_dark="#338f79",
    button_primary_text_color="#ffffff",
    block_shadow="none",
)

CSS = """
.gradio-container { max-width: 1080px !important; margin: 0 auto !important; }
#topbar { border-bottom: 1px solid var(--border-color-primary); padding: 4px 0 12px; }
#topbar h1 { margin: 0; font-size: 1.15rem; font-weight: 600; }
#topbar p { margin: 2px 0 0; color: var(--body-text-color-subdued); font-size: .875rem; }
.section { margin: 0; font-size: .875rem; font-weight: 600; }
.note, .note p { color: var(--body-text-color-subdued); font-size: .8125rem; }
.html-container { padding: 0 !important; }
#status, #status * { border: 0 !important; box-shadow: none !important; background: transparent !important; }
#status textarea { padding: 0 !important; }
#chat { border: 1px solid var(--border-color-primary); }
#chat .message .md { white-space: pre-wrap; }
#chat .user-row .message { background: var(--neutral-100) !important; border-color: var(--border-color-primary) !important; }
.dark #chat .user-row .message { background: var(--neutral-800) !important; }
/* Answers read as page text; only the user's questions are boxed. */
#chat .bot-row .message { background: transparent; border: 0; box-shadow: none; padding-left: 0; }
"""


def _ready(is_ready: bool):
    """Updates that enable or disable the question box and button."""
    placeholder = "Ask a question" if is_ready else "Add a PDF first"
    return (
        gr.update(interactive=is_ready, placeholder=placeholder),
        gr.update(interactive=is_ready),
    )


def index_files(embedder, llm, paths, progress=gr.Progress()):
    """Index the uploaded files.

    Returns (pipeline, status, chat history, passages, question box, button).
    New files start a new chat, because earlier answers came from other ones.
    """
    def result(pipeline, status):
        return (pipeline, status, [], NO_PASSAGES, *_ready(pipeline is not None))

    if not paths:
        return result(None, NO_DOCUMENTS)
    progress(0.2, desc="Reading and indexing")
    pipeline = RAGPipeline(embedder, llm)
    try:
        errors = pipeline.load_pdfs(paths)
    except Exception:
        logger.exception("Indexing failed")
        return result(None, "Could not process the files. See the terminal for details.")
    lines = [f"Skipped: {error}" for error in errors]
    if not pipeline.chunk_count:
        return result(None, "\n".join([*lines, "No text could be indexed."]))
    lines.append(f"Ready. {pipeline.chunk_count} passages indexed.")
    return result(pipeline, "\n".join(lines))


def format_answer(answer: Answer) -> str:
    """The answer followed by the pages that were given to the model."""
    if not answer.found:
        return answer.text
    files: dict[str, list[int]] = {}
    for source, page in answer.pages:
        files.setdefault(Path(source).name, []).append(page)
    cited = "; ".join(
        f"{name}, {'page' if len(pages) == 1 else 'pages'} "
        f"{', '.join(map(str, sorted(pages)))}"
        for name, pages in files.items()
    )
    label = "Source" if len(answer.pages) == 1 else "Sources"
    return f"{answer.text}\n\n{label}: {cited}"


def format_passages(answer: Answer) -> str:
    if not answer.sources:
        return "No passage supported an answer."
    return "\n\n".join(
        f"{r.document.metadata['source']}, page {r.document.metadata['page']} "
        f"(similarity {r.score:.2f})\n{r.document.page_content}"
        for r in answer.sources
    )


def answer_question(pipeline, question, history):
    """Yield (chat history, passages, question box) while answering."""
    if pipeline is None:
        raise gr.Error("Add a PDF and wait until it says Ready.")
    question = question.strip()
    if not question:
        raise gr.Error("Type a question first.")
    history = [*history, {"role": "user", "content": question}]
    # Show the question immediately; generating the answer takes seconds.
    yield history, gr.update(), ""
    try:
        answer = pipeline.ask(question)
    except Exception as error:
        logger.exception("Answering failed")
        raise gr.Error("Could not generate an answer. See the terminal for details.") from error
    reply = {"role": "assistant", "content": format_answer(answer)}
    yield [*history, reply], format_passages(answer), ""


def build_app(embedder: Embedder, llm: LocalLLM) -> gr.Blocks:
    """Create the interface. The models are shared; documents are per browser tab."""
    with gr.Blocks(
        title=TITLE, analytics_enabled=False,
        # Delete uploaded files from Gradio's temporary folder after an hour.
        delete_cache=(3600, 3600),
    ) as app:
        gr.HTML(
            f"<h1>{TITLE.replace('&', '&amp;')}</h1>"
            "<p>Ask questions about your PDF files and see which pages were used.</p>",
            elem_id="topbar",
        )
        pipeline = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1, min_width=260):
                gr.HTML("<h2 class='section'>Files</h2>")
                files = gr.File(
                    show_label=False, file_count="multiple", file_types=[".pdf"], height=160
                )
                status = gr.Textbox(
                    value=NO_DOCUMENTS, show_label=False, container=False, lines=2,
                    interactive=False, elem_id="status",
                )
                gr.Markdown(
                    f"Up to {MAX_FILE_SIZE.upper().replace('MB', ' MB')} per file. "
                    "Scanned pages can't be read.\n\n"
                    f"Runs on this computer using {LLM_MODEL.split('/')[-1]}.",
                    elem_classes="note",
                )
            with gr.Column(scale=3, min_width=420):
                # Markdown and HTML rendering stay off: answers quote PDF text,
                # which must not be able to add links or remote images.
                chat = gr.Chatbot(
                    elem_id="chat", show_label=False, height=440, render_markdown=False,
                    buttons=[], placeholder="Answers will appear here.",
                )
                with gr.Row(equal_height=True):
                    question = gr.Textbox(
                        show_label=False, placeholder="Add a PDF first", interactive=False,
                        container=False, scale=6,
                    )
                    ask = gr.Button(
                        "Ask", variant="primary", interactive=False, scale=1, min_width=90
                    )
                with gr.Accordion("Source text", open=False):
                    passages = gr.Textbox(
                        value=NO_PASSAGES, show_label=False, container=False, lines=6,
                        max_lines=18, interactive=False,
                    )
                gr.Markdown(
                    "Answers can be wrong. Check important ones against the source text.",
                    elem_classes="note",
                )

        files.change(
            partial(index_files, embedder, llm),
            files,
            [pipeline, status, chat, passages, question, ask],
            api_name="index_files",
        )
        gr.on(
            [ask.click, question.submit],
            answer_question,
            [pipeline, question, chat],
            [chat, passages, question],
            api_name="answer_question",
        )
    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # Request logs from the download and web libraries bury the app's messages.
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    print("Loading models...")
    build_app(Embedder(), LocalLLM()).launch(
        max_file_size=MAX_FILE_SIZE,
        theme=THEME,
        css=CSS,
        footer_links=[],
    )


if __name__ == "__main__":
    main()
