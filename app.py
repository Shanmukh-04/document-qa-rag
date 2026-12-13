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

FAVICON = Path(__file__).parent / "assets" / "favicon.svg"

# Colours: navy for the header, one blue for actions, white panels on light grey.
THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_md,
    # Fonts already on the computer, so the page fetches nothing from outside.
    font=["Segoe UI", "system-ui", "sans-serif"],
    font_mono=["Consolas", "monospace"],
).set(
    body_background_fill="#f3f5f9",
    block_background_fill="#ffffff",
    block_border_color="#dbe2ee",
    block_shadow="none",
    border_color_primary="#dbe2ee",
    input_background_fill="#ffffff",
    input_border_color="#cbd5e6",
    input_border_color_focus="#2456d6",
    button_primary_background_fill="#2456d6",
    button_primary_background_fill_hover="#1c45ad",
    button_primary_border_color="#2456d6",
    button_primary_text_color="#ffffff",
)

# The palette is designed for a light page, so ignore a dark system setting.
LIGHT_MODE = "() => document.body.classList.remove('dark')"

# Replace the upload box's default wording.
TEXT = gr.I18n(en={
    "upload_text.drop_file": "Drop PDF files here",
    "upload_text.or": "or",
    "upload_text.click_to_upload": "Browse files",
})

CSS = """
.gradio-container { width: 100% !important; max-width: 1140px !important; margin: 0 auto !important; }
.html-container { padding: 0 !important; }

.masthead { display: flex; align-items: center; justify-content: space-between; gap: 16px;
  flex-wrap: wrap; background: #12233f; border-radius: 12px; padding: 18px 24px; }
.masthead h1 { margin: 0; color: #ffffff; font-size: 1.3rem; font-weight: 600; }
.masthead p { margin: 3px 0 0; color: #b9c7e2; font-size: .9rem; }
.masthead span { color: #dbe6ff; border: 1px solid #3a5082; border-radius: 6px;
  padding: 4px 10px; font-size: .8rem; }

.card { background: #ffffff; border: 1px solid #dbe2ee; border-radius: 12px;
  padding: 16px !important; box-shadow: 0 1px 3px rgba(18, 35, 63, .06); }
.section { margin: 0; color: #12233f; font-size: .95rem; font-weight: 600; }

#files { border: 1.5px dashed #a9bbdd; background: #f6f8fd; }
#files td.filename { white-space: normal; word-break: break-word; }
#files td.filename .stem { overflow: visible; }
#status textarea { background: #eef3fd !important; color: #1b3463; border: 0 !important;
  border-left: 3px solid #2456d6 !important; border-radius: 4px !important;
  box-shadow: none !important; padding: 8px 10px !important; }
.note, .note p { color: #5b6b86; font-size: .8125rem; }

#chat { background: #fbfcfe; border: 1px solid #dbe2ee; }
#chat .message .md { white-space: pre-wrap; }
#chat .user-row .message { background: #2456d6 !important; border-color: #2456d6 !important; }
#chat .user-row .message * { color: #ffffff !important; }
#chat .bot-row .message { background: transparent; border: 0; box-shadow: none; }
#chat .bot-row .flex-wrap > .message { background: #ffffff; border: 1px solid #dbe2ee; }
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
            "<div class='masthead'><div>"
            f"<h1>{TITLE.replace('&', '&amp;')}</h1>"
            "<p>Ask questions about your PDF files and see which pages were used.</p>"
            "</div><span>Files stay on this computer</span></div>"
        )
        pipeline = gr.State(None)
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=270, elem_classes="card"):
                gr.HTML("<h2 class='section'>Your files</h2>")
                files = gr.File(
                    show_label=False, file_count="multiple", file_types=[".pdf"], height=170,
                    elem_id="files",
                )
                status = gr.Textbox(
                    value=NO_DOCUMENTS, show_label=False, container=False, lines=2,
                    interactive=False, elem_id="status",
                )
                gr.Markdown(
                    f"Up to {MAX_FILE_SIZE.upper().replace('MB', ' MB')} per file. "
                    "Scanned pages can't be read.\n\n"
                    f"Model: {LLM_MODEL.split('/')[-1]}",
                    elem_classes="note",
                )
            with gr.Column(scale=3, min_width=420, elem_classes="card"):
                gr.HTML("<h2 class='section'>Questions and answers</h2>")
                # Markdown and HTML rendering stay off: answers quote PDF text,
                # which must not be able to add links or remote images.
                chat = gr.Chatbot(
                    elem_id="chat", show_label=False, height=430, render_markdown=False,
                    buttons=[],
                    placeholder="Add a PDF on the left, then ask a question about it.",
                )
                with gr.Row(equal_height=True):
                    question = gr.Textbox(
                        show_label=False, placeholder="Add a PDF first", interactive=False,
                        container=False, scale=6,
                    )
                    ask = gr.Button(
                        "Ask", variant="primary", interactive=False, scale=1, min_width=100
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
        js=LIGHT_MODE,
        i18n=TEXT,
        favicon_path=FAVICON,
        footer_links=[],
    )


if __name__ == "__main__":
    main()
