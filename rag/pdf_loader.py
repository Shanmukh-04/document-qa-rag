"""PDF text extraction: one LangChain Document per page that has text."""

import hashlib
import io
import logging
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

from rag.preprocessing import clean_text

logger = logging.getLogger(__name__)


class PDFProcessingError(Exception):
    """A PDF cannot be used; the message is safe to show to the user."""


def load_pdf(path: str | Path) -> list[Document]:
    """Extract and clean the text of every page of a PDF.

    Each Document carries ``source`` (filename), ``page`` (1-based position in
    the file, which may differ from the number printed on the page) and
    ``file_hash`` (identifies the file's content).

    Raises:
        PDFProcessingError: if the file is missing, empty, not a readable PDF,
            password protected, or contains no extractable text.
    """
    path = Path(path)
    name = path.name
    if path.suffix.lower() != ".pdf":
        raise PDFProcessingError(f"{name}: not a .pdf file.")
    try:
        data = path.read_bytes()
    except FileNotFoundError as error:
        raise PDFProcessingError(f"{name}: file not found. Check the path.") from error
    except OSError as error:
        raise PDFProcessingError(f"{name}: file could not be read.") from error
    if not data:
        raise PDFProcessingError(f"{name}: file is empty (0 bytes).")

    # pypdf raises many different exception types on damaged input.
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PDFProcessingError(f"{name}: PDF is password protected.")
        page_count = len(reader.pages)
    except PDFProcessingError:
        raise
    except Exception as error:
        raise PDFProcessingError(
            f"{name}: could not open the PDF (damaged or unsupported)."
        ) from error

    file_hash = hashlib.sha256(data).hexdigest()[:12]
    documents = []
    for number in range(1, page_count + 1):
        try:
            text = clean_text(reader.pages[number - 1].extract_text() or "")
        except Exception:
            logger.warning("%s: page %d failed to extract", name, number, exc_info=True)
            continue
        if not text:
            logger.info("%s: page %d has no text", name, number)
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={"source": name, "page": number, "file_hash": file_hash},
            )
        )

    if not documents:
        raise PDFProcessingError(
            f"{name}: no extractable text. It may be a scanned PDF, which needs OCR."
        )
    logger.info("%s: text extracted from %d of %d pages", name, len(documents), page_count)
    return documents
