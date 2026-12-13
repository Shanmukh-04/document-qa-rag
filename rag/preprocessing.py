"""Cleaning of raw text extracted from PDF pages."""

import re
import unicodedata

# Control characters (except tab and newline) and unpaired surrogates, which
# broken PDF fonts can produce and which crash tokenizers.
_UNWANTED = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\ud800-\udfff]")
_HYPHENATED_BREAK = re.compile(r"(?<=[A-Za-z])-\n(?=[a-z])")
_SPACES = re.compile(r"[ \t]+")
_SPACES_AROUND_NEWLINE = re.compile(r" ?\n ?")
_BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalise one page of text while keeping line and paragraph breaks.

    Line breaks are kept because the text splitter uses them as split points.
    """
    # NFKC turns ligatures and non-breaking spaces into ordinary characters.
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _UNWANTED.sub("", text)
    text = _SPACES.sub(" ", text)
    text = _SPACES_AROUND_NEWLINE.sub("\n", text)
    # Rejoin words split across lines ("retrie-\nval"). A real compound broken
    # at its hyphen also loses the hyphen, which is the rarer case.
    text = _HYPHENATED_BREAK.sub("", text)
    return _BLANK_LINES.sub("\n\n", text).strip()
