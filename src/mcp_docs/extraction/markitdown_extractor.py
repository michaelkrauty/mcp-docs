"""Thin singleton wrapper around MarkItDown for unified document conversion."""

from __future__ import annotations

import functools
import re
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from markitdown import MarkItDown


@functools.lru_cache(maxsize=1)
def _get_md() -> MarkItDown:
    # Slow to import, and most commands extract nothing.
    from markitdown import MarkItDown

    return MarkItDown(enable_plugins=False)


def extract_text_markitdown(path: Path) -> str:
    """Convert a document to markdown text using MarkItDown."""
    result = _get_md().convert(path)
    return result.markdown or ""


def extract_pdf_text_markitdown(file: BinaryIO) -> tuple[str, list[str]]:
    """The text that extract_text_markitdown has for a PDF, without detecting its type.

    MarkItDown loads a model for that, which costs more than converting a short PDF.
    The pages come second, if MarkItDown keeps them apart. It does not if it finds tables.
    """
    from markitdown import StreamInfo
    from markitdown.converters import PdfConverter

    text = PdfConverter().convert(file, StreamInfo(extension=".pdf")).markdown or ""
    *pages, _ = text.split("\f")
    # MarkItDown cleans up the whitespace of every conversion like this.
    text = "\n".join(line.rstrip() for line in re.split(r"\r?\n", text))
    return re.sub(r"\n{3,}", "\n\n", text), pages
