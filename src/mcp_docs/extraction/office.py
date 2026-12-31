"""Text and metadata extraction for Office documents."""

import logging
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, suppress
from functools import partial
from pathlib import Path
from typing import Any
from zipfile import is_zipfile

from mcp_docs.extraction.markitdown_extractor import extract_text_markitdown
from mcp_docs.extraction.tables import render_table
from mcp_docs.extraction.text import extract_rtf
from mcp_docs.models import ExtractedContent, ExtractionError

logger = logging.getLogger(__name__)

# OLE2 Compound Document magic bytes: D0 CF 11 E0 A1 B1 1A E1
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0"


def _is_ole2(path: Path) -> bool:
    """Check if a file is OLE2/CDF format rather than OOXML (ZIP)."""
    try:
        with open(path, "rb") as f:
            return f.read(4) == _OLE2_MAGIC
    except OSError:
        return False


def _is_drm_protected(path: Path) -> bool:
    """
    Check if an OLE2 file contains DRM/IRM encryption markers.

    Microsoft IRM (Information Rights Management) uses a specific OLE2
    stream structure with "DRMEncrypted" markers. These files cannot be
    decrypted without the original DRM license server.

    Scans up to 512KB of the file to find DRM markers — OLE2 directory
    entries storing stream names can be beyond 64KB in large files.
    """
    try:
        marker = b"D\x00R\x00M\x00E\x00n\x00c\x00r\x00y\x00p\x00t\x00e\x00d"
        with open(path, "rb") as f:
            # Read in chunks to find marker without loading entire file.
            # OLE2 directory entries are typically within the first 512KB,
            # but we overlap reads to avoid missing markers split across chunks.
            chunk_size = 524288  # 512KB
            overlap = len(marker)
            prev_tail = b""
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    return False
                search_buf = prev_tail + chunk
                if marker in search_buf:
                    return True
                prev_tail = chunk[-overlap:]
    except OSError:
        return False


def _extract_ole2_as_markitdown(path: Path, ext: str) -> ExtractedContent:
    """
    Try to extract content from an OLE2 file using markitdown.

    OLE2 files with modern extensions (.docx/.pptx) are typically either
    encrypted Office documents or legacy binary format files with wrong
    extensions. markitdown may handle some of these via its own converters.

    Args:
        path: Path to the OLE2 file
        ext: Original extension for context in error messages

    Returns:
        ExtractedContent

    Raises:
        ExtractionError: If extraction fails
    """
    # Check for DRM first — these are unextractable without a license server
    if _is_drm_protected(path):
        raise ExtractionError(
            f"{path.name} is DRM-protected (Microsoft IRM). "
            "Cannot be decrypted without the original DRM license server. "
            "To extract, open on a machine with DRM access and re-save "
            "without IRM protection, or export to PDF."
        )

    # Try markitdown — it handles many OLE2 formats
    try:
        text = extract_text_markitdown(path)
        if text and text.strip():
            word_count = len(text.split())
            logger.info(
                f"Extracted {word_count} words from OLE2 file "
                f"via markitdown: {path.name}"
            )
            return ExtractedContent(
                text=text,
                title=None,
                page_count=None,
                word_count=word_count,
                metadata={"format_note": "OLE2/CDF format with modern extension"},
            )
    except Exception as e:
        logger.debug(f"markitdown failed on OLE2 file {path.name}: {e}")

    raise ExtractionError(
        f"{path.name} has a .{ext} extension but is in OLE2/CDF format "
        "(possibly encrypted or from a legacy system). "
        "Try converting with LibreOffice or decrypting first."
    )


def extract_docx(path: Path) -> ExtractedContent:
    """
    Extract text content from a DOCX file.

    Handles OLE2/CDF files with .docx extension (common in government/military
    environments) by falling back to markitdown.

    Args:
        path: Path to the DOCX file

    Returns:
        ExtractedContent with text, title, and word count

    Raises:
        ExtractionError: If extraction fails
    """
    if _is_ole2(path):
        return _extract_ole2_as_markitdown(path, "docx")

    from docx import Document as DocxDocument

    try:
        doc = DocxDocument(str(path))

        # Extract text via markitdown (preserves tables, headings, lists)
        text = "\n\n".join(filter(None, [extract_text_markitdown(path), *_margins(doc)]))

        # Get metadata from core properties
        title = None
        meta = {}
        core_props = doc.core_properties

        if core_props.title:
            title = core_props.title
        if core_props.author:
            meta["author"] = core_props.author
        if core_props.subject:
            meta["subject"] = core_props.subject
        if core_props.keywords:
            meta["keywords"] = core_props.keywords

        # Calculate word count
        word_count = len(text.split()) if text else 0

        return ExtractedContent(
            text=text,
            title=title,
            page_count=None,  # DOCX doesn't have fixed pages
            word_count=word_count,
            metadata=meta,
        )

    except Exception as e:
        raise ExtractionError(f"Failed to extract DOCX content: {e}") from e


def _margins(document: Any) -> list[str]:
    """The headers, footers and comments of a Word document, which MarkItDown leaves out."""
    from docx.oxml.ns import qn

    def lines(part: Any) -> Iterator[str]:
        """Its paragraphs, also those in tables, text boxes and content controls."""
        for paragraph in part._element.iter(qn("w:p")):
            runs = paragraph.iter(qn("w:r"))
            own = (run.text for run in runs if next(run.iterancestors(qn("w:p"))) is paragraph)
            yield "".join(own).strip()

    found: list[str] = []
    try:
        for section in document.sections:
            pages = [""]
            if section.different_first_page_header_footer:
                pages.append("first_page_")
            if document.settings.odd_and_even_pages_header_footer:
                pages.append("even_page_")
            for name in [page + place for place in ("header", "footer") for page in pages]:
                found += lines(getattr(section, name))
        for comment in document.comments:
            text = "\n".join(filter(None, lines(comment)))
            found.append(f"{comment.author}: {text}" if comment.author and text else text)
    except Exception as e:
        logger.warning(f"Cannot read all headers, footers and comments: {e}")
    return list(dict.fromkeys(filter(None, found)))


def extract_doc(path: Path) -> ExtractedContent:
    """
    Extract text content from a DOC file (legacy Word format).

    Detects if the file is actually RTF format (common mislabeling)
    and routes to the RTF extractor. Otherwise tries markitdown.

    Args:
        path: Path to the DOC file

    Returns:
        ExtractedContent

    Raises:
        ExtractionError: If extraction fails
    """
    # Check if this is actually an RTF file disguised as .doc
    # RTF files start with {\rtf
    try:
        with open(path, "rb") as f:
            magic = f.read(5)
        if magic.startswith(b"{\\rtf"):
            # RTF content — route to striprtf-based extractor
            return extract_rtf(path)
    except OSError:
        pass

    # Try markitdown for OLE2/binary DOC files
    try:
        text = extract_text_markitdown(path)
        if text and text.strip():
            word_count = len(text.split())
            return ExtractedContent(
                text=text,
                title=None,
                page_count=None,
                word_count=word_count,
                metadata={},
            )
    except Exception as e:
        logger.debug(f"markitdown failed on DOC file {path.name}: {e}")

    raise ExtractionError(
        f"Legacy DOC format not directly supported: {path.name}. "
        "Please convert to DOCX format."
    )


def extract_pptx(path: Path) -> ExtractedContent:
    """
    Extract text content from a PPTX file.

    Handles OLE2/CDF files with .pptx extension by falling back to markitdown.

    Args:
        path: Path to the PPTX file

    Returns:
        ExtractedContent with text, title, slide count, and word count

    Raises:
        ExtractionError: If extraction fails
    """
    if _is_ole2(path):
        return _extract_ole2_as_markitdown(path, "pptx")

    from pptx import Presentation

    try:
        prs = Presentation(str(path))

        # Extract text via markitdown (preserves slide structure)
        text = extract_text_markitdown(path)

        # Get metadata from core properties
        title = None
        meta = {}
        core_props = prs.core_properties

        if core_props.title:
            title = core_props.title
        if core_props.author:
            meta["author"] = core_props.author
        if core_props.subject:
            meta["subject"] = core_props.subject
        if core_props.keywords:
            meta["keywords"] = core_props.keywords

        # Calculate word count
        word_count = len(text.split()) if text else 0

        return ExtractedContent(
            text=text,
            title=title,
            page_count=len(prs.slides),  # Slide count as "pages"
            word_count=word_count,
            metadata=meta,
        )

    except Exception as e:
        raise ExtractionError(f"Failed to extract PPTX content: {e}") from e


def extract_ppt(path: Path) -> ExtractedContent:
    """
    Extract text content from a PPT file (legacy PowerPoint format).

    Tries markitdown first; falls back to an error since python-pptx
    doesn't handle legacy .ppt.

    Args:
        path: Path to the PPT file

    Returns:
        ExtractedContent

    Raises:
        ExtractionError: If extraction fails
    """
    try:
        text = extract_text_markitdown(path)
        word_count = len(text.split()) if text else 0
        return ExtractedContent(
            text=text,
            title=None,
            page_count=None,
            word_count=word_count,
            metadata={},
        )
    except Exception as e:
        raise ExtractionError(
            f"Failed to extract PPT content from {path.name}: {e}. "
            "If this is a legacy .ppt file, please convert to PPTX format."
        ) from e


def _render_sheets(
    path: Path, sheets: Iterable[tuple[str, Callable[[], Iterable[Iterable[str]]]]]
) -> tuple[str, int]:
    """Render each sheet by itself and count those that are too large to show in full."""
    texts = []
    profiles = 0
    for title, cells in sheets:

        def rows(cells: Callable[[], Iterable[Iterable[str]]] = cells) -> Iterator[list[str]]:
            for values in cells():
                row = list(values)
                while row and not row[-1]:  # Cells with only formatting are stored too.
                    row.pop()
                yield row

        text, profiled = render_table(path, rows, title)
        profiles += profiled
        texts.append(f"## {title}\n{text}".rstrip())
    return "\n\n".join(texts), profiles


def _xlsx_to_markdown(path: Path) -> tuple[str, int]:
    """Read stored cell values without inferring numbers or nulls from text."""
    from openpyxl import load_workbook

    def cells(sheet: Any) -> Iterator[Iterable[str]]:
        for values in sheet.values:
            yield ("" if value is None else str(value) for value in values)

    with closing(load_workbook(path, read_only=True, data_only=True, keep_links=False)) as book:
        for sheet in book.worksheets:
            # Ignore stale dimensions and let the table renderer pad ragged rows.
            sheet.reset_dimensions()
        return _render_sheets(path, ((s.title, partial(cells, s)) for s in book.worksheets))


def _xls_to_markdown(path: Path) -> tuple[str, int]:
    """Read the old format, whose numbers and dates are all stored as floats."""
    import xlrd

    def text(kind: int, value: Any) -> str:
        if kind == xlrd.XL_CELL_ERROR:
            return str(xlrd.error_text_from_code.get(value, ""))
        if kind == xlrd.XL_CELL_BOOLEAN:
            return str(bool(value))
        if kind == xlrd.XL_CELL_DATE:
            with suppress(OverflowError, ValueError):
                moment = xlrd.xldate_as_datetime(value, book.datemode)
                return str(moment if value >= 1 else moment.time())
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)

    def cells(name: str) -> Iterator[Iterable[str]]:
        sheet = book.sheet_by_name(name)
        for i in range(sheet.nrows):
            yield map(text, sheet.row_types(i), sheet.row_values(i))

    # Its warnings would otherwise end up in the output of the command.
    with xlrd.open_workbook(str(path), logfile=sys.stderr, on_demand=True) as book:
        return _render_sheets(path, ((name, partial(cells, name)) for name in book.sheet_names()))


def extract_xlsx(path: Path) -> ExtractedContent:
    """
    Extract content from an XLSX (or legacy XLS) spreadsheet.

    Args:
        path: Path to the spreadsheet file

    Returns:
        ExtractedContent with markdown table representation

    Raises:
        ExtractionError: If extraction fails
    """
    try:
        profiles = 0
        # MarkItDown detects other formats, such as CSV, behind a wrong suffix.
        if _is_ole2(path):
            text, profiles = _xls_to_markdown(path)
        elif not is_zipfile(path):
            text = extract_text_markitdown(path)
        else:
            text, profiles = _xlsx_to_markdown(path)
        word_count = len(text.split()) if text else 0
        return ExtractedContent(
            text=text,
            title=None,
            page_count=None,
            word_count=word_count,
            profiled_tables=profiles,
        )
    except Exception as e:
        raise ExtractionError(f"Failed to extract spreadsheet content: {e}") from e
