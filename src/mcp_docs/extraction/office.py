"""Text and metadata extraction for Office documents."""

import logging
from collections.abc import Callable
from contextlib import closing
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
        text = extract_text_markitdown(path)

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


def _sheet_rows(sheet: Any, visit: Callable[[list[str]], None]) -> None:
    for cells in sheet.values:
        row = ["" if value is None else str(value) for value in cells]
        while row and not row[-1]:  # Cells with only formatting are stored too.
            row.pop()
        visit(row)


def _xlsx_to_markdown(path: Path) -> tuple[str, int]:
    """Read stored cell values without inferring numbers or nulls from text."""
    from openpyxl import load_workbook

    sheets = []
    profiles = 0
    with closing(load_workbook(path, read_only=True, data_only=True, keep_links=False)) as book:
        for sheet in book.worksheets:
            sheet.reset_dimensions()
            text, profiled = render_table(path, partial(_sheet_rows, sheet), sheet.title)
            profiles += profiled
            sheets.append(f"## {sheet.title}\n{text}".rstrip())
    return "\n\n".join(sheets), profiles


def _xls_rows(book: Any, index: int, visit: Callable[[list[str]], None]) -> None:
    """Consume BIFF cell records before xlrd builds its in-memory cell matrix."""
    import xlrd
    from xlrd.biffh import XL_WORKSHEET
    from xlrd.sheet import Sheet

    if not book.on_demand:  # xlrd reads pre-BIFF5 sheets at open time.
        sheet = book.sheet_by_index(index)
        for i in range(sheet.nrows):
            visit([str(value) for value in sheet.row_values(i)])
        return

    # Mirror Book.get_sheet, but give this sheet a row sink instead of the
    # default put_cell. Never change the reader class or other open books.
    book._position = book._sh_abs_posn[index]
    book.getbof(XL_WORKSHEET)
    sheet = Sheet(book, book._position, book.sheet_names()[index], index)
    row: list[str] = []
    current = 0

    def cell(r: int, c: int, kind: int | None, value: Any, xf: int) -> None:
        nonlocal row, current
        while current < r:
            visit(row)
            current += 1
            row = []
        if kind is None:
            kind = sheet._xf_index_to_xl_type_map[xf]
        if kind == xlrd.XL_CELL_DATE:
            value = xlrd.xldate_as_datetime(value, book.datemode)
        elif kind == xlrd.XL_CELL_NUMBER and value.is_integer():
            value = int(value)
        row.extend([""] * (c + 1 - len(row)))
        row[c] = str(value)

    sheet.put_cell = cell
    sheet.read(book)
    visit(row)


def _xls_to_markdown(path: Path) -> tuple[str, int]:
    import xlrd

    sheets = []
    profiles = 0
    with xlrd.open_workbook(str(path), on_demand=True) as book:

        def legacy(index: int) -> str:
            # Same conversion as MarkItDown's XLS converter, one small sheet at a time.
            import pandas as pd
            from markitdown.converters import HtmlConverter

            frame = pd.ExcelFile(book, engine="xlrd").parse(index)
            if book.on_demand:
                book.unload_sheet(index)
            html = frame.to_html(index=False)
            return str(HtmlConverter().convert_string(html).markdown.strip())

        for i, name in enumerate(book.sheet_names()):
            text, profiled = render_table(
                path, partial(_xls_rows, book, i), name, partial(legacy, i)
            )
            profiles += profiled
            sheets.append(f"## {name}\n{text}".rstrip())
    return "\n\n".join(sheets), profiles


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
