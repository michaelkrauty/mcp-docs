"""PDF content extraction with MarkItDown, PDFium and pypdf."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Set
from contextlib import closing, suppress
from io import BufferedReader, BytesIO
from itertools import accumulate, pairwise, zip_longest
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

from mcp_docs.extraction.markitdown_extractor import extract_pdf_text_markitdown
from mcp_docs.models import ExtractedContent, ExtractionError

if TYPE_CHECKING:
    from pypdf import PageObject, PdfReader
    from pypdf.generic import DictionaryObject

logger = logging.getLogger(__name__)

TEXT_VERSION = 1  # Raise it to have the text of indexed PDFs completed once more, see update_text()
MIN_WORDS_PER_PAGE = 10  # A PDF with fewer is likely scanned, and OCR is attempted.
PAGE_BREAK = "\n\n\f"
# What pdfminer writes for the letters of a font that does not tell what they are
UNDECODED = re.compile(r"\(cid:\d+\)")
_PDFIUM = Lock()  # Two threads must not use PDFium at once.
_HIDDEN = 0b100010  # Flags of annotations that are not shown


def extract_pdf(path: Path) -> ExtractedContent:
    """
    Extract what is printed on the pages of a PDF file.

    MarkItDown (pdfplumber + pdfminer) reads the text and tables. Pages that lack
    words then get them from PDFium. What was entered on the pages is not part of
    the text, see add_entries().

    Args:
        path: Path to the PDF file

    Returns:
        ExtractedContent with text, title, page count, word count, and whether OCR may
        find more

    Raises:
        ExtractionError: If extraction fails
    """
    from pypdf import PdfReader

    try:
        reader = PdfReader(path)
        printed = _printed_pages(path)
        text, page_starts = _convert(path, reader, _literals(printed))
        page_count = len(pdf_pages(reader))
        # What only PDFium finds can be a form that the scan was printed on.
        needs_ocr = len(text.split()) < MIN_WORDS_PER_PAGE * max(1, page_count)
        text, page_starts = _add_printed(text, page_starts, printed)

        # Get metadata
        metadata: dict[str, Any] = dict(reader.metadata) if reader.metadata else {}
        title = metadata.get("/Title") or metadata.get("Title")
        if isinstance(title, bytes):
            title = title.decode("utf-8", errors="replace")

        # Build metadata dict
        meta = {}
        if metadata.get("/Author"):
            meta["author"] = str(metadata.get("/Author"))
        if metadata.get("/Subject"):
            meta["subject"] = str(metadata.get("/Subject"))
        if metadata.get("/Creator"):
            meta["creator"] = str(metadata.get("/Creator"))

        return ExtractedContent(
            text=text,
            title=title if title else None,
            page_count=page_count,
            page_starts=page_starts,
            word_count=len(text.split()),
            needs_ocr=needs_ocr,
            metadata=meta,
        )

    except Exception as e:
        raise ExtractionError(f"Failed to extract PDF content: {e}") from e


def add_entries(path: Path, text: str, page_starts: list[int]) -> tuple[str, list[int]]:
    """Add to the text of each page what was entered there: form fields, signatures, comments."""
    from pypdf import PdfReader

    try:
        entries = [_entries(page) for page in pdf_pages(PdfReader(path))]
    except OSError:
        raise
    except Exception as e:
        logger.warning(f"Cannot read what was entered in {path.name}: {e}")
        return text, page_starts
    return _append(text, page_starts, entries)


def add_ocr(content: ExtractedContent, read: ExtractedContent) -> ExtractedContent:
    """The text of a scan: what OCR has read, and the lines of the file with words it lacks.

    If the file has nearly every word that OCR has read, its text is complete, and exact.
    """
    content.needs_ocr = False
    if not lacks_words(content.text, read.text):
        return content
    starts = read.page_starts or []
    if starts and content.page_starts:
        pages = zip_longest(
            _cut(read.text, starts), _cut(content.text, content.page_starts), fillvalue=""
        )
        lines = [_lines_beyond(page, printed) for page, printed in pages]
        read.text, read.page_starts = _append(read.text, starts, lines)
        read.word_count = len(read.text.split())
    read.extraction_method = "ocr"
    return read


def update_text(
    path: Path, text: str, page_count: int, page_starts: list[int] | None = None
) -> tuple[str, list[int]] | None:
    """Complete the text that an earlier release indexed, and tell where its pages begin.

    The text stays as it is if that release has missed nothing. It may be from OCR,
    which may not be available now.

    Args:
        path: The PDF file
        text: What is indexed of it
        page_count: Its registered number of pages
        page_starts: Where its pages begin in the text, if that release has told it

    Returns:
        The text and the beginnings, or None if the file has to be extracted again
    """
    from pypdf import PdfReader

    from mcp_docs.extraction.ocr import cached_text

    printed = _printed_pages(path)
    known = _literals(printed)
    if len(text) - len(_decode(text, known)) > len(text) / 10:
        return None
    reader = PdfReader(path)
    starts = page_starts or []
    if not starts and (cached := cached_text(path)) is not None and cached.text == text:
        starts = cached.page_starts or []
    if not starts:
        starts = stored_page_starts(text, max(page_count, len(pdf_pages(reader))), known)
    if not starts and not text.startswith("--- Page "):  # Not from OCR
        # MarkItDown has found tables or lost pages.
        letters = _count_letters(_cut(*_convert(path, reader, known)))
        starts = _page_starts(_decode(text, known, keep_length=True), letters)
        if not starts and page_count > 1:
            return None
        starts = starts or [0]  # OCR was limited to the first page.
    return add_entries(path, *_add_printed(text, starts, printed))


def stored_page_starts(text: str, page_count: int, known: Set[str] = frozenset()) -> list[int]:
    """Where each page begins in a text of an earlier release, if the text itself tells that."""
    from mcp_docs.extraction.ocr import merged_page_starts

    if starts := merged_page_starts(text, page_count):
        return starts
    text = _decode(text, known, keep_length=True)
    pages = text.split("\f")
    return _page_starts(text, _count_letters(pages)) if len(pages) == page_count else []


def pdf_pages(reader: PdfReader) -> list[PageObject]:
    """The pages of a PDF, even if it is encrypted and gives a wrong number of them."""
    if reader.flattened_pages is None:
        with suppress(IndexError):
            reader.get_page(0)
    return reader.flattened_pages or []


def _literals(printed: list[str]) -> set[str]:
    """What looks like an undecoded letter, but is in the text of a PDF."""
    return set(UNDECODED.findall("\n".join(printed)))


def _decode(text: str, known: Set[str], *, keep_length: bool = False) -> str:
    """Leave out undecoded letters, but keep apart what is on both sides of them."""

    def replace(match: re.Match[str]) -> str:
        if match[0] in known:
            return match[0]
        return " " * len(match[0]) if keep_length else "\0"

    text = UNDECODED.sub(replace, text)
    return re.sub(r"(?<=[^\s\0])\0+(?=[^\s\0])", " ", text).replace("\0", "")


def _convert(path: Path, reader: PdfReader, known: Set[str]) -> tuple[str, list[int]]:
    """MarkItDown's text of a PDF, and where in it each page begins, if that can be told."""
    from pypdf import PdfWriter

    page_count = len(pdf_pages(reader))
    with path.open("rb") as file:
        text, letters = _convert_file(file, page_count, known)
    if len(letters) < page_count:
        # MarkItDown leaves out the pages that a damaged table of references hides from
        # pdfminer. A copy that pypdf makes has an intact one.
        logger.info(f"Found {len(letters)} of {page_count} pages in {path.name}; repairing it")
        try:
            copy = BytesIO()
            PdfWriter(clone_from=reader).write(copy)
            copy.seek(0)
            repaired = _convert_file(copy, page_count, known)
            if len(repaired[1]) == page_count:
                text, letters = repaired
        except Exception as e:
            logger.warning(f"Cannot repair {path.name}: {e}")
    return text, _page_starts(text, letters) if len(letters) == page_count else []


def _convert_file(
    file: BufferedReader | BytesIO, page_count: int, known: Set[str]
) -> tuple[str, list[int]]:
    """MarkItDown's text of a PDF, and how many letters and digits are from each page."""
    import pdfplumber

    text, pages = extract_pdf_text_markitdown(file)
    if len(pages) != page_count:
        # It joins the pages if there are tables, so read them once more in the same way.
        pages = []
        try:
            with pdfplumber.open(file) as pdf:
                for page in pdf.pages:
                    pages.append("".join(word["text"] for word in page.extract_words()))
                    page.close()
        except Exception as e:
            logger.debug(f"Cannot tell the pages apart: {e}")
            pages = []
    return _decode(text, known), _count_letters([_decode(page, known) for page in pages])


def _count_letters(pages: list[str]) -> list[int]:
    return [sum(map(str.isalnum, page)) for page in pages]


def _page_starts(text: str, letters: list[int]) -> list[int]:
    """Where each page begins in a text that has so many letters and digits of each.

    Tables and the cleanup of whitespace add neither, nor do they remove any. A page
    without a letter begins where the next one does.
    """
    positions = [position for position, char in enumerate(text) if char.isalnum()]
    if not letters or sum(letters) != len(positions):
        return []
    starts = [0]
    for before in accumulate(letters[:-1]):
        start = len(text)
        if before < len(positions):
            # A page begins with its line, unless MarkItDown has joined that with the last one.
            line = max(text.rfind(end, 0, positions[before]) for end in "\n\f") + 1
            start = max(line, positions[before - 1] + 1 if before else 0)
        starts.append(start)
    return starts


def _cut(text: str, page_starts: list[int]) -> list[str]:
    return [text[start:end] for start, end in pairwise([*page_starts, len(text)])]


def _edit(
    text: str, page_starts: list[int], change: Callable[[str, int], str]
) -> tuple[str, list[int]]:
    """Change pages of a text, and keep them apart. Everything else stays as it is."""
    parts: list[str] = []
    end = "\n"  # The last character so far
    for number, page in enumerate(_cut(text, page_starts)):
        content = page.rstrip("\n\f")
        changed = change(content, number)
        part = changed + page[len(content) :]
        if changed != content:
            if end not in "\n\f":
                parts[-1] += PAGE_BREAK
            if part == changed and page_starts[number] + len(page) < len(text):
                part += PAGE_BREAK
        parts.append(part)
        end = part[-1:] or end
    return "".join(parts), list(accumulate(map(len, parts[:-1]), initial=0))


def _append(text: str, page_starts: list[int], lines: list[list[str]]) -> tuple[str, list[int]]:
    """Add lines to each page that has not got them, or to the end if the pages are unknown."""

    def add(page: str, new: list[str]) -> str:
        present = page.split("\n")
        new = [line for line in new if line not in present]
        return "\n\n".join(filter(None, [page, "\n".join(new)]))

    if not page_starts:
        return add(text, [line for page in lines for line in page]), []
    # OCR can end before the last page.
    lines = lines + [[]] * (len(page_starts) - len(lines))
    beyond = [len(text)] * (len(lines) - len(page_starts))
    return _edit(text, page_starts + beyond, lambda page, number: add(page, lines[number]))


def _printed_pages(path: Path) -> list[str]:
    """What PDFium finds on each page. It reads more fonts than pdfminer, but no tables."""
    import pypdfium2

    pages = []
    try:
        with _PDFIUM, pypdfium2.PdfDocument(path) as pdf:
            for number in range(len(pdf)):
                with closing(pdf[number]) as page, closing(page.get_textpage()) as content:
                    text = content.get_text_bounded()
                # The special character stands for a hyphen at the end of a line.
                text = text.replace("\ufffe", "").replace("\r\n", "\n").strip("\n")
                # Control characters come from fonts that it cannot decode either.
                undecoded = len(re.findall(r"[\x00-\x08\x0e-\x1f]", text)) > len(text) / 50
                pages.append("" if undecoded else text)
    except Exception as e:
        logger.debug(f"PDFium cannot read {path.name}: {e}")
        return []
    return pages


def _add_printed(text: str, page_starts: list[int], printed: list[str]) -> tuple[str, list[int]]:
    """Add the words that only PDFium has found on a page."""
    if page_starts and len(page_starts) == len(printed):
        return _edit(text, page_starts, lambda page, number: _complete(page, printed[number]))
    complete = _complete(text, "\n".join(printed))
    return complete, page_starts if complete == text else []


def _complete(page: str, other: str) -> str:
    """A page with the words that only another reading of it has or tells apart."""
    if not page.strip():
        return other
    ours, found = Counter(_split(page)), _split(other)
    theirs = Counter(found)
    missing, extra = theirs - ours, ours - theirs

    def count(words: Counter[str]) -> int:
        return sum(number for word, number in words.items() if len(word) > 2)

    # Some words always differ, as PDFium joins some as well.
    if count(missing) <= max(5, count(theirs) // 10, count(extra)):
        return page
    if _are_joined(extra, found, missing):
        return other  # It has everything that the page has.
    lines = _lines_beyond(page, other)
    return "\n\n".join([page, "\n".join(lines)]) if lines else page


def _lines_beyond(page: str, other: str) -> list[str]:
    """The lines of another reading of a page with a word that this one lacks."""
    words = set(_split(page))
    return [line for line in other.split("\n") if not words.issuperset(_split(line))]


def _are_joined(words: Counter[str], found: list[str], missing: Counter[str]) -> bool:
    """Whether each of these words consists of others that follow each other, and are missing."""
    letters = "".join(found)
    places = {start: number for number, start in enumerate(accumulate(map(len, found), initial=0))}
    missing = missing.copy()
    for word in words.elements():
        start = letters.find(word)
        while start >= 0:
            first, end = places.get(start), places.get(start + len(word))
            if first is not None and end is not None:
                parts = Counter(found[first:end])
                if parts <= missing:
                    missing -= parts
                    break
            start = letters.find(word, start + 1)
        else:
            return False
    return True


def lacks_words(text: str, former: str) -> bool:
    """Whether a text lacks more than a tenth of the words that another one has.

    It can have them within others, as readers join some.
    """
    letters = "".join(_split(text))
    words = Counter(_split(former))
    lacking = sum(max(0, number - letters.count(word)) for word, number in words.items())
    return lacking * 10 > words.total()


def _split(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", UNDECODED.sub(" ", text)).casefold()
    return re.findall(r"[^\W_]+", text)


def _entries(page: PageObject) -> list[str]:
    """What was entered on a page, a line for each form field, signature or comment."""
    lines: list[str] = []
    try:
        annotations = list(page.annotations or [])
    except Exception as e:
        logger.debug(f"Cannot read the annotations of a page: {e}")
        return lines
    for reference in annotations:
        try:
            annotation = reference.get_object()
            kind = _get(annotation, "/Subtype")
            if _get(annotation, "/F", 0) & _HIDDEN:
                continue
            if kind == "/Widget":
                lines += _field(annotation).splitlines()
            elif kind not in {"/Link", "/Popup"} and "/Contents" in annotation:
                lines += str(annotation["/Contents"]).splitlines()
        except Exception as e:  # The others can be in order.
            logger.debug(f"Cannot read an annotation: {e}")
    return list(dict.fromkeys(filter(None, map(str.strip, lines))))


def _get(dictionary: dict, key: str, default: Any = None) -> Any:
    """An entry of a PDF dictionary, which its get() would return as a reference."""
    return dictionary[key] if key in dictionary else default


def _field(widget: DictionaryObject) -> str:
    """A form field with its label, or nothing if it is empty."""
    value = widget.get_inherited("/V")
    if widget.get_inherited("/FT") == "/Btn":
        siblings = [] if "/T" in widget else _get(_get(widget, "/Parent", {}), "/Kids", [])
        if value is None or len(siblings) > 1:
            value = _get(widget, "/AS")  # Whether it is the chosen one of several buttons
        value = "" if value in {None, "/Off"} else str(value).removeprefix("/")
    if isinstance(value, dict):  # A signature
        date = re.match(r"D:(\d{4})(\d\d)(\d\d)", str(_get(value, "/M")))
        signed = f"Signed by {value['/Name']}" if "/Name" in value else "Signed"
        return f"{signed} on {'-'.join(date.groups())}" if date else signed
    if isinstance(value, list):
        value = ", ".join(map(str, value))
    label = widget.get_inherited("/TU") or widget.get_inherited("/T")
    if value is None or not str(value).strip():
        return ""
    return f"{label}: {value}" if label else str(value)
