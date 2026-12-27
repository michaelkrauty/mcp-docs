"""Plain text, markdown, RTF, HTML, CSV, EPUB, and XML extraction."""

import csv
import io
import logging
import posixpath
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree.ElementTree import Element
from zipfile import ZipFile

from charset_normalizer import from_bytes
from charset_normalizer.utils import is_multi_byte_encoding
from striprtf.striprtf import rtf_to_text

from mcp_docs.extraction.markitdown_extractor import extract_text_markitdown
from mcp_docs.models import ExtractedContent, ExtractionError

logger = logging.getLogger(__name__)

# Encodings tried in order after any BOM check. utf-8-sig precedes utf-8 so a
# UTF-8 BOM is stripped (it decodes BOM-less UTF-8 identically). cp1252 precedes
# latin-1 because latin-1 never raises and would otherwise map Windows-1252
# smart quotes/euro to C1 control chars and shadow cp1252; latin-1 stays last as
# the never-fail catch-all (cp1252 falls through to it on its few undefined
# bytes). Deterministic order is deliberate: heuristic charset detection
# (charset-normalizer) mis-identifies short Western files and would corrupt the
# overwhelmingly-common UTF-8/Windows-1252/latin-1 case it is meant to help.
_TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


def _read_text_with_encoding_fallback(path: Path) -> str:
    """Read a text file robustly, regardless of encoding or locale.

    A UTF-16/UTF-32 byte-order mark is honored first: those encodings (e.g.
    Excel "Unicode Text" CSV exports) interleave NUL bytes that latin-1 below
    would happily decode into gibberish, since latin-1 never raises. After that
    the encodings in ``_TEXT_ENCODINGS`` are tried in order, with a lossy UTF-8
    decode only as a last resort so extraction never hard-fails on encoding.
    """
    data = path.read_bytes()
    # Check 4-byte UTF-32 BOMs before the 2-byte UTF-16 ones (a UTF-32LE BOM
    # starts with the UTF-16LE BOM).
    for bom, encoding in (
        (b"\xff\xfe\x00\x00", "utf-32"),
        (b"\x00\x00\xfe\xff", "utf-32"),
        (b"\xff\xfe", "utf-16"),
        (b"\xfe\xff", "utf-16"),
    ):
        if data.startswith(bom):
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                break
    # BOM-less UTF-16 (e.g. some Windows exports): a high density of NUL bytes
    # is the signature — Latin/ASCII text in UTF-16 is ~half NULs. UTF-8 below
    # would otherwise "succeed" (NUL is valid UTF-8) and return a string riddled
    # with embedded NULs. Pick the endianness from NUL position (UTF-16LE
    # Latin/ASCII has NULs at odd indices, UTF-16BE at even) and require a clean
    # (NUL-free) decode, so UTF-16BE input is not mis-accepted as mojibake'd
    # UTF-16LE. Limitation: BOM-less UTF-16 that is *predominantly* non-Latin
    # (e.g. CJK) has few NUL bytes and falls below this threshold, so it is read
    # via the single-byte fallback (best-effort) — there is no reliable
    # deterministic signal for it, and heuristic detection misreads the far more
    # common short Western files. Such files do not occur in this corpus.
    if data and data.count(0) / len(data) > 0.25:
        nul_odd = sum(1 for i in range(1, len(data), 2) if data[i] == 0)
        nul_even = sum(1 for i in range(0, len(data), 2) if data[i] == 0)
        candidates = (
            ("utf-16-le", "utf-16-be") if nul_odd >= nul_even else ("utf-16-be", "utf-16-le")
        )
        for encoding in candidates:
            try:
                decoded = data.decode(encoding)
            except UnicodeDecodeError:
                continue
            if "\x00" not in decoded:
                return decoded
    for encoding in _TEXT_ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _widen_csv_field_limit(needed: int) -> None:
    """Raise csv's process-wide field_size_limit to at least ``needed``.

    ``csv.reader`` rejects a single field larger than ``field_size_limit`` (128
    KB by default) with ``csv.Error``. A CSV cell can legitimately be much
    larger (an embedded JSON blob, a long free-text field), so allow up to the
    length of the already-in-memory input. The requested value is halved on
    ``OverflowError`` so it stays within the platform C long. Idempotent and
    cheap: a no-op when the current limit already suffices.
    """
    while needed > csv.field_size_limit():
        try:
            csv.field_size_limit(needed)
        except OverflowError:
            needed //= 2


def _csv_to_markdown_table(raw: str) -> str:
    """Render CSV text as a GitHub-flavored markdown table.

    Uses the ``csv`` module so quoted fields, embedded commas, and embedded
    newlines parse correctly. Ragged rows are padded to the widest row; pipes
    are escaped and embedded newlines flattened so each record stays one row.
    """
    # A CSV field can be larger than csv.reader's default 128 KB field cap; the
    # whole input is already in memory, so allow a field up to its length rather
    # than crashing on it (upstream file-size limits bound `raw`).
    _widen_csv_field_limit(len(raw))
    # newline="" lets the csv module handle CR/LF/CR-only record separators and
    # newlines embedded in quoted fields, instead of StringIO pre-translating
    # them (CR-only input otherwise raises "new-line character seen in
    # unquoted field").
    return _markdown_table(list(csv.reader(io.StringIO(raw, newline=""))))


def _markdown_table(rows: list[list[str]]) -> str:
    """Render a table with the first row as headers, padding ragged rows."""
    # Drop trailing fully-blank rows (common trailing-newline artifact).
    while rows and not any(cell.strip() for cell in rows[-1]):
        rows.pop()
    if not rows:
        return ""

    width = max(len(row) for row in rows)

    def _cell(value: str) -> str:
        return value.replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()

    def _row(cells: list[str]) -> str:
        padded = list(cells) + [""] * (width - len(cells))
        return "| " + " | ".join(_cell(c) for c in padded) + " |"

    lines = [_row(rows[0]), "| " + " | ".join(["---"] * width) + " |"]
    lines.extend(_row(row) for row in rows[1:])
    return "\n".join(lines)


def _read_plain_text(path: Path) -> str:
    """Decode complete known text inputs strictly, retaining legacy detection."""
    data = path.read_bytes()
    for bom, encoding in (
        (b"\xff\xfe\x00\x00", "utf-32"),
        (b"\x00\x00\xfe\xff", "utf-32"),
        (b"\xff\xfe", "utf-16"),
        (b"\xfe\xff", "utf-16"),
        (b"\xef\xbb\xbf", "utf-8-sig"),
    ):
        if data.startswith(bom):
            return data.decode(encoding)
    # ASCII-dominant UTF-16/32 has NUL padding in most code units. Require
    # that pattern in every padding lane; an isolated UTF-8 NUL is not enough.
    # Try UTF-32 first so its extra padding is not retained as UTF-16 NULs.
    if b"\x00" in data:
        for encoding, width, low_lane in (
            ("utf-32-le", 4, 0),
            ("utf-32-be", 4, 3),
            ("utf-16-le", 2, 0),
            ("utf-16-be", 2, 1),
        ):
            units, remainder = divmod(len(data), width)
            if remainder or data[low_lane::width].count(0) * 2 >= units:
                continue
            if all(
                data[lane::width].count(0) * 2 > units for lane in range(width) if lane != low_lane
            ):
                try:
                    return data.decode(encoding)
                except UnicodeDecodeError:
                    continue
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    matches = from_bytes(data)
    detected = matches.best()
    if detected is None:
        raise ExtractionError("Unable to determine text encoding")
    encoding = detected.encoding
    # Prefer conventional Windows punctuation only on equally strong or better
    # single-byte matches; retain stronger and multibyte legacy detections.
    try:
        western = matches["cp1252"]
    except KeyError:
        western = None
    if (
        western is not None
        and not is_multi_byte_encoding(encoding)
        and western.chaos <= detected.chaos
        and western.coherence >= detected.coherence
    ):
        encoding = "cp1252"
    return data.decode(encoding)


def extract_text(path: Path, *, sniff_format: bool = False) -> ExtractedContent:
    """
    Extract content from a plain text file.

    Args:
        path: Path to the text file
        sniff_format: Preserve content-based conversion for unknown file types.

    Returns:
        ExtractedContent with text and word count

    Raises:
        ExtractionError: If extraction fails
    """
    try:
        text = extract_text_markitdown(path) if sniff_format else _read_plain_text(path)
        word_count = len(text.split()) if text else 0
        return ExtractedContent(
            text=text,
            title=None,
            page_count=None,
            word_count=word_count,
            metadata={},
        )
    except Exception as e:
        raise ExtractionError(f"Failed to extract text content: {e}") from e


def extract_markdown(path: Path) -> ExtractedContent:
    """
    Extract content from a Markdown file.

    Attempts to extract a title from the first H1 heading.

    Args:
        path: Path to the markdown file

    Returns:
        ExtractedContent with text, optional title, and word count

    Raises:
        ExtractionError: If extraction fails
    """
    try:
        text = _read_plain_text(path)

        # Try to extract title from first H1
        title = None
        lines = text.split("\n")
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("# ") and not stripped.startswith("## "):
                title = stripped[2:].strip()
                break

        word_count = len(text.split()) if text else 0

        return ExtractedContent(
            text=text,
            title=title,
            page_count=None,
            word_count=word_count,
            metadata={},
        )

    except Exception as e:
        raise ExtractionError(f"Failed to extract markdown content: {e}") from e


def extract_rtf(path: Path) -> ExtractedContent:
    """
    Extract content from an RTF file.

    Uses striprtf since markitdown has no RTF converter.

    Args:
        path: Path to the RTF file

    Returns:
        ExtractedContent with text and word count

    Raises:
        ExtractionError: If extraction fails
    """
    try:
        raw_content = _read_text_with_encoding_fallback(path)
        text = rtf_to_text(raw_content)
        word_count = len(text.split()) if text else 0
        return ExtractedContent(
            text=text,
            title=None,
            page_count=None,
            word_count=word_count,
            metadata={},
        )
    except Exception as e:
        raise ExtractionError(f"Failed to extract RTF content: {e}") from e


def extract_html(path: Path) -> ExtractedContent:
    """
    Extract content from an HTML file.

    Args:
        path: Path to the HTML file

    Returns:
        ExtractedContent with markdown-converted text and word count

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
        raise ExtractionError(f"Failed to extract HTML content: {e}") from e


def extract_csv(path: Path) -> ExtractedContent:
    """
    Extract content from a CSV file as a markdown table.

    Reads with an encoding fallback and renders the table directly with the
    ``csv`` module instead of delegating to markitdown. markitdown's CSV
    converter is unreliable for the encodings this corpus actually contains: it
    raises ``UnicodeDecodeError`` on non-ASCII Windows-1252/latin-1 exports
    (locale-default ASCII decoding), mojibakes cp1252 smart quotes/euro by
    decoding them as latin-1, and leaves a UTF-8 BOM as a stray character in the
    first cell — all verified. The direct path handles UTF-8 (BOM-aware),
    Windows-1252, latin-1, and BOM/BOM-less UTF-16 correctly and deterministically
    (independent of locale). The trade-off is that genuinely single-byte
    non-Western encodings (e.g. Shift-JIS), which markitdown can charset-detect,
    fall back to best-effort latin-1; those do not occur in this corpus and
    markitdown's CSV path mishandles the encodings that do.

    Args:
        path: Path to the CSV file

    Returns:
        ExtractedContent with markdown table representation

    Raises:
        ExtractionError: If extraction fails
    """
    try:
        raw = _read_text_with_encoding_fallback(path)
        text = _csv_to_markdown_table(raw)
        word_count = len(text.split()) if text else 0
        return ExtractedContent(
            text=text,
            title=None,
            page_count=None,
            word_count=word_count,
            metadata={},
        )
    except Exception as e:
        raise ExtractionError(f"Failed to extract CSV content: {e}") from e


def _epub_metadata(package: Element) -> str:
    """Keep MarkItDown's searchable metadata header ahead of the chapters."""
    lines = []
    for key in ("title", "creator", "language", "publisher", "date", "description", "identifier"):
        nodes = package.findall(f"{{*}}metadata/{{http://purl.org/dc/elements/1.1/}}{key}")
        values = ["".join(node.itertext()).strip() for node in nodes]
        if values:
            label = "Authors" if key == "creator" else key.capitalize()
            value = ", ".join(values) if key == "creator" else values[0]
            lines.append(f"**{label}:** {value}")
    return "\n".join(lines)


def _epub_to_markdown(archive: ZipFile) -> str:
    from defusedxml.ElementTree import fromstring
    from markitdown import StreamInfo
    from markitdown.converters import HtmlConverter

    container = fromstring(archive.read("META-INF/container.xml"))
    opf = container.find(".//{*}rootfile").attrib["full-path"]
    package = fromstring(archive.read(opf))
    manifest = {
        item.get("id"): item.get("href", "") for item in package.findall("{*}manifest/{*}item")
    }
    members = set(archive.namelist())
    converter = HtmlConverter()
    chapters: list[str] = []
    unavailable: list[str] = []
    for ref in package.findall("{*}spine/{*}itemref"):
        # Manifest hrefs are URLs relative to the package, not literal ZIP names.
        name = ref.get("idref", "")
        url = urlsplit(manifest.get(name, ""))
        if url.scheme or url.netloc:
            continue
        paths = [
            posixpath.normpath(posixpath.join("/", posixpath.dirname(opf), path)).lstrip("/")
            for path in (unquote(url.path), url.path)
        ]
        member = next((path for path in paths if path in members), None)
        if member is None:
            unavailable.append(url.path or name)
            continue
        stream = io.BytesIO(archive.read(member))
        chapters.append(converter.convert(stream, StreamInfo()).markdown.strip())
    if unavailable:
        message = f"Missing EPUB chapters: {', '.join(unavailable)}"
        if not any(chapters):
            raise ValueError(message)
        logger.warning(message)
    return "\n\n".join([_epub_metadata(package), *chapters]).strip()


def extract_epub(path: Path) -> ExtractedContent:
    """Extract metadata and local chapters in spine order."""
    try:
        with ZipFile(path) as archive:
            text = _epub_to_markdown(archive)
        word_count = len(text.split()) if text else 0
        return ExtractedContent(
            text=text,
            title=None,
            page_count=None,
            word_count=word_count,
            metadata={},
        )
    except Exception as e:
        raise ExtractionError(f"Failed to extract EPUB content: {e}") from e


def extract_xml(path: Path) -> ExtractedContent:
    """
    Extract content from an XML file.

    Args:
        path: Path to the XML file

    Returns:
        ExtractedContent with text and word count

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
        raise ExtractionError(f"Failed to extract XML content: {e}") from e
