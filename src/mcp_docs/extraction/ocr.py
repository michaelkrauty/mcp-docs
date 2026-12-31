"""OCR extraction for scanned PDFs using vision LLMs."""

import asyncio
import hashlib
import io
import json
import logging
import math
import os
import re
import tempfile
from bisect import bisect_left
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ValidationError
from vector_core import file_lock
from vector_core.settings import settings as vector_settings

from mcp_docs.extraction.vision_client import (
    VisionOCRClient,
    VisionOCRError,
    VisionOCRUnavailableError,
)
from mcp_docs.models import ExtractedContent, ExtractionError
from mcp_docs.settings import settings

logger = logging.getLogger(__name__)


class _OCRSettings(BaseModel, frozen=True, strict=True, extra="forbid"):
    """The requested model and effective rendering inputs, never the endpoint URL."""

    vision_model: str
    dpi: int
    image_format: Literal["jpeg", "png"]
    image_max_dimension: int
    jpeg_quality: int | None

    @classmethod
    def current(cls) -> Self:
        jpeg = settings.ocr_image_format.lower() == "jpeg"
        return cls(
            vision_model=settings.ocr_vision_model,
            dpi=settings.ocr_dpi,
            image_format="jpeg" if jpeg else "png",
            image_max_dimension=settings.ocr_image_max_dimension,
            jpeg_quality=settings.ocr_jpeg_quality if jpeg else None,
        )

    @classmethod
    def from_saved(cls, value: Any) -> Self | None:
        """Missing or incomplete settings are unknown, not the current settings."""
        try:
            return cls.model_validate(value)
        except ValidationError:
            return None


_INCOMPLETE_OCR = "OCR incomplete for "


class IncompleteOCRError(ExtractionError):
    """OCR left pages that a later attempt may still complete.

    Completed pages are kept as progress, so only ``failed_pages`` need to be
    retried unless a settings refresh is requested. If progress could not be
    saved, ``progress_error`` holds the reason and the next attempt starts
    from the last progress that was saved.
    """

    def __init__(
        self,
        filename: str,
        failed_pages: list[int],
        page_count: int,
        progress_error: OSError | None = None,
    ) -> None:
        self.failed_pages = failed_pages
        self.page_count = page_count
        self.progress_error = progress_error
        outcome = (
            "Completed pages are kept."
            if progress_error is None
            else f"Progress could not be saved ({progress_error}), so the next attempt "
            "starts from the last saved progress."
        )
        super().__init__(
            f"{_INCOMPLETE_OCR}{filename}: {len(failed_pages)} of {page_count} pages "
            f"failed and will be retried ({_describe_pages(failed_pages)}). {outcome}"
        )


def is_incomplete_ocr(error: str | None) -> bool:
    """Whether a recorded extraction error is an IncompleteOCRError."""
    return error is not None and error.startswith(_INCOMPLETE_OCR)


def _describe_pages(pages: list[int]) -> str:
    """Compact page list, e.g. "page 3" or "pages 1, 4, 10-12"."""
    ranges: list[str] = []
    for first, last in _page_runs(pages, batch_size=len(pages) or 1):
        ranges.append(str(first) if first == last else f"{first}-{last}")
    return ("page " if len(pages) == 1 else "pages ") + ", ".join(ranges)


def _failed_placeholder(page: int) -> str:
    return f"[OCR failed for page {page}]"


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def _get_cache_dir() -> Path:
    """Get the OCR cache directory, creating if needed."""
    cache_dir = vector_settings.shared_data_dir / "ocr_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _get_cache_key(path: Path) -> str:
    """
    Compute a fast cache key from file metadata (path + size + mtime).

    Much faster than hashing file contents for large files.
    """
    stat = path.stat()
    key_data = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    return hashlib.sha256(key_data.encode()).hexdigest()


def _get_cache_path(cache_key: str) -> Path:
    """Get the cache file path for a cache key."""
    return _get_cache_dir() / f"{cache_key}.json"


@dataclass
class _OCRResult:
    content: ExtractedContent
    # Cache bookkeeping, not per-page rendering settings or document metadata.
    page_limit: int | None
    page_starts: list[int] | None  # Of the pages that have text

    def __post_init__(self) -> None:
        self.content.page_starts = merged_page_starts(
            self.content.text, self.content.page_count or 0, self.page_starts
        )

    def covers(self, limit: int) -> bool:
        """A result shorter than its limit reached the end of the PDF."""
        count = self.content.page_count or 0
        return count == limit or (
            count < limit and isinstance(self.page_limit, int) and count < self.page_limit
        )


def _load_from_cache(cache_key: str) -> _OCRResult | None:
    """Load OCR result from cache if available."""
    cache_path = _get_cache_path(cache_key)
    if not cache_path.exists():
        return None

    try:
        with open(cache_path) as f:
            data = json.load(f)

        metadata = data.get("metadata", {})
        if "ocr_settings" not in metadata:
            # Legacy summaries described the final pass, not necessarily the
            # pages it reused. Keep the text without claiming its provenance.
            metadata.pop("ocr_model", None)
            metadata.pop("ocr_dpi", None)
            metadata["ocr_settings"] = None
        logger.info(f"Loaded OCR result from cache: {cache_key[:12]}...")
        content = ExtractedContent(
            text=data["text"],
            title=data.get("title"),
            page_count=data.get("page_count", 0),
            word_count=data.get("word_count", 0),
            metadata=metadata,
        )
        return _OCRResult(content, data.get("page_limit"), data.get("page_starts"))
    except Exception as e:
        logger.warning(f"Failed to load OCR cache {cache_key}: {e}")
        return None


def _save_to_cache(cache_key: str, entry: _OCRResult) -> bool:
    """Save OCR result to cache. Returns whether it was saved."""
    cache_path = _get_cache_path(cache_key)
    try:
        result = entry.content
        data = {
            "text": result.text,
            "title": result.title,
            "page_count": result.page_count,
            "word_count": result.word_count,
            "metadata": result.metadata,
            "page_limit": entry.page_limit,
            "page_starts": entry.page_starts,
        }
        _write_json_atomic(cache_path, data)
        logger.debug(f"Saved OCR result to cache: {cache_key[:12]}...")
        return True
    except Exception as e:
        logger.warning(f"Failed to save OCR cache {cache_key}: {e}")
        return False


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    """Write JSON so concurrent readers never see a partial file."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Per-page progress
# ---------------------------------------------------------------------------

_PROGRESS_VERSION = 2


def _read_page_settings(data: dict[str, Any], page_count: int) -> dict[int, _OCRSettings | None]:
    """Expand a result or progress record into per-page settings."""
    pages = range(1, page_count + 1)
    by_page = data.get("ocr_page_settings")
    if isinstance(by_page, dict):
        return {page: _OCRSettings.from_saved(by_page.get(str(page))) for page in pages}
    return dict.fromkeys(pages, _OCRSettings.from_saved(data.get("ocr_settings")))


@dataclass
class _OCRProgress:
    """Per-page OCR state of a document whose OCR has not completed."""

    page_count: int  # requested prefix; saved work can extend beyond a reduced limit
    pages: dict[int, str] = field(default_factory=dict)  # completed page text
    attempts: dict[int, int] = field(default_factory=dict)  # failures charged to a page
    page_settings: dict[int, _OCRSettings | None] = field(default_factory=dict)
    # Text to use, along with its settings, until a refresh has read the page again
    former: dict[int, tuple[str, _OCRSettings | None]] = field(default_factory=dict)

    @property
    def saved_page_count(self) -> int:
        return max([self.page_count, *self.pages, *self.attempts, *self.former])

    def keep_matching(self, profile: _OCRSettings) -> None:
        """Reuse only matching text and attempt budgets during a refresh."""
        for page in self.pages.keys() | self.attempts.keys():
            if page <= self.page_count and self.page_settings.get(page) != profile:
                if page in self.pages:
                    self.former[page] = self.pages.pop(page), self.page_settings.get(page)
                self.attempts.pop(page, None)
        # A shorter prefix can consist entirely of exhausted placeholders.
        # Like an all-failed document, that must not become a permanent hit.
        if self.saved_page_count > self.page_count and all(
            self.attempts.get(page, 0) >= _max_page_attempts()
            for page in range(1, self.page_count + 1)
        ):
            for page in range(1, self.page_count + 1):
                self.attempts.pop(page, None)

    def settings_metadata(self, page_count: int) -> dict[str, Any]:
        """Store common settings once, or give each page its own provenance."""
        profiles = [self.page_settings.get(page) for page in range(1, page_count + 1)]
        common = self.page_settings.get(1)
        if all(profile == common for profile in profiles):
            return {"ocr_settings": common.model_dump() if common else None}
        return {
            "ocr_settings": None,
            "ocr_page_settings": {
                str(page): profile.model_dump() if profile else None
                for page, profile in enumerate(profiles, 1)
            },
        }

    def pending(self, max_attempts: int) -> list[int]:
        """Pages that are neither complete nor out of attempts."""
        return [
            page
            for page in range(1, self.page_count + 1)
            if page not in self.pages and self.attempts.get(page, 0) < max_attempts
        ]

    def record(self, page: int, outcome: str | VisionOCRError, profile: _OCRSettings) -> None:
        if isinstance(outcome, str):
            self.pages[page] = outcome
            self.attempts.pop(page, None)
            self.former.pop(page, None)
            self.page_settings[page] = profile
        elif not isinstance(outcome, VisionOCRUnavailableError):
            # An outage says nothing about the page, so only other failures
            # use up its attempts. A shared budget has no single profile.
            spent = self.attempts.get(page, 0)
            self.page_settings[page] = (
                profile if not spent or self.page_settings.get(page) == profile else None
            )
            self.attempts[page] = spent + 1
        elif page not in self.attempts:
            self.page_settings[page] = profile

    def with_former(self) -> Self:
        """A copy in which pages without new text have their former one."""
        return replace(
            self,
            pages={**self.pages, **{page: text for page, (text, _) in self.former.items()}},
            attempts={page: n for page, n in self.attempts.items() if page not in self.former},
            page_settings={
                **self.page_settings,
                **{page: profile for page, (_, profile) in self.former.items()},
            },
            former={},
        )

    def to_result(self, *, exhausted: bool, page_limit: int | None = None) -> _OCRResult:
        """Merge pages, with a placeholder for each page that has no text."""
        page_numbers = range(1, self.page_count + 1)
        failed_pages = [page for page in page_numbers if page not in self.pages]
        full_text, page_starts = _merge_pages(
            [self.pages.get(page, _failed_placeholder(page)) for page in page_numbers]
        )
        word_count = len(full_text.split()) if full_text else 0

        metadata = {"ocr_method": "vision_llm", **self.settings_metadata(self.page_count)}
        if common := metadata["ocr_settings"]:
            metadata["ocr_dpi"] = common["dpi"]
            if common["vision_model"]:
                metadata["ocr_model"] = common["vision_model"]
        if failed_pages:
            metadata["ocr_failed_pages"] = failed_pages
            if exhausted:
                # Lets a later, higher attempt limit resume these pages.
                metadata["ocr_failed_page_attempts"] = min(
                    self.attempts.get(page, 0) for page in failed_pages
                )

        logger.info(
            f"OCR complete: {word_count} words from {self.page_count} pages "
            f"({len(failed_pages)} failed)"
        )
        content = ExtractedContent(
            text=full_text,
            title=None,
            page_count=self.page_count,
            word_count=word_count,
            metadata=metadata,
        )
        return _OCRResult(content, page_limit, page_starts)


def _get_progress_path(cache_key: str) -> Path:
    return _get_cache_dir() / f"{cache_key}.progress.json"


def _load_progress(cache_key: str, page_count: int) -> _OCRProgress | None:
    """Reuse progress for the overlap between the saved and requested page ranges."""
    path = _get_progress_path(cache_key)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        version = data.get("version")
        saved_count = data.get("page_count")
        if version not in (1, _PROGRESS_VERSION) or not isinstance(saved_count, int):
            return None
        pages = {int(page): text for page, text in data["pages"].items()}
        attempts = {int(page): int(count) for page, count in data["attempts"].items()}
        former = {
            int(page): (entry["text"], _OCRSettings.from_saved(entry["ocr_settings"]))
            for page, entry in data.get("former", {}).items()
        }
    except Exception as e:
        logger.warning(f"Ignoring unreadable OCR progress {cache_key[:12]}...: {e}")
        return None
    texts = [*pages.values(), *(text for text, _ in former.values())]
    if not all(isinstance(text, str) for text in texts) or not all(
        1 <= page <= saved_count for page in (*pages, *attempts, *former)
    ):
        logger.warning(f"Ignoring inconsistent OCR progress {cache_key[:12]}...")
        return None
    profiles = _read_page_settings(data, saved_count) if version == _PROGRESS_VERSION else {}
    return _OCRProgress(page_count, pages, attempts, profiles, former)


def _save_progress(cache_key: str, progress: _OCRProgress) -> None:
    """Save progress for the next attempt.

    Raises:
        OSError: If the progress file cannot be written
    """
    saved_count = progress.saved_page_count
    _write_json_atomic(
        _get_progress_path(cache_key),
        {
            "version": _PROGRESS_VERSION,
            "page_count": saved_count,
            **progress.settings_metadata(saved_count),
            "pages": {str(page): text for page, text in sorted(progress.pages.items())},
            "attempts": {str(page): n for page, n in sorted(progress.attempts.items())},
            "former": {
                str(page): {"text": text, "ocr_settings": profile and profile.model_dump()}
                for page, (text, profile) in sorted(progress.former.items())
            },
        },
    )


def _remove_progress(cache_key: str) -> None:
    try:
        _get_progress_path(cache_key).unlink(missing_ok=True)
    except OSError as e:
        logger.warning(f"Failed to remove OCR progress {cache_key[:12]}...: {e}")


_PAGE_HEADER = re.compile(r"^--- Page (\d+) ---\n\n", re.MULTILINE)
# What was not read: the headers, and the placeholders of failed pages
_ADDED_LINES = re.compile(r"^(?:--- Page \d+ ---|\[OCR failed for page \d+\])$", re.MULTILINE)


def split_page_header(page: str) -> tuple[str, str]:
    """What this module has added to a page, and what OCR has read there."""
    match = re.match(r"(?:--- Page \d+ ---\n\n)?(?:\[OCR failed for page \d+\]\Z)?", page)
    end = match.end() if match else 0
    return page[:end].strip(), page[end:]


def without_page_headers(text: str) -> str:
    """A text without the lines that this module adds to what OCR has read."""
    return _ADDED_LINES.sub("", text)


def _page_headers(
    text: str, page_count: int, header_starts: Any = None
) -> list[re.Match[str]] | None:
    """The headers in a text of _merge_pages, at ``header_starts`` if these are known.

    The text of a page can quote others.
    """
    if header_starts is None:
        # Older caches have no offsets. Only accept recognizable merged text.
        headers = list(_PAGE_HEADER.finditer(text))
    else:
        if not isinstance(header_starts, list):
            return None
        headers = []
        for start in header_starts:
            if not isinstance(start, int) or not 0 <= start < len(text):
                return None
            header = _PAGE_HEADER.match(text, start)
            if header is None:
                return None
            headers.append(header)
    numbers = [int(header.group(1)) for header in headers]
    if (
        not headers
        or headers[0].start() != 0
        or numbers != sorted(set(numbers))
        or numbers[0] < 1
        or numbers[-1] > page_count
    ):
        return None
    return headers


def merged_page_starts(text: str, page_count: int, header_starts: Any = None) -> list[int]:
    """Where each page begins in a text of _merge_pages, or an empty list for another text."""
    if page_count == 1 or not text:
        return [0] * page_count
    headers = _page_headers(text, page_count, header_starts)
    if headers is None:
        return []
    # A page without text begins where the next one does.
    numbers = [int(header.group(1)) for header in headers]
    starts = [*(header.start() for header in headers), len(text)]
    return [starts[bisect_left(numbers, page)] for page in range(1, page_count + 1)]


def _cached_page_bodies(entry: _OCRResult) -> dict[int, str] | None:
    """Invert _merge_pages, allowing for quoted page headers in the OCR text."""
    text = entry.content.text
    page_count = entry.content.page_count or 0
    if page_count == 1:
        return {1: text}
    if not text:
        return {}
    headers = _page_headers(text, page_count, entry.page_starts)
    if headers is None:
        return None

    bodies: dict[int, str] = {}
    for index, header in enumerate(headers):
        if index + 1 < len(headers):
            body = text[header.end() : headers[index + 1].start()]
            if not body.endswith("\n\n"):
                return None
            body = body[:-2]
        else:
            body = text[header.end() :]
        bodies[int(header.group(1))] = body
    return bodies


def _progress_from_cached(entry: _OCRResult | None, page_count: int) -> _OCRProgress | None:
    """Recover the requested prefix of a complete or partially failed result."""
    if entry is None or not entry.content.page_count:
        return None
    cached = entry.content
    failed = cached.metadata.get("ocr_failed_pages", [])
    if not isinstance(failed, list) or not all(isinstance(page, int) for page in failed):
        return None
    bodies = _cached_page_bodies(entry)
    if bodies is None or any(bodies.get(page) != _failed_placeholder(page) for page in failed):
        return None

    saved_count = entry.content.page_count
    failed_pages = set(failed)
    profiles = _read_page_settings(cached.metadata, saved_count)
    progress = _OCRProgress(page_count, page_settings=profiles)
    spent = cached.metadata.get("ocr_failed_page_attempts")
    if isinstance(spent, int):
        progress.attempts = dict.fromkeys(failed_pages, spent)
    # _merge_pages omits a page whose OCR text was empty.
    progress.pages = {
        page: bodies.get(page, "") for page in range(1, saved_count + 1) if page not in failed_pages
    }
    return progress


# ---------------------------------------------------------------------------
# Image conversion
# ---------------------------------------------------------------------------

def _prepare_image(img: Any, profile: _OCRSettings) -> bytes:
    """Resize image if needed and convert to compressed bytes. Lazy-imports PIL."""
    from PIL import Image as PILImage

    max_dim = profile.image_max_dimension
    width, height = img.size
    if width > max_dim or height > max_dim:
        if width > height:
            new_width = max_dim
            new_height = int(height * (max_dim / width))
        else:
            new_height = max_dim
            new_width = int(width * (max_dim / height))
        logger.debug(f"Resizing image from {width}x{height} to {new_width}x{new_height}")
        img = img.resize((new_width, new_height), PILImage.Resampling.LANCZOS)

    buffer = io.BytesIO()
    if profile.image_format == "jpeg":
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGB")
        img.save(buffer, format="JPEG", quality=profile.jpeg_quality)
    else:
        img.save(buffer, format="PNG", optimize=True)

    return buffer.getvalue()


def _pdf2image() -> Any:
    try:
        import pdf2image
    except ImportError as e:
        raise ExtractionError(
            "pdf2image not installed. Install with: pip install mcp-docs[ocr]\n"
            "Also requires poppler: apt install poppler-utils (Linux) "
            "or brew install poppler (macOS)"
        ) from e
    return pdf2image


def _count_pages(path: Path) -> int:
    """Number of pages to OCR: the PDF's page count, capped at ocr_max_pages.

    Raises:
        ExtractionError: If the PDF cannot be read or has no pages
    """
    pdf2image = _pdf2image()
    try:
        total_pages = pdf2image.pdfinfo_from_path(str(path), timeout=settings.ocr_timeout)["Pages"]
    except Exception as e:
        raise ExtractionError(f"Failed to read PDF info: {e}") from e

    if total_pages == 0:
        raise ExtractionError(f"No pages found in PDF: {path.name}")

    if total_pages > settings.ocr_max_pages:
        logger.warning(
            f"PDF has {total_pages} pages, limiting OCR to first {settings.ocr_max_pages}"
        )
    return int(min(total_pages, settings.ocr_max_pages))


def _page_runs(pages: Iterable[int], batch_size: int) -> Iterator[tuple[int, int]]:
    """Group sorted page numbers into consecutive runs of at most batch_size pages."""
    run: list[int] = []
    for page in pages:
        if run and (page != run[-1] + 1 or len(run) >= batch_size):
            yield run[0], run[-1]
            run = []
        run.append(page)
    if run:
        yield run[0], run[-1]


# Pages that are rendered at a time, before any of them is read
_PAGE_BATCH = 20


def _render_pages(
    path: Path,
    pages: Iterable[int],
    batch_size: int = _PAGE_BATCH,
    *,
    profile: _OCRSettings | None = None,
) -> dict[int, bytes]:
    """
    Render the given 1-based pages to compressed image bytes.

    Renders in batches to limit peak memory: only one batch of raw PIL images
    is held at a time, and the returned JPEG/PNG bytes are much smaller.
    A page that Poppler fails on, times out on or renders to no image is left
    out of the result, and the caller charges it as a failed attempt.
    """
    convert_from_path = _pdf2image().convert_from_path
    profile = profile or _OCRSettings.current()
    images: dict[int, bytes] = {}

    def render(first: int, last: int) -> list[Any] | None:
        """Images of pages first to last, or None if Poppler failed."""
        try:
            # Each page gets the per-page OCR timeout, so a hung Poppler
            # cannot hold the file's cache lock forever.
            return list(
                convert_from_path(
                    str(path),
                    dpi=profile.dpi,
                    first_page=first,
                    last_page=last,
                    fmt="png",
                    timeout=settings.ocr_timeout * (last - first + 1),
                )
            )
        except Exception as e:
            logger.warning(f"Rendering pages {first}-{last} of {path.name} failed: {e}")
            return None

    def prepare(page: int, img: Any) -> None:
        images[page] = _prepare_image(img, profile)
        logger.debug(f"Prepared page {page}: {len(images[page]) / 1024:.1f}KB")

    for first, last in _page_runs(sorted(pages), batch_size):
        pil_images = render(first, last)
        if pil_images is not None and len(pil_images) == last - first + 1:
            for page, img in zip(range(first, last + 1), pil_images, strict=True):
                prepare(page, img)
        elif first < last:
            # Poppler failed or skipped a page, so the images cannot be
            # matched to page numbers. Render the run one page at a time.
            logger.warning(f"Rendering pages {first}-{last} of {path.name} one at a time")
            pil_images = None
            for page in range(first, last + 1):
                pil_images = render(page, page)
                if pil_images:
                    prepare(page, pil_images[0])

        # Free batch memory before next batch
        pil_images = None

    return images


# ---------------------------------------------------------------------------
# OCR extraction
# ---------------------------------------------------------------------------

async def _ocr_pages(
    path: Path,
    pages: Sequence[int],
    profile: _OCRSettings,
    progress: _OCRProgress,
    save: Callable[[], None] = lambda: None,
) -> None:
    """Render and OCR pages using one snapshot of the model and image settings.

    Records each page's text, or the error rendering or reading that page, and
    then calls ``save``, so that an interruption loses only pages in flight.
    """
    client = VisionOCRClient(model=profile.vision_model)
    semaphore = asyncio.Semaphore(settings.ocr_concurrency)

    def record(page: int, outcome: str | VisionOCRError) -> None:
        progress.record(page, outcome, profile)
        save()

    async def ocr_page(page_num: int, image_bytes: bytes) -> None:
        async with semaphore:
            try:
                text = await client.ocr_image(
                    image_bytes, page_num=page_num, image_format=profile.image_format
                )
            except VisionOCRError as e:
                logger.error(f"OCR failed for page {page_num}: {e}")
                record(page_num, e)
            else:
                record(page_num, text)

    try:
        for start in range(0, len(pages), _PAGE_BATCH):
            batch = pages[start : start + _PAGE_BATCH]
            images = _render_pages(path, batch, profile=profile)
            await asyncio.gather(*(ocr_page(n, img) for n, img in images.items()))
            for page in batch:
                if page not in images:
                    # Charge the page so a render that keeps coming back short
                    # cannot keep the document retrying forever.
                    logger.warning(f"Page {page} of {path.name} was not rendered")
                    record(page, VisionOCRError(f"Page {page} was not rendered"))
    finally:
        await client.close()


async def extract_scanned_pdf(path: Path) -> ExtractedContent:
    """
    Extract text from a scanned PDF using vision LLM OCR, in a single pass.

    Pages whose OCR fails are left as ``[OCR failed for page N]`` placeholders
    and listed in ``metadata['ocr_failed_pages']``.

    Args:
        path: Path to scanned PDF

    Returns:
        ExtractedContent with OCR'd text

    Raises:
        IncompleteOCRError: If the endpoint was unavailable for some pages
        ExtractionError: If the PDF cannot be rendered
    """
    logger.info(f"Starting vision LLM OCR for: {path.name}")
    page_count = _count_pages(path)
    progress = _OCRProgress(page_count)
    profile = _OCRSettings.current()
    await _ocr_pages(path, range(1, page_count + 1), profile, progress)
    # An outage is not charged to a page, and says nothing about its text.
    if unavailable := progress.pending(1):
        no_cache = OSError("the OCR cache is not in use")
        raise IncompleteOCRError(path.name, unavailable, page_count, no_cache)
    return progress.to_result(exhausted=False).content


def _all_pages_failed(result: ExtractedContent) -> bool:
    """Whether every page of an OCR result failed.

    Each page whose vision call errored is a ``[OCR failed for page N]``
    placeholder, with its number recorded in ``metadata['ocr_failed_pages']``.
    When every page failed the result text is nothing but placeholders, so it
    must not be accepted as document content or written to the cache.
    """
    page_count = result.page_count or 0
    failed = len(result.metadata.get("ocr_failed_pages", []))
    return page_count > 0 and failed >= page_count


def _max_page_attempts() -> int:
    return max(1, settings.ocr_max_page_attempts)


def _is_final(cached: ExtractedContent) -> bool:
    """Whether a cached result may be served without running OCR again."""
    if not cached.metadata.get("ocr_failed_pages"):
        return True
    # Failed pages are final once they used up the current attempt limit.
    # Older versions cached partial results without a count, and those are
    # resumed, as are results given up on under a lower limit.
    spent = cached.metadata.get("ocr_failed_page_attempts")
    return (
        isinstance(spent, int) and spent >= _max_page_attempts() and not _all_pages_failed(cached)
    )


async def _extract_with_cache(path: Path) -> ExtractedContent:
    """
    Extract a scanned PDF, keeping completed pages across failed attempts.

    A finished result is cached by file metadata. While pages keep failing,
    the completed ones are saved as progress and IncompleteOCRError is raised,
    so the next attempt only sends the remaining pages to the vision endpoint.
    A page is given up on, keeping its placeholder, after ocr_max_page_attempts
    failures charged to it; endpoint outages are not charged.

    By default, keep prior work across model and rendering changes. With
    ocr_refresh_on_settings_change, apply the current page limit and reuse
    only matching pages of results or progress. Legacy settings are unknown.

    Blocks while another extraction of the same file, in this process or
    another, is running; callers run this on its own loop in a worker thread.

    Raises:
        IncompleteOCRError: If pages failed and can still be retried
        ExtractionError: If the PDF cannot be rendered
    """
    if not settings.ocr_cache_enabled:
        # Without a cache there is nowhere to keep progress or attempt counts,
        # so a single pass decides the result, failed pages included.
        return await extract_scanned_pdf(path)

    cache_key = _get_cache_key(path)
    # Concurrent extractions of one file would start from the same progress
    # and overwrite each other's results, so they take turns. The lock is
    # released if its holder dies, and the holder's rendering and OCR are
    # bounded by the per-page timeout, so the wait needs no limit of its own.
    with file_lock(_get_cache_path(cache_key), timeout=math.inf):
        return await _resume_ocr(path, cache_key)


async def _resume_ocr(path: Path, cache_key: str) -> ExtractedContent:
    """Body of _extract_with_cache, run while holding the file's cache lock."""
    profile = _OCRSettings.current()
    refresh = settings.ocr_refresh_on_settings_change
    page_limit = settings.ocr_max_pages
    cached = _load_from_cache(cache_key)
    if cached is not None and _is_final(cached.content):
        if not refresh:
            return cached.content
        if cached.covers(page_limit):
            if _OCRSettings.from_saved(cached.content.metadata.get("ocr_settings")) == profile:
                return cached.content
        elif (cached.content.page_count or 0) > page_limit:
            # Serve a matching shorter prefix without discarding the rest.
            prefix = _progress_from_cached(cached, page_limit)
            if prefix is not None:
                prefix.keep_matching(profile)
                if not prefix.pending(_max_page_attempts()):
                    return prefix.to_result(exhausted=True).content

    logger.info(f"Starting vision LLM OCR for: {path.name}")
    page_count = _count_pages(path)
    previous = _progress_from_cached(cached, page_count)
    saved = _load_progress(cache_key, page_count)
    progress = saved or _progress_from_cached(cached, page_count) or _OCRProgress(page_count)
    if refresh:
        progress.keep_matching(profile)
    if previous is not None:
        # An interrupted refresh for a different model can coexist with a
        # still-useful result. Prefer newer matching progress when both exist.
        for page in previous.pages.keys() - progress.pages.keys():
            text, used = previous.pages[page], previous.page_settings.get(page)
            if refresh and used == profile:
                progress.record(page, text, profile)
            else:
                progress.former.setdefault(page, (text, used))
    if not refresh:
        progress = progress.with_former()

    max_attempts = _max_page_attempts()
    pending = progress.pending(max_attempts)
    if pending:

        def save() -> None:
            try:
                _save_progress(cache_key, progress)
            except OSError as e:  # Reported below if it lasts.
                logger.warning(f"Failed to save OCR progress {cache_key[:12]}...: {e}")

        await _ocr_pages(path, pending, profile, progress, save)

    remaining = progress.pending(max_attempts)
    if remaining:
        try:
            _save_progress(cache_key, progress)
        except OSError as e:
            logger.error(f"Failed to save OCR progress {cache_key[:12]}...: {e}")
            raise IncompleteOCRError(path.name, remaining, page_count, e) from e
        raise IncompleteOCRError(path.name, remaining, page_count)

    # Pages that a refresh could not read keep the text they had. The progress
    # has it apart, and so remembers that they are out of attempts.
    published = progress.with_former()
    entry = published.to_result(exhausted=True, page_limit=page_limit)
    result = entry.content
    # Do not cache a result in which every page failed: it is never accepted
    # as document content, and serving it from the cache would stop OCR from
    # being retried until the file's mtime changes.
    has_later_pages = progress.saved_page_count > page_count
    unread = [page for page in range(1, page_count + 1) if page not in progress.pages]
    if len(unread) == page_count:
        # Nor may the attempts stop a retry. Text that only the progress has is kept.
        for page in unread:
            progress.attempts.pop(page, None)
        cached_pages = previous.pages if previous else {}
        if not has_later_pages and published.pages.items() <= cached_pages.items():
            _remove_progress(cache_key)
            return result
    elif _save_to_cache(cache_key, entry) and not unread and not has_later_pages:
        _remove_progress(cache_key)
        return result
    # Preserve work outside the requested prefix. If the result was not cached, the next
    # attempt caches it without sending any page again, and if pages were
    # given up on, a raised attempt limit resumes them from here instead of
    # parsing page text back out of the merged result.
    try:
        _save_progress(cache_key, progress)
    except OSError as e:
        logger.error(f"Failed to save OCR progress {cache_key[:12]}...: {e}")
    return result


def cached_text(path: Path) -> ExtractedContent | None:
    """What OCR has read from a file before, if that is finished. It needs no endpoint."""
    entry = _load_from_cache(_get_cache_key(path)) if settings.ocr_cache_enabled else None
    return entry.content if entry is not None and _is_final(entry.content) else None


def extract_scanned_pdf_sync(path: Path) -> ExtractedContent:
    """
    Synchronous entry point for scanned PDF extraction.

    Blocks the calling thread until OCR finishes. Async callers must run
    extraction on a worker thread (as the indexer and processing queue do)
    rather than on their event loop.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # No loop in this thread, the normal case on an extraction worker.
        return asyncio.run(_extract_with_cache(path))

    # asyncio.run() cannot nest inside a running loop, so OCR gets its own
    # thread. The caller's loop still waits on .result() until OCR finishes.
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, _extract_with_cache(path)).result()


def _merge_pages(page_texts: Sequence[str | None]) -> tuple[str, list[int]]:
    """Merge pages and retain real header offsets without duplicating the text."""
    if not page_texts:
        return "", []

    if len(page_texts) == 1:
        return (page_texts[0] or "").strip(), []

    parts = []
    starts = []
    offset = 0
    for i, text in enumerate(page_texts, 1):
        stripped = (text or "").strip()
        if stripped:
            starts.append(offset)
            parts.append(f"--- Page {i} ---\n\n{stripped}")
            offset += len(parts[-1]) + 2  # separator before the next nonempty page

    return "\n\n".join(parts), starts
