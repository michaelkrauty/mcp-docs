"""Page images and standalone images for image-capable embedding profiles.

Everything here is synchronous and CPU or disk bound; the indexer runs it in a
worker thread, outside the collection write lock.
"""

from __future__ import annotations

import io
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from vector_core.embeddings.media import MediaStore, NormalizedImage, normalize_image

from mcp_docs.extraction.ocr import _page_runs, _pdf2image
from mcp_docs.extraction.pdf import pdf_pages
from mcp_docs.models import Document, DocumentType
from mcp_docs.settings import settings

if TYPE_CHECKING:
    from pypdf import PdfReader

logger = logging.getLogger(__name__)

# Extraction methods that mean the PDF has no usable text layer.
SCANNED_METHODS = frozenset({"ocr", "visual_only", "empty"})
# Below this many words per page a PDF is mostly pictures.
MIN_WORDS_PER_PAGE = 10
RENDER_BATCH_PAGES = 20


def media_store() -> MediaStore:
    """The shared, persistent store that visual points reference by digest."""
    return MediaStore()


def normalize(source: bytes | Path) -> NormalizedImage:
    """Normalize an image with the active profile's preprocessing settings."""
    return normalize_image(
        source,
        max_pixels=settings.embedding_media_max_pixels,
        max_dimension=settings.embedding_media_max_dimension,
        fmt=settings.embedding_media_format,
        jpeg_quality=settings.embedding_media_jpeg_quality,
    )


@contextmanager
def _open_pdf(path: Path) -> Iterator[PdfReader]:
    """Read a PDF, raising a ValueError if it is damaged or needs a password."""
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(path)
        # Encryption that only restricts printing or editing opens with an empty password.
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError(f"PDF needs a password: {path}")
        yield reader
    except PdfReadError as e:
        raise ValueError(f"Cannot read PDF {path}: {e}") from e


def pdf_page_count(path: Path) -> int:
    with _open_pdf(path) as reader:
        return len(pdf_pages(reader))


def _has_embedded_images(path: Path, pages: int) -> bool:
    from pypdf.errors import PdfReadError

    with _open_pdf(path) as reader:
        for index, page in enumerate(pdf_pages(reader)[:pages]):
            try:
                # Lists image XObjects without decoding them.
                if len(page.images):
                    return True
            except PdfReadError:
                raise
            except Exception as e:
                logger.debug(f"Could not list images on page {index + 1} of {path.name}: {e}")
    return False


def select_pdf_pages(path: Path, document: Document, extraction_method: str = "") -> list[int]:
    """Leading pages to embed as images under the ``visual_pages`` policy."""
    if settings.visual_pages == "off" or settings.visual_max_pages == 0:
        return []
    if settings.scanned_pdf_mode == "ocr" and extraction_method in SCANNED_METHODS:
        return []
    page_count = document.page_count if document.page_count is not None else pdf_page_count(path)
    pages = list(range(1, min(page_count, settings.visual_max_pages) + 1))
    if pages and settings.scanned_pdf_mode == "ocr":
        if not extraction_method:
            # Backfills lack the extraction method. The registered word count
            # may include OCR, so check the original text layer instead.
            with _open_pdf(path) as reader:
                present = pdf_pages(reader)[: len(pages)]
                words = sum(len((page.extract_text() or "").split()) for page in present)
                pages = pages[: len(present)]
            if words < MIN_WORDS_PER_PAGE * len(pages):
                return []
    if not pages or settings.visual_pages == "all":
        return pages
    if extraction_method in SCANNED_METHODS:
        return pages
    if (document.word_count or 0) < MIN_WORDS_PER_PAGE * page_count:
        return pages
    return pages if _has_embedded_images(path, len(pages)) else []


def render_pdf_pages(path: Path, pages: list[int]) -> list[tuple[int, NormalizedImage]]:
    """Render and normalize the given 1-based pages, a bounded run at a time."""
    convert_from_path = _pdf2image().convert_from_path
    rendered: list[tuple[int, NormalizedImage]] = []

    def render(first: int, last: int) -> bool:
        images = []
        try:
            images = convert_from_path(
                str(path),
                dpi=settings.visual_dpi,
                first_page=first,
                last_page=last,
                fmt="png",
                timeout=settings.ocr_timeout * (last - first + 1),
            )
            if len(images) != last - first + 1:
                return False
            batch = []
            for page, image in zip(range(first, last + 1), images, strict=True):
                with io.BytesIO() as buffer:
                    image.save(buffer, "PNG")
                    batch.append((page, normalize(buffer.getvalue())))
            rendered.extend(batch)
            return True
        except Exception as e:
            logger.warning("Rendering pages %s-%s of %s failed: %s", first, last, path.name, e)
            return False
        finally:
            for image in images:
                image.close()

    for first, last in _page_runs(sorted(pages), RENDER_BATCH_PAGES):
        if not render(first, last) and first < last:
            for page in range(first, last + 1):
                render(page, page)
    return rendered


def visual_pages(document: Document, extraction_method: str = "") -> list[int]:
    """Pages of a document that get visual points under the current policy."""
    if document.doc_type == DocumentType.IMAGE:
        return [1]
    if document.doc_type != DocumentType.PDF:
        return []
    return select_pdf_pages(Path(document.path), document, extraction_method)


def render_visuals(document: Document, pages: list[int]) -> list[tuple[int, NormalizedImage]]:
    """Normalized images of the given pages, read from the registered source."""
    path = Path(document.path)
    if not pages:
        return []
    if document.doc_type == DocumentType.IMAGE:
        return [(1, normalize(path))]
    return render_pdf_pages(path, pages)


def render_page(document: Document, page: int) -> NormalizedImage | None:
    """One page image straight from the source, or None when out of range."""
    if page < 1:
        raise ValueError("Page number must be at least 1")
    path = Path(document.path)
    if document.doc_type == DocumentType.IMAGE:
        return normalize(path) if page == 1 else None
    if document.doc_type != DocumentType.PDF or page > pdf_page_count(path):
        return None
    rendered = render_pdf_pages(path, [page])
    if not rendered:
        raise ValueError(f"Failed to render page {page} of {path}")
    return rendered[0][1]
