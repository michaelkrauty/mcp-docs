"""Content extraction dispatcher."""

import logging
from pathlib import Path

from mcp_docs.extraction.notebook import extract_ipynb
from mcp_docs.extraction.ocr import IncompleteOCRError
from mcp_docs.extraction.office import (
    extract_doc,
    extract_docx,
    extract_ppt,
    extract_pptx,
    extract_xlsx,
)
from mcp_docs.extraction.pdf import add_entries, add_ocr, extract_pdf
from mcp_docs.extraction.text import (
    extract_csv,
    extract_epub,
    extract_html,
    extract_markdown,
    extract_rtf,
    extract_text,
    extract_xml,
)
from mcp_docs.models import DocumentType, ExtractedContent, ExtractionError
from mcp_docs.settings import settings

logger = logging.getLogger(__name__)


class ContentExtractor:
    """
    Extracts content from documents based on their type.

    For PDFs, tries markitdown extraction first (fast, local). If the result
    has insufficient text (likely a scanned/image-based PDF), falls back to
    vision LLM OCR when configured.
    """

    def extract(self, path: Path, doc_type: DocumentType | None = None) -> ExtractedContent:
        """
        Extract content from a document.

        Args:
            path: Path to the document
            doc_type: Document type (auto-detected if not provided)

        Returns:
            ExtractedContent with text, metadata, and statistics

        Raises:
            ExtractionError: If extraction fails or document is unsupported
            FileNotFoundError: If path does not exist
        """
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        # Auto-detect type if not provided
        if doc_type is None:
            doc_type = DocumentType.from_extension(path.suffix)

        # Route to appropriate extractor
        if doc_type == DocumentType.PDF:
            content = self._extract_pdf(path)
            content.text, content.page_starts = add_entries(
                path, content.text, content.page_starts or []
            )
            return content
        elif doc_type == DocumentType.DOCX:
            return extract_docx(path)
        elif doc_type == DocumentType.DOC:
            return extract_doc(path)
        elif doc_type == DocumentType.PPTX:
            return extract_pptx(path)
        elif doc_type == DocumentType.PPT:
            return extract_ppt(path)
        elif doc_type == DocumentType.TXT:
            return extract_text(path)
        elif doc_type in (DocumentType.MD,):
            return extract_markdown(path)
        elif doc_type == DocumentType.RTF:
            return extract_rtf(path)
        elif doc_type == DocumentType.HTML:
            return extract_html(path)
        elif doc_type == DocumentType.XLSX:
            return extract_xlsx(path)
        elif doc_type == DocumentType.CSV:
            return extract_csv(path)
        elif doc_type == DocumentType.EPUB:
            return extract_epub(path)
        elif doc_type == DocumentType.XML:
            return extract_xml(path)
        elif doc_type == DocumentType.IPYNB:
            return extract_ipynb(path)
        elif doc_type == DocumentType.IMAGE:
            return _extract_image(path)
        elif doc_type == DocumentType.ODT:
            raise ExtractionError(
                f"ODT format not directly supported: {path.name}. Please convert to DOCX format."
            )
        elif doc_type == DocumentType.UNKNOWN:
            # Preserve content sniffing for documents without a known extension.
            return extract_text(path, sniff_format=True)
        else:
            raise ExtractionError(f"Unsupported document type: {doc_type.value}")

    def _extract_pdf(self, path: Path) -> ExtractedContent:
        """
        Extract what is printed on the pages of a PDF, with OCR if it was scanned.

        Strategy:
        1. Read the text in the file: fast, local, no deps
        2. If there are few words, attempt vision LLM OCR, or use what it has
           read from the file before
        3. If OCR unavailable/fails, return the words there are, unless OCR
           pages are still being retried (IncompleteOCRError propagates)

        Args:
            path: Path to the PDF file

        Returns:
            ExtractedContent
        """
        # 1. Always try the text in the file first
        result = extract_pdf(path)
        if not result.unread_pages:
            result.extraction_method = "text"
            return result

        # Page images can stand in for OCR under an image-capable profile.
        visual = (
            "image" in settings.embedding_modalities
            and settings.scanned_pdf_mode != "ocr"
            and settings.visual_pages != "off"
            and settings.visual_max_pages > 0
        )
        if visual and settings.scanned_pdf_mode == "visual":
            logger.info(f"Thin text for {path.name}; indexing page images instead of OCR")
            result.extraction_method = "visual_only"
            result.unread_pages = []
            return result

        # 2. Insufficient text, likely scanned. Try OCR.
        logger.info(f"Few words on {result.page_count} pages of {path.name}, attempting OCR")

        from mcp_docs.extraction.ocr import (
            _all_pages_failed,
            cached_text,
            extract_scanned_pdf_sync,
        )

        def without_ocr(problem: str) -> ExtractedContent:
            """The few words there are, or none if page images are indexed."""
            if not result.text.strip():
                if visual:
                    result.extraction_method = "empty"
                elif entries := add_entries(path, "", [])[0]:
                    result.word_count = len(entries.split())  # Nothing else can be found.
                else:
                    raise ExtractionError(f"No text could be extracted from {path.name}{problem}")
            return result

        ocr_result = None if settings.ocr_vision_url else cached_text(path)
        if not settings.ocr_vision_url and ocr_result is None:
            logger.warning(f"DOCS_OCR_VISION_URL is not set, so OCR cannot read {path.name}")
            return without_ocr(
                ". The PDF may be scanned/image-based. "
                "Set DOCS_OCR_VISION_URL to an OpenAI-compatible vision endpoint "
                "and install mcp-docs[ocr] to enable OCR for scanned PDFs."
            )

        try:
            ocr_result = ocr_result or extract_scanned_pdf_sync(path)
        except IncompleteOCRError:
            # Failed pages will be retried on the next attempt. Returning the few
            # words of the file here would record them as the final content.
            raise
        except Exception as e:
            logger.warning(f"OCR fallback failed for {path.name}: {e}")
            return without_ocr(
                f" and OCR fallback failed: {e}. "
                "The PDF may be scanned/image-based. Check that your vision endpoint "
                f"({settings.ocr_vision_url}) is running and mcp-docs[ocr] is installed."
            )

        # Discard an OCR result whose every page failed. Each failed page is a
        # "[OCR failed for page N]" placeholder, so the result's word_count is
        # non-zero and would otherwise beat the few words of the file and be
        # indexed as the document body. OCR ran without error here, so this is a
        # deliberate rejection, not a fallback failure.
        if _all_pages_failed(ocr_result):
            logger.warning(
                f"OCR failed for every page of {path.name}; discarding placeholder result"
            )
            return without_ocr(
                ": the file has no usable text and OCR failed for every page. The PDF may be "
                "scanned/image-based; check that the vision endpoint "
                f"({settings.ocr_vision_url}) is reachable and mcp-docs[ocr] is installed."
            )

        return add_ocr(result, ocr_result)


def _extract_image(path: Path) -> ExtractedContent:
    """Validate a standalone image; its searchable content is its page visual."""
    try:
        from PIL import Image
    except ImportError as e:
        raise ExtractionError(
            f"Image documents need Pillow: install mcp-docs[media] to index {path.name}"
        ) from e
    try:
        with Image.open(path) as image:
            width, height = image.size
            mime = Image.MIME.get(image.format or "", "application/octet-stream")
            image.verify()
    except (OSError, SyntaxError, ValueError) as e:
        raise ExtractionError(f"Cannot read image {path.name}: {e}") from e
    return ExtractedContent(
        text=path.stem,
        title=None,
        page_count=1,
        word_count=0,
        metadata={"width": width, "height": height, "mime": mime},
        extraction_method="image",
    )


def extract_content(path: Path, doc_type: DocumentType | None = None) -> ExtractedContent:
    """
    Convenience function to extract content from a document.

    Args:
        path: Path to the document
        doc_type: Document type (auto-detected if not provided)

    Returns:
        ExtractedContent with text, metadata, and statistics

    Raises:
        ExtractionError: If extraction fails
    """
    extractor = ContentExtractor()
    return extractor.extract(path, doc_type)
