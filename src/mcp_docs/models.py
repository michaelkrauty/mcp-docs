"""Data models for mcp-docs."""

from datetime import datetime
from enum import Enum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    # A CLI process typically needs just one or two of these schemas.
    model_config = ConfigDict(defer_build=True)


class DocumentType(str, Enum):
    """Supported document types."""

    PDF = "pdf"
    DOCX = "docx"
    DOC = "doc"
    PPTX = "pptx"
    PPT = "ppt"
    TXT = "txt"
    MD = "md"
    HTML = "html"
    RTF = "rtf"
    ODT = "odt"
    XLSX = "xlsx"
    CSV = "csv"
    EPUB = "epub"
    XML = "xml"
    IPYNB = "ipynb"
    IMAGE = "image"
    UNKNOWN = "unknown"

    @classmethod
    def from_extension(cls, ext: str) -> "DocumentType":
        """Get DocumentType from file extension."""
        ext = ext.lower().lstrip(".")
        mapping = {
            "pdf": cls.PDF,
            "docx": cls.DOCX,
            "doc": cls.DOC,
            "pptx": cls.PPTX,
            "ppt": cls.PPT,
            "txt": cls.TXT,
            "md": cls.MD,
            "markdown": cls.MD,
            "html": cls.HTML,
            "htm": cls.HTML,
            "rtf": cls.RTF,
            "odt": cls.ODT,
            "xlsx": cls.XLSX,
            "xls": cls.XLSX,
            "csv": cls.CSV,
            "epub": cls.EPUB,
            "xml": cls.XML,
            "ipynb": cls.IPYNB,
            "png": cls.IMAGE,
            "jpg": cls.IMAGE,
            "jpeg": cls.IMAGE,
            "webp": cls.IMAGE,
        }
        return mapping.get(ext, cls.UNKNOWN)


class DocumentStatus(str, Enum):
    """Document status relative to filesystem."""

    ACTIVE = "active"  # Path exists AND hash matches
    MODIFIED = "modified"  # Path exists BUT hash differs
    RELOCATED = "relocated"  # Found at different path (same hash)
    DELETED = "deleted"  # Not found anywhere


class ExtractionStatus(str, Enum):
    """Document extraction/processing status."""

    QUEUED = "queued"  # Waiting for processing
    PROCESSING = "processing"  # Currently being processed
    EXTRACTED = "extracted"  # Successfully extracted
    INDEXED = "indexed"  # Extracted and indexed
    FAILED = "failed"  # Extraction failed
    CANCELLED = "cancelled"  # Processing cancelled before completion


class DocumentError(Exception):
    """Base exception for document operations."""

    pass


class DocumentNotFoundError(DocumentError):
    """Document not found by ID or hash."""

    pass


class ExtractionError(DocumentError):
    """Document content extraction failed."""

    pass


class IndexDeletionError(DocumentError):
    """A document is, or may be, still in the index, as its removal failed."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"Could not remove the document from the index: {reason}")


class SourceChangedError(ExtractionError):
    """A document's source or registration changed while it was being indexed."""


def table_coverage(count: int) -> dict:
    if not count:
        return {}
    return {
        "profiled_tables": count,
        "coverage": "Large tables are searchable by profile and sample rows only; "
        "open the original file for all rows.",
    }


class Document(_Model):
    """
    Registered document with metadata.

    Primary identifier is content_hash (SHA-256), not path.
    Path is a hint that may change (document relocated).
    """

    model_config = {"use_enum_values": True}

    id: UUID
    content_hash: str  # SHA-256 of file content
    path: str  # Current/last known path
    filename: str
    doc_type: DocumentType
    title: str | None
    size_bytes: int
    page_count: int | None
    word_count: int | None
    profiled_tables: int = 0
    tags: list[str]
    document_root: str | None  # Root path this was scanned from
    status: DocumentStatus
    extraction_status: ExtractionStatus
    extraction_error: str | None
    indexed_at: datetime
    last_verified: datetime | None
    created_at: datetime

    def requires_visuals(self, extraction_method: str = "") -> bool:
        """Whether a summary alone would leave the document without searchable content.

        Backfills only know the stored word count, not the extraction method.
        """
        return self.doc_type == DocumentType.IMAGE or (
            self.doc_type == DocumentType.PDF
            and self.word_count == 0
            and extraction_method in {"", "visual_only", "empty"}
        )

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization (backward compatibility)."""
        return self.model_dump(mode="json", exclude={"profiled_tables"}) | table_coverage(
            self.profiled_tables
        )


class DocumentSummary(_Model):
    """Lightweight document summary for listings."""

    model_config = {"use_enum_values": True}

    id: UUID
    path: str
    content_hash: str
    filename: str
    doc_type: DocumentType
    title: str | None
    size_bytes: int
    tags: list[str]
    status: DocumentStatus
    extraction_status: ExtractionStatus
    indexed_at: datetime

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization (backward compatibility)."""
        return self.model_dump(mode="json")


class DocumentChunk(_Model):
    """A chunk of extracted document content for indexing."""

    document_id: UUID
    chunk_index: int
    content: str
    section_title: str | None
    char_start: int
    char_end: int


class DocumentRoot(_Model):
    """A root directory for document scanning."""

    path: str
    added_at: datetime
    last_scanned: datetime | None
    file_count: int
    name: str | None = None
    recursive: bool = True
    enabled: bool = True

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization. A root is identified by its path."""
        return {"id": self.path, **self.model_dump(mode="json")}


class ExtractedContent(_Model):
    """Result of document content extraction."""

    text: str
    title: str | None
    page_count: int | None
    # Where each page begins in the text of a PDF, or empty if that cannot be told
    page_starts: list[int] | None = None
    word_count: int  # Without what was entered on a PDF, as a scan can have that, too
    profiled_tables: int = 0
    metadata: dict = Field(default_factory=dict)
    # Pages of a PDF that seems to be scanned, but that OCR has not read
    unread_pages: list[int] = Field(default_factory=list)
    # How the text was obtained, when it matters to visual indexing:
    # "text", "ocr", "visual_only", "empty" or "image". Empty means unknown.
    extraction_method: str = ""
