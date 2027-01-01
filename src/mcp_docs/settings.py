"""Configuration for mcp-docs."""

import os
import tomllib
from contextvars import ContextVar
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict
from vector_core.settings import VectorCoreSettingsMixin
from vector_core.settings import settings as vector_settings


def _config_values() -> dict[str, Any]:
    override = os.environ.get("DOCS_CONFIG")
    if override == "":
        return {}
    config_dir = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    path = (
        Path(override).expanduser() if override is not None else config_dir / "mcp-docs/config.toml"
    )
    try:
        with path.open("rb") as config_file:
            values = tomllib.load(config_file)
            if "collection_name" in values:
                values["configured_collection"] = values.pop("collection_name")
            return values
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Invalid TOML in {path}: {exc}") from exc
    except FileNotFoundError:
        if override is not None:
            raise
        return {}


collection_override: ContextVar[str | None] = ContextVar("collection_override", default=None)


class DocsSettings(VectorCoreSettingsMixin, BaseSettings):
    """Docs-specific settings.

    Inherits vector-core settings (embedding_url, qdrant_url, etc.) via mixin.
    """

    model_config = SettingsConfigDict(env_prefix="DOCS_")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[Any, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
            _config_values,
        )

    # Selects this server's override in the [servers] table of embedding.toml.
    embedding_service_name: ClassVar[str | None] = "mcp-docs"

    configured_collection: str = ""

    @property
    def collection_name(self) -> str:
        """Keep the service's vector collection dynamic across profile reloads."""
        for value in (
            collection_override.get(),
            os.environ.get("VECTOR_COLLECTION_NAME"),
            os.environ.get("DOCS_COLLECTION_NAME"),
            self.configured_collection,
        ):
            if value and value.strip():
                return value.strip()
        return ""

    # OCR settings (for scanned/image-based PDFs)
    # OCR is attempted automatically when markitdown extraction yields insufficient text.
    # Set ocr_vision_url to an OpenAI-compatible vision endpoint to enable OCR.
    # Leave empty to disable OCR (scanned PDFs will return empty/minimal text).
    ocr_vision_url: str = ""  # OpenAI-compatible vision endpoint (e.g. http://localhost:8080)
    ocr_vision_model: str = ""  # Vision model name (empty = let endpoint decide)
    ocr_dpi: int = 300  # DPI for PDF page rendering
    ocr_timeout: int = 180  # Per-page timeout in seconds
    ocr_max_pages: int = 200  # Maximum pages to OCR per document
    ocr_image_max_dimension: int = 1536  # Max image width/height for vision model
    ocr_image_format: str = "jpeg"  # Image format: jpeg (smaller) or png (lossless)
    ocr_jpeg_quality: int = 90  # JPEG quality (1-100) if using jpeg format
    ocr_cache_enabled: bool = True  # Cache OCR results and page progress by file metadata
    ocr_refresh_on_settings_change: bool = False  # Refresh mismatched or unknown OCR on extraction
    ocr_max_page_attempts: int = 3  # Failed OCR attempts charged to a page before giving up on it
    ocr_concurrency: int = 4  # Max concurrent OCR page requests

    # Visual page indexing (needs an image-capable embedding profile).
    # off: never embed PDF pages; auto: only scanned, image-bearing or text-thin
    # PDFs; all: every PDF. Standalone images are always embedded.
    visual_pages: Literal["off", "auto", "all"] = "auto"
    visual_max_pages: Annotated[int, Field(ge=0)] = 20  # Leading pages embedded per PDF
    visual_dpi: Annotated[int, Field(ge=50, le=300)] = 110  # Page render resolution
    # Scanned PDFs: ocr (text only), visual (page images only, no OCR) or both.
    scanned_pdf_mode: Literal["ocr", "visual", "both"] = "both"

    # Chunking thresholds
    table_max_chars: Annotated[int, Field(ge=0)] = 1_000_000
    max_chunk_chars: int = 80000  # ~20k tokens
    chunk_overlap_chars: int = 500  # Overlap between chunks

    # Processing
    max_workers: int = 2  # Background processing workers
    # Shell patterns for files that scans leave out, for paths relative to the root
    scan_exclude: list[str] = []

    # Tags
    max_tags_per_document: int = 20
    max_tag_length: int = 50

    # Derived paths (not in vector-core mixin)
    @property
    def docs_db_path(self) -> Path:
        """Path to documents database."""
        return vector_settings.shared_data_dir / "documents.db"

    @property
    def facts_db_path(self) -> Path:
        """Path to facts database (shared with mcp-notes)."""
        return vector_settings.shared_data_dir / "facts.db"


settings = DocsSettings()


def validate_collection_name() -> None:
    """
    Validate that a nonblank collection name is configured.

    Unlike mcp-notes (which can generate from ~/notes path),
    mcp-docs has no single path and requires explicit collection name.

    Raises:
        RuntimeError: If collection name not set
    """
    if not settings.collection_name:
        raise RuntimeError(
            "Set VECTOR_COLLECTION_NAME, collection_name in config.toml, "
            "or --collection NAME to select a document collection."
        )
