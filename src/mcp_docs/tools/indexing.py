"""Document indexing operations.

Tools:
- index_document: Index a single document for search
- index_all_documents: Index all extracted documents
- get_embedding_status: Inspect the embedding configuration and index generations
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vector_core import (
    EmbeddingClient,
    QdrantStorage,
    list_embedding_generations,
    parse_uuid_or_none,
)
from vector_core.errors import ErrorCode, error_response

from mcp_docs.app import mcp
from mcp_docs.models import DocumentType, ExtractionStatus, SourceChangedError
from mcp_docs.settings import settings
from mcp_docs.singletons import get_document_indexer, get_document_store

logger = logging.getLogger(__name__)

# index_document extracts on its own bounded pool, so a burst of requests runs
# no more extractions (and OCR passes) at once than the processing queue does.
_extraction_pool = ThreadPoolExecutor(
    max_workers=settings.max_workers,
    thread_name_prefix="doc-index-",
)


@mcp.tool()
async def index_document(document_id: str) -> dict:
    """
    Index a single document for search.

    The document must already be extracted or indexed
    (extraction_status=extracted or indexed).
    Creates dense and sparse vectors for hybrid search.

    Args:
        document_id: Document UUID string

    Returns:
        Indexing result with points count, or error dict
    """
    uuid = parse_uuid_or_none(document_id)
    if uuid is None:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid document ID: {document_id}")

    store = get_document_store()
    document = store.read(uuid)

    if document is None:
        return error_response(ErrorCode.NOT_FOUND, f"Document not found: {document_id}")

    indexable_statuses = {ExtractionStatus.EXTRACTED, ExtractionStatus.INDEXED}
    if document.extraction_status not in indexable_statuses:
        return error_response(
            ErrorCode.CONFLICT,
            f"Document not ready for indexing (status: {document.extraction_status}). "
            "Wait for extraction to complete, or call wait_for_document first.",
        )

    try:
        indexer = await get_document_indexer()

        # Re-extract content for indexing (not stored in DB)
        from mcp_docs.extraction.extractor import extract_content

        path = Path(document.path)
        if not path.exists():
            return error_response(
                ErrorCode.FILE_NOT_FOUND,
                f"Document file not found: {document.path}",
            )

        # Other requests run while extraction is on a worker thread, so the
        # indexer rechecks the registration and file before publishing.
        extracted = await asyncio.get_running_loop().run_in_executor(
            _extraction_pool, extract_content, path, DocumentType(document.doc_type)
        )
        points = await indexer.index_document(
            uuid, extracted.text, expected_content_hash=document.content_hash
        )

        # Update status
        store.update(uuid, extraction_status=ExtractionStatus.INDEXED)

        return {
            "success": True,
            "document_id": document_id,
            "points_indexed": points,
            "status": "indexed",
        }
    except SourceChangedError as e:
        logger.warning(f"Failed to index document {document_id}: {e}")
        return error_response(ErrorCode.CONFLICT, f"Indexing failed: {e}")
    except Exception as e:
        logger.error(f"Failed to index document {document_id}: {e}")
        return error_response(ErrorCode.INTERNAL_ERROR, f"Indexing failed: {e}")


@mcp.tool()
async def index_all_documents(force: bool = False) -> dict:
    """
    Index extracted and previously indexed documents from available source files.

    Uses two-pass indexing:
    1. Collect tokens from all documents for vocabulary training
    2. Generate embeddings and sparse vectors for each document

    Args:
        force: If True, reindex all documents. If False, index new/changed
            documents and old source layouts, skipping matching current layouts.

    Returns:
        Indexing counts, errors and unavailable_sources (document IDs and paths).
        Missing originals keep their retained searchable index unchanged.
    """
    try:
        indexer = await get_document_indexer()
        result = await indexer.index_all(force=force)
        return result
    except Exception as e:
        logger.error(f"Failed to index documents: {e}")
        return error_response(ErrorCode.INTERNAL_ERROR, f"Indexing failed: {e}")


@mcp.tool()
async def get_embedding_status() -> dict:
    """
    Inspect the embedding configuration and the index's generations.

    Read-only: never contacts the embedding backend, migrates or writes.

    Returns:
        Configured embedding settings, document_fingerprint (null when embedding_dim
        is 0), generations, and matches_active: True if the active generation holds
        the configured embedding space, False if a migration is needed, null if
        unknown (no readable active generation, or embedding_dim is 0).
    """
    try:
        logical_name = settings.collection_name
        if not logical_name:
            return error_response(ErrorCode.INVALID_INPUT, "VECTOR_COLLECTION_NAME is not set")

        identity = None
        if settings.embedding_dim > 0:
            async with EmbeddingClient.from_settings(settings) as embedder:
                identity = embedder.configured_identity()

        storage = QdrantStorage(embedding_dim=settings.embedding_dim)
        try:
            generations = await list_embedding_generations(storage, logical_name)
        finally:
            await storage.close()

        active = next((g for g in generations if g.active), None)
        matches_active = None
        if identity is not None and active is not None and active.identity is not None:
            matches_active = active.state == "ready" and active.identity.matches_document_space(
                identity
            )

        return {
            "active_embedding_profile": settings.active_embedding_profile,
            "embedding_model": settings.embedding_model,
            "embedding_dim": settings.embedding_dim,
            "embedding_input_encoding": settings.embedding_input_encoding,
            "embedding_cache_namespace": settings.embedding_cache_namespace,
            "embedding_auto_migrate": settings.embedding_auto_migrate,
            "embedding_inline_migration_max_points": (
                settings.embedding_inline_migration_max_points
            ),
            "logical_collection_name": logical_name,
            "document_fingerprint": identity.document_fingerprint if identity else None,
            "matches_active": matches_active,
            "generations": [
                {
                    "collection": g.collection,
                    "active": g.active,
                    "state": g.state,
                    "epoch": g.epoch,
                    "model": g.identity.model if g.identity else None,
                    "dimension": g.identity.dimension if g.identity else None,
                    "document_fingerprint": g.identity.document_fingerprint if g.identity else None,
                    "points": g.points,
                    "copied_sources": g.copied_sources,
                    "total_sources": g.total_sources,
                    "previous_collection": g.previous_collection,
                    "updated_at": g.updated_at,
                }
                for g in generations
            ],
        }
    except Exception as e:
        logger.error(f"Failed to get embedding status: {e}")
        return error_response(ErrorCode.INTERNAL_ERROR, f"Embedding status failed: {e}")
