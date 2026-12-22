"""Indexing operations and embedding status."""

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

from mcp_docs.models import DocumentType, ExtractionStatus, SourceChangedError
from mcp_docs.ops._common import DEFAULT_DEPS, Deps
from mcp_docs.settings import settings

logger = logging.getLogger(__name__)

# index_document extracts on its own bounded pool, so a burst of requests runs
# no more extractions (and OCR passes) at once than the processing queue does.
# Created on first use, so commands that never index start no threads.
_extraction_pool: ThreadPoolExecutor | None = None


def _get_extraction_pool() -> ThreadPoolExecutor:
    global _extraction_pool  # noqa: PLW0603
    if _extraction_pool is None:
        _extraction_pool = ThreadPoolExecutor(
            max_workers=settings.max_workers, thread_name_prefix="doc-index-"
        )
    return _extraction_pool


def shutdown_extraction_pool() -> None:
    """Release the extraction pool's threads; the next index_document recreates it."""
    global _extraction_pool  # noqa: PLW0603
    pool, _extraction_pool = _extraction_pool, None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


async def index_document(document_id: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Index a single document for search."""
    uuid = parse_uuid_or_none(document_id)
    if uuid is None:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid document ID: {document_id}")

    store = deps.store()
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
        indexer = await deps.indexer()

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
            _get_extraction_pool(), extract_content, path, DocumentType(document.doc_type)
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


async def index_all_documents(force: bool = False, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Index extracted and previously indexed documents from available source files."""
    try:
        indexer = await deps.indexer()
        result = await indexer.index_all(force=force)
        return result
    except Exception as e:
        logger.error(f"Failed to index documents: {e}")
        return error_response(ErrorCode.INTERNAL_ERROR, f"Indexing failed: {e}")


async def get_embedding_status(*, deps: Deps = DEFAULT_DEPS) -> dict:
    """Inspect the embedding configuration and the index's generations."""
    try:
        logical_name = settings.collection_name
        if not logical_name:
            return error_response(ErrorCode.INVALID_INPUT, "VECTOR_COLLECTION_NAME is not set")

        identity = None
        if settings.embedding_dim > 0:
            async with EmbeddingClient.from_settings(settings) as embedder:
                identity = embedder.configured_identity()

        storage = (deps.qdrant_storage or QdrantStorage)(embedding_dim=settings.embedding_dim)
        try:
            generations = await (deps.list_embedding_generations or list_embedding_generations)(
                storage, logical_name
            )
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
