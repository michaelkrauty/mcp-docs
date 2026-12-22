"""Document registry operations: register, read, tag, delete, and list."""

import logging
from pathlib import Path
from uuid import UUID

from vector_core import parse_uuid_or_none, validate_limit
from vector_core.errors import ErrorCode, error_response

from mcp_docs.models import DocumentStatus, ExtractionStatus
from mcp_docs.ops._common import DEFAULT_DEPS, Deps
from mcp_docs.ops._validation import validate_doc_type
from mcp_docs.storage.database import DocumentStore, compute_file_hash

logger = logging.getLogger(__name__)


async def register_document(
    path: str,
    tags: list[str] | None = None,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Register a document for indexing."""
    file_path = Path(path).resolve()

    if not file_path.exists():
        return error_response(ErrorCode.FILE_NOT_FOUND, f"File not found: {path}")

    if not file_path.is_file():
        return error_response(ErrorCode.INVALID_INPUT, f"Not a file: {path}")

    store = deps.store()

    # Compute content hash
    content_hash = compute_file_hash(file_path)

    # Check existing before registration for the "already_registered" flag and
    # to detect a path change (register() handles race conditions atomically via
    # INSERT OR IGNORE).
    existing = store.get_by_hash(content_hash)
    was_registered = existing is not None

    if existing is not None and existing.path != str(file_path):
        indexer = await deps.indexer()
        async with indexer.collection_operation(write=True):
            existing = store.get_by_hash(content_hash)
            document = store.register(path=file_path, content_hash=content_hash, tags=tags or [])
            if existing is not None:
                await indexer.update_document_path_in_index(document.id, document.path)
                if existing.filename != document.filename:
                    await indexer.update_document_filename_in_index(document)
        if existing is not None:
            return {**document.to_dict(), "already_registered": True}
        processor = await deps.processor()
        await processor.enqueue(document.id, file_path)
        return document.to_dict()

    # Register document (atomically handles duplicates)
    document = store.register(
        path=file_path,
        content_hash=content_hash,
        tags=tags or [],
    )

    # Return with already_registered flag if it was pre-existing
    if was_registered:
        return {
            **document.to_dict(),
            "already_registered": True,
        }

    # Enqueue for background processing
    try:
        processor = await deps.processor()
        await processor.enqueue(document.id, file_path)
    except Exception as e:
        logger.warning(f"Failed to enqueue document for processing: {e}")

    return document.to_dict()


async def get_document(document_id: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Get document metadata by ID."""
    uuid = parse_uuid_or_none(document_id)
    if uuid is None:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid document ID: {document_id}")

    store = deps.store()
    document = store.read(uuid)

    if document is None:
        return error_response(ErrorCode.NOT_FOUND, f"Document not found: {document_id}")

    return document.to_dict()


async def get_document_by_hash(content_hash: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Get document metadata by content hash."""
    store = deps.store()
    document = store.get_by_hash(content_hash)

    if document is None:
        return error_response(
            ErrorCode.NOT_FOUND,
            f"Document not found with hash: {content_hash[:16]}...",
        )

    return document.to_dict()


async def update_document_tags(
    document_id: str,
    tags: list[str],
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Update tags for a document."""
    uuid = parse_uuid_or_none(document_id)
    if uuid is None:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid document ID: {document_id}")

    store = deps.store()

    # Check document exists
    document = store.read(uuid)
    if document is None:
        return error_response(ErrorCode.NOT_FOUND, f"Document not found: {document_id}")

    # Fail before changing source metadata if this process cannot use the index.
    indexer = await deps.indexer()
    async with indexer.collection_operation(write=True):
        updated = store.update_tags(uuid, tags)
        try:
            await indexer.update_document_tags_in_index(updated)
        except Exception as e:
            logger.warning(f"Failed to sync tags to index for {document_id}: {e}")

    return updated.to_dict()


async def delete_document_artifacts(
    store: DocumentStore,
    document_id: UUID,
    content_hash: str | None,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> int:
    """Remove one document's side effects, then its registry row.

    Marks any fact sources that cite the document's content hash as deleted,
    removes the document's points from the vector index, and deletes the
    registry row. Index and fact-source cleanup are best-effort (failures are
    logged) so a transient backend error never blocks removal of the row, but
    the vector-index cleanup is always attempted. Returns the number of fact
    sources marked deleted.

    Shared by delete_document and remove_document_root so both deletion paths
    clean up identically; a prior divergence left remove_document_root deleting
    registry rows while orphaning their vector-index points.
    """
    indexer = await deps.indexer()
    async with indexer.collection_operation(write=True):
        sources_marked = 0
        if content_hash:
            try:
                integrity = deps.integrity_manager()
                sources_marked = integrity.mark_document_deleted(content_hash)
                if sources_marked > 0:
                    logger.info(
                        f"Marked {sources_marked} fact sources as deleted "
                        f"for document {content_hash[:16]}..."
                    )
            except Exception as e:
                logger.warning(f"Failed to mark fact sources as deleted: {e}")

        try:
            await indexer.delete_document_index(document_id)
        except Exception as e:
            logger.warning(f"Failed to delete document index: {e}")

        store.delete(document_id)
    return sources_marked


async def delete_document(document_id: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Delete a document from the registry."""
    uuid = parse_uuid_or_none(document_id)
    if uuid is None:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid document ID: {document_id}")

    store = deps.store()

    # Check document exists
    document = store.read(uuid)
    if document is None:
        return error_response(ErrorCode.NOT_FOUND, f"Document not found: {document_id}")

    sources_marked = await delete_document_artifacts(store, uuid, document.content_hash, deps=deps)

    return {
        "success": True,
        "deleted_id": document_id,
        "deleted_path": document.path,
        "sources_marked_deleted": sources_marked,
    }


async def list_documents(
    tags: list[str] | None = None,
    status: str | None = None,
    extraction_status: str | None = None,
    doc_type: str | None = None,
    document_root: str | None = None,
    limit: int = 50,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> list[dict] | dict:
    """List registered documents with optional filters."""
    store = deps.store()
    limit = validate_limit(limit, default=50)

    # Parse status enum if provided
    status_enum = None
    if status:
        try:
            status_enum = DocumentStatus(status.lower())
        except ValueError:
            valid = ", ".join(s.value for s in DocumentStatus)
            return error_response(
                ErrorCode.INVALID_INPUT,
                f"Invalid status: {status}. Valid values: {valid}",
            )

    extraction_enum = None
    if extraction_status:
        try:
            extraction_enum = ExtractionStatus(extraction_status.lower())
        except ValueError:
            valid = ", ".join(s.value for s in ExtractionStatus)
            return error_response(
                ErrorCode.INVALID_INPUT,
                f"Invalid extraction_status: {extraction_status}. Valid values: {valid}",
            )

    doc_type_value, doc_type_error = validate_doc_type(doc_type)
    if doc_type_error is not None:
        return doc_type_error

    summaries = store.list_summaries(
        tags=tags,
        status=status_enum,
        extraction_status=extraction_enum,
        doc_type=doc_type_value,
        document_root=document_root,
        limit=limit,
    )

    return [s.to_dict() for s in summaries]
