"""Document registry operations: register, read, tag, delete, and list."""

import asyncio
import base64
import logging
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from uuid import UUID

from vector_core import validate_limit
from vector_core.cli_utils import make_list_envelope
from vector_core.errors import ErrorCode, error_response

from mcp_docs.errors import error_message
from mcp_docs.models import (
    Document,
    DocumentNotFoundError,
    DocumentStatus,
    DocumentType,
    ExtractionStatus,
    IndexDeletionError,
    SourceChangedError,
)
from mcp_docs.ops._common import DEFAULT_DEPS, Deps, check_complete, is_error, resolve_document
from mcp_docs.ops._validation import validate_doc_type
from mcp_docs.scanning.scanner import DocumentScanner, ScanResult
from mcp_docs.settings import settings
from mcp_docs.storage.database import DocumentStore, compute_file_hash, normalize_tags

logger = logging.getLogger(__name__)


async def register_document(
    path: str,
    tags: list[str] | None = None,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Register a file and queue it, also if an earlier attempt left it unindexed."""
    file_path = Path(path).expanduser().resolve()

    if not file_path.exists():
        return error_response(ErrorCode.FILE_NOT_FOUND, f"File not found: {path}")

    if not file_path.is_file():
        return error_response(ErrorCode.INVALID_INPUT, f"Not a file: {path}")

    if (
        DocumentType.from_extension(file_path.suffix) == DocumentType.IMAGE
        and "image" not in settings.embedding_modalities
    ):
        return error_response(
            ErrorCode.VALIDATION_FAILED,
            "Image documents require an image-capable embedding profile",
        )

    try:
        tags = normalize_tags(tags or [])
    except ValueError as e:
        return error_response(ErrorCode.VALIDATION_FAILED, str(e))

    store = deps.store()
    scanner = DocumentScanner(store)
    root = scanner.root_of(file_path)
    result = ScanResult(root_path=root or "", scanned_at=datetime.now(UTC))
    reconcile = partial(
        scanner.reconcile,
        file_path,
        document_root=root,
        result=result,
        tags=tags,
        take_over_copies=True,
    )
    content_hash = compute_file_hash(file_path)
    owner = store.get_by_hash(content_hash)
    involved = {*store.list_present(str(file_path)), *([owner.id] if owner else [])}
    try:
        if len(involved) <= 1 and (owner is None or owner.path == str(file_path)):
            pending = await reconcile(content_hash=content_hash, allow_index_changes=False)
        else:
            # The content comes from another file, so documents move or leave the index.
            indexer = await deps.indexer()
            async with indexer.collection_operation(write=True):
                pending = await reconcile(
                    content_hash=compute_file_hash(file_path),  # The lock may have taken long.
                    delete_callback=indexer.delete_document_index,
                    relocate_callback=indexer.relocate_document,
                )
    except SourceChangedError as e:
        return error_response(ErrorCode.CONFLICT, f"{e}. Register {file_path} again")
    except IndexDeletionError as e:
        return error_response(
            ErrorCode.QDRANT_ERROR,
            f"The former content of {file_path} can still be found. {e}. "
            "Register the file again later",
        )

    document = store.get_by_path(str(file_path))
    if document is None:
        raise DocumentNotFoundError(f"Document was deleted during registration: {file_path}")
    if document.id not in pending and not (
        document.extraction_status == ExtractionStatus.INDEXED
        or store.is_being_processed(document.id)
    ):
        pending.append(document.id)
    rejected = False
    if pending:
        processor = await deps.processor()
        for document_id in pending:
            rejected |= await processor.enqueue(document_id) is False
        document = store.read(document.id) or document

    # An interrupted update may have committed the tags but not the search filters.
    if tags and (
        document.extraction_status == ExtractionStatus.INDEXED
        or any(tag not in document.tags for tag in tags)
    ):
        tagged = await _add_tags(document, tags, is_pending=document.id in pending, deps=deps)
        if isinstance(tagged, dict):
            result.errors.append(tagged["message"])
            document = store.read(document.id) or document
        else:
            document = tagged

    registered = document.to_dict()
    if (
        owner is not None
        and owner.id == document.id
        and owner.path != document.path
        and owner.status != DocumentStatus.DELETED
        and Path(owner.path).exists()
    ):
        registered["notes"] = [
            f"{document.path} has the same content as {owner.path}, which is no longer registered"
        ]
    if not result.files_new:
        registered["already_registered"] = True
    full = "Registered, but not processed, as too many documents wait for it. Try again later"
    if rejected:
        result.errors.append(full)
    return check_complete(registered, result.errors)


async def _add_tags(
    document: Document, tags: list[str], *, is_pending: bool, deps: Deps
) -> Document | dict:
    """Give a registered document further tags, or return an error."""
    store = deps.store()
    try:
        tags = normalize_tags([*document.tags, *tags])
    except ValueError as e:
        return error_response(ErrorCode.VALIDATION_FAILED, str(e))
    if is_pending:
        return store.update_tags(document.id, tags)  # They get into the index with the document.
    updated = await update_document_tags(str(document.id), tags, deps=deps)
    return updated if is_error(updated) else store.read(document.id) or document


async def get_document(
    document_id: str | None = None,
    content_hash: str | None = None,
    include_chunks: bool = False,
    chunk_offset: int = 0,
    chunk_limit: int = 10,
    include_full_content: bool = False,
    start_char: int | None = None,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Get a document by ID, path or content hash, optionally with some of its indexed text."""
    if start_char is not None and include_chunks:
        return error_response(
            ErrorCode.INVALID_INPUT, "Pass either start_char or include_chunks, not both"
        )
    store = deps.store()
    if document_id is not None and content_hash is None:
        document = resolve_document(store, document_id)
        if isinstance(document, dict):
            return document
    elif content_hash is not None and document_id is None:
        by_hash = store.get_by_hash(content_hash)
        if by_hash is None:
            return error_response(
                ErrorCode.NOT_FOUND, f"Document not found with hash: {content_hash[:16]}..."
            )
        document = by_hash
    else:
        return error_response(
            ErrorCode.INVALID_INPUT, "Exactly one of document_id or content_hash is required"
        )

    result = document.to_dict()
    if start_char is not None:
        engine = await deps.search_engine()
        start, text, total, page = await engine.read_text(document.id, max(0, start_char))
        end = start + len(text)
        # An image has no body text in the index.
        expected = document.word_count and document.doc_type != DocumentType.IMAGE
        if not text and (end < total or (expected and not total)):
            return error_response(
                ErrorCode.CONFLICT,
                f"The index lacks the text from character {start} on. Repair it with "
                f"`docs index {document.id}` (MCP: index_documents)",
            )
        result |= {
            "total_chars": total,
            "char_start": start,
            "char_end": end,
            **({"page_number": page} if page else {}),
            "truncated": end < total,
            "content": text,
        }
        if end < total:
            result["notes"] = [
                f"Up to character {end} of {total}; continue with --from {end} "
                f"(MCP: start_char={end})"
            ]
    elif include_chunks:
        chunk_offset = max(0, chunk_offset)
        engine = await deps.search_engine()
        chunks, total = await engine.get_document_chunks(
            document.id,
            offset=chunk_offset,
            limit=validate_limit(chunk_limit),
            include_full_content=include_full_content,
        )
        result["total_chunks"] = total
        shown = chunk_offset + len(chunks)
        cut = next((chunk for chunk in chunks if chunk.get("truncated")), None)
        result["truncated"] = shown < total or cut is not None
        result["chunks"] = chunks
        notes = []
        if shown < total:
            notes.append(
                f"{shown} of {total} chunks; continue with --chunk-offset {shown} "
                f"(MCP: chunk_offset={shown})"
            )
        if cut is not None:
            end = cut.get("char_end", 0)
            notes.append(
                "Only the beginnings of long chunks are shown; read the text with "
                f"--from {end} (MCP: start_char={end})"
            )
        if notes:
            result["notes"] = notes
    return result


async def update_document_tags(
    document_id: str,
    tags: list[str],
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Update tags for a document."""
    store = deps.store()
    document = resolve_document(store, document_id)
    if isinstance(document, dict):
        return document
    try:
        tags = normalize_tags(tags)
    except ValueError as e:
        return error_response(ErrorCode.VALIDATION_FAILED, str(e))

    # Fail before changing source metadata if this process cannot use the index.
    indexer = await deps.indexer()
    async with indexer.collection_operation(write=True):
        updated = store.update_tags(document.id, tags)
        try:
            await indexer.update_document_tags_in_index(updated)
        except Exception as e:
            return check_complete(
                updated.to_dict(),
                [f"Tags saved, but index update failed. Retry the command: {error_message(e)}"],
            )

    return updated.to_dict()


async def delete_document_artifacts(
    store: DocumentStore,
    document_id: UUID,
    *,
    document_root: str | None = None,
    deps: Deps = DEFAULT_DEPS,
) -> int | None:
    """Remove one document from the index, and only then from the registry.

    Nothing could remove its points any more once it is forgotten. So unless they
    are confirmed gone, the error is raised and the document stays registered, to be
    deleted again. Marking the fact sources that cite its content hash as deleted is
    best-effort. Returns their number, or None if the document does not exist, or is
    not in ``document_root``, by the time that no one else can move it.

    Shared by delete_document and remove_document_root so both deletion paths
    clean up identically; a prior divergence left remove_document_root deleting
    registry rows while orphaning their vector-index points.
    """
    import anyio

    indexer = await deps.indexer()
    async with indexer.collection_operation(write=True, embeds=False):
        document = store.read(document_id)
        if document is None or document_root not in (None, document.document_root):
            return None
        # A cancelled request must not leave a part of the document behind.
        with anyio.CancelScope(shield=True):
            await indexer.delete_document_index(document_id)
            # Registration of a changed file need not take the index lock. Do
            # not forget a newer registration or mark its sources as deleted.
            store.delete(document_id, expected=document)
            sources_marked = 0
            try:
                integrity = deps.integrity_manager()
                sources_marked = integrity.mark_document_deleted(document.content_hash)
                if sources_marked > 0:
                    logger.info(
                        f"Marked {sources_marked} fact sources as deleted "
                        f"for document {document.content_hash[:16]}..."
                    )
            except Exception as e:
                logger.warning(f"Failed to mark fact sources as deleted: {e}")
    return sources_marked


async def get_document_page_image(
    document_id: str, page: int = 1, *, deps: Deps = DEFAULT_DEPS
) -> dict:
    """One page image of a PDF, or a standalone image, as base64.

    Serves the stored visual when the page was indexed, and otherwise renders
    it from the registered source file.
    """
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        return error_response(ErrorCode.VALIDATION_FAILED, "page must be an integer >= 1")
    store = deps.store()
    document = resolve_document(store, document_id)
    if isinstance(document, dict):
        return document
    if document.doc_type not in {DocumentType.PDF, DocumentType.IMAGE}:
        return error_response(
            ErrorCode.VALIDATION_FAILED, f"{document.doc_type} documents have no page images"
        )

    from mcp_docs.indexing.visuals import media_store, render_page

    try:
        visual = store.get_visual(document.id, page)
        data = None
        if visual is not None and (
            not visual.content_hash or visual.content_hash == document.content_hash
        ):
            try:
                data = await asyncio.to_thread(media_store().read_bytes, visual.media_sha256)
            except FileNotFoundError:
                pass
            else:
                sha256, mime = visual.media_sha256, visual.mime
                width, height = visual.width, visual.height
        if data is None:
            if not Path(document.path).is_file():
                return error_response(
                    ErrorCode.FILE_NOT_FOUND, f"Document file not found: {document.path}"
                )
            image = await asyncio.to_thread(render_page, document, page)
            if image is None:
                return error_response(
                    ErrorCode.VALIDATION_FAILED, f"Page {page} is out of range for {document_id}"
                )
            data, sha256, mime = image.data, image.sha256, image.mime
            width, height = image.width, image.height
    except Exception as e:
        logger.warning(f"Failed to load page {page} of {document_id}: {e}")
        return error_response(ErrorCode.INTERNAL_ERROR, f"Page image failed: {e}")
    return {
        "document_id": str(document.id),
        "page_number": page,
        "media_sha256": sha256,
        "mime": mime,
        "width": width,
        "height": height,
        "data_base64": base64.b64encode(data).decode("ascii"),
    }


async def delete_document(document_id: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Delete a document from the registry."""
    store = deps.store()
    document = resolve_document(store, document_id)
    if isinstance(document, dict):
        return document

    try:
        sources_marked = await delete_document_artifacts(store, document.id, deps=deps)
    except SourceChangedError as e:
        return error_response(ErrorCode.CONFLICT, str(e))
    except IndexDeletionError as e:
        return error_response(
            ErrorCode.QDRANT_ERROR, f"{e}. It stays registered, so try again later"
        )
    if sources_marked is None:
        return error_response(ErrorCode.NOT_FOUND, f"Document not found any more: {document_id}")

    result = {
        "success": True,
        "deleted_id": str(document.id),
        "deleted_path": document.path,
        "sources_marked_deleted": sources_marked,
    }
    path = Path(document.path)
    if path.is_file() and (root := DocumentScanner(store).root_of(path)):
        result["notes"] = [
            f"The next scan of {root} registers {path} again; move the file elsewhere to prevent it"
        ]
    return result


async def list_documents(
    tags: list[str] | None = None,
    status: str | None = None,
    extraction_status: str | None = None,
    doc_type: str | None = None,
    document_root: str | None = None,
    limit: int = 50,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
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
        document_root=str(Path(document_root).expanduser().resolve()) if document_root else None,
        limit=limit + 1,
    )

    return make_list_envelope(
        [s.to_dict() for s in summaries[:limit]], truncated=len(summaries) > limit
    )
