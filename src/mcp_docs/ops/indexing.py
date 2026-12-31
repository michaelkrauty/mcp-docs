"""Indexing operations and embedding status."""

import asyncio
import logging
import shlex
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from vector_core.errors import CircuitBreakerOpenError, ErrorCode, error_response

from mcp_docs.errors import error_code, error_message
from mcp_docs.models import (
    Document,
    DocumentType,
    ExtractionStatus,
    SourceChangedError,
    table_coverage,
)
from mcp_docs.ops._common import DEFAULT_DEPS, Deps, is_error, resolve_document
from mcp_docs.settings import settings

if TYPE_CHECKING:
    from vector_core import QdrantStorage

logger = logging.getLogger(__name__)

# IDs of documents to repair that the status lists, besides their number
SHOWN_UNINDEXED = 20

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


async def index_documents(
    document_id: str | None = None,
    force: bool = False,
    visuals: bool = False,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Index one document or all of them, or only their visuals."""
    if visuals:
        return await index_document_visuals(document_id, force=force, deps=deps)
    if document_id is None:
        return await index_all_documents(force=force, deps=deps)
    if force:
        return error_response(
            ErrorCode.VALIDATION_FAILED,
            "force applies to all documents or to visuals; one document is always reindexed",
        )
    return await index_document(document_id, deps=deps)


def _not_extracted(document: Document) -> dict:
    """Explain why a document cannot be indexed yet, and what to do about it."""
    retry = f"`docs add {shlex.quote(document.path)}` (MCP: register_document)"
    if document.extraction_status == ExtractionStatus.FAILED:
        reason = (document.extraction_error or "unknown error").rstrip(".")
        message = f"Extraction failed: {reason}. Retry with {retry}"
    else:
        message = f"Document is not extracted yet (status: {document.extraction_status}). "
        message += f"Nothing is processing it, so use {retry}"
    return error_response(ErrorCode.CONFLICT, message)


async def index_document(document_id: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Index a single document for search."""
    store = deps.store()
    document = resolve_document(store, document_id)
    if isinstance(document, dict):
        return document
    if store.is_being_processed(document.id):
        return error_response(
            ErrorCode.CONFLICT,
            f"A running process is working on it (status: {document.extraction_status})",
        )
    if document.extraction_status not in {ExtractionStatus.EXTRACTED, ExtractionStatus.INDEXED}:
        return _not_extracted(document)

    uuid = document.id
    attempt = None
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
        document.word_count = extracted.word_count
        document.page_count = extracted.page_count
        required = document.requires_visuals(extracted.extraction_method)
        visual = document.doc_type in {DocumentType.IMAGE, DocumentType.PDF} and (
            await indexer.supports_images()
        )
        if required and not visual:
            error = "Visual indexing requires an image-capable embedding profile"
            store.revert_to_extracted(document, error)
            return error_response(ErrorCode.VALIDATION_FAILED, error)
        if required:
            attempt = store.start_indexing(document)
        points = await indexer.index_document(
            uuid,
            extracted.text,
            expected_content_hash=document.content_hash,
            verify_source=True,
            mark_indexed=not required,
            profiled_tables=extracted.profiled_tables
            if document.doc_type in {DocumentType.CSV, DocumentType.XLSX}
            else None,
            word_count=extracted.word_count,
            page_count=extracted.page_count,
            page_starts=extracted.page_starts,
            unread_pages=extracted.unread_pages,
        )

        result = {
            "success": True,
            "document_id": str(uuid),
            "points_indexed": points,
            **table_coverage(extracted.profiled_tables),
            "status": "indexed",
        }
        if visual:
            try:
                result["visuals_indexed"] = await indexer.index_document_visuals(
                    document, force=True, extraction_method=extracted.extraction_method
                )
                if attempt is not None:
                    store.complete_indexing(document, attempt)
            except SourceChangedError:
                raise
            except Exception as e:
                if required:
                    raise
                logger.warning(f"Visual indexing failed for {document_id}, text kept: {e}")
                result["visual_error"] = str(e)
        return result
    except Exception as e:
        from mcp_docs.extraction.ocr import is_incomplete_ocr

        if attempt is not None:
            store.end_processing_attempt(uuid, attempt, ExtractionStatus.EXTRACTED, str(e))
        elif isinstance(e, CircuitBreakerOpenError) or is_incomplete_ocr(str(e)):
            # Scans retry it after the outage. Until then its former text can be found.
            store.revert_to_extracted(document, str(e))
        logger.error(f"Failed to index document {document_id}: {e}")
        code = (
            ErrorCode.CONFLICT if isinstance(e, SourceChangedError) else ErrorCode.INTERNAL_ERROR
        )
        return error_response(code, f"Indexing failed: {e}")
    finally:
        if attempt is not None:
            store.release_attempt(uuid, attempt)


async def index_all_documents(force: bool = False, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Index extracted and previously indexed documents from available source files."""
    try:
        indexer = await deps.indexer()
        return await indexer.index_all(force=force, include_visuals=True)
    except Exception as e:
        logger.error(f"Failed to index documents: {e}")
        return error_response(ErrorCode.INTERNAL_ERROR, f"Indexing failed: {e}")


async def index_document_visuals(
    document_id: str | None = None, force: bool = False, *, deps: Deps = DEFAULT_DEPS
) -> dict:
    """Embed page images (PDFs) and standalone images: one document, or all when None."""
    document = None
    if document_id is not None:
        found = resolve_document(deps.store(), document_id)
        if isinstance(found, dict):
            return found
        document = found
    try:
        indexer = await deps.indexer()
        if not await indexer.supports_images():
            return error_response(
                ErrorCode.VALIDATION_FAILED,
                "Visual indexing requires an image-capable embedding profile",
            )
        if document is None:
            return await indexer.index_all_visuals(force=force)
        if document.extraction_status != ExtractionStatus.INDEXED:
            return error_response(
                ErrorCode.CONFLICT,
                f"Document not indexed (status: {document.extraction_status}); index it first",
            )
        disabled = document.doc_type == DocumentType.PDF and (
            settings.visual_pages == "off" or settings.visual_max_pages == 0
        )
        if not disabled and not Path(document.path).is_file():
            return error_response(
                ErrorCode.FILE_NOT_FOUND, f"Document file not found: {document.path}"
            )
        try:
            pages = await indexer.index_document_visuals(document, force=force)
        except SourceChangedError:
            raise
        except Exception as e:
            if document.requires_visuals():
                deps.store().revert_to_extracted(document, f"Visual indexing failed: {e}")
            raise
        return {"success": True, "document_id": str(document.id), "visuals_indexed": pages}
    except SourceChangedError as e:
        return error_response(ErrorCode.CONFLICT, f"Visual indexing failed: {e}")
    except Exception as e:
        logger.error(f"Failed to index visuals: {e}")
        return error_response(ErrorCode.INTERNAL_ERROR, f"Visual indexing failed: {e}")


async def repair_vocabulary(*, apply: bool = False) -> dict:
    """Preview the stored corpus or replace its contribution without migrating or embedding."""
    from vector_core import GlobalVocabulary, QdrantStorage
    from vector_core.storage.embedding_migration import (
        active_embedding_collection,
        embedding_collection_lock,
    )

    from mcp_docs.indexing.vocabulary import recount_vocabulary

    logical_name = settings.collection_name
    if not logical_name:
        return error_response(ErrorCode.INVALID_INPUT, "Set --collection or VECTOR_COLLECTION_NAME")
    try:
        # Ordinary indexer binding can create or migrate a collection. Only discover it here.
        async with QdrantStorage() as storage, embedding_collection_lock(storage, logical_name):
            collection = await active_embedding_collection(storage, logical_name)
            if collection is None:
                return error_response(
                    ErrorCode.COLLECTION_NOT_FOUND, f"No active collection for {logical_name!r}"
                )
            # Opening the vocabulary can initialize or upgrade SQLite, even without a write.
            vocab = GlobalVocabulary.get_instance() if apply else None
            return await recount_vocabulary(storage, collection, vocab)
    except Exception as e:
        return {
            "error_code": error_code(e),
            "message": f"Vocabulary repair failed: {error_message(e)}",
        }


async def get_embedding_status(*, storage: "QdrantStorage | None" = None) -> dict:
    """Inspect the embedding configuration and the index's generations."""
    from vector_core import EmbeddingClient, QdrantStorage, list_embedding_generations

    try:
        logical_name = settings.collection_name
        if not logical_name:
            return error_response(ErrorCode.INVALID_INPUT, "VECTOR_COLLECTION_NAME is not set")

        identity = None
        if settings.embedding_dim > 0:
            async with EmbeddingClient.from_settings(settings) as embedder:
                identity = embedder.configured_identity()

        connection = (
            QdrantStorage(embedding_dim=settings.embedding_dim)
            if storage is None
            else nullcontext(storage)
        )
        async with connection as backend:
            generations = await list_embedding_generations(backend, logical_name)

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


async def get_status(*, deps: Deps = DEFAULT_DEPS) -> dict:
    """Combine the embedding status with registry, queue and visual counts."""
    from vector_core import QdrantStorage

    async with QdrantStorage() as storage:
        return await _status(deps, storage)


async def _status(deps: Deps, storage: "QdrantStorage") -> dict:
    embedding = await get_embedding_status(storage=storage)
    if is_error(embedding):
        return embedding
    store = deps.store()
    queue = store.queue_counts()
    present = sum(queue.values())
    result = {
        "embedding": embedding,
        "documents": present,
        "deleted_documents": store.count() - present,
        "queue": queue,
        "visuals": store.count_visuals(),
        **table_coverage(store.count_profiled_tables()),
    }
    try:
        unindexed = await _list_unindexed(storage, store.list_indexed())
        if unindexed:  # Leave out what was being written or removed just now.
            still = set(store.list_indexed())
            unindexed = [document_id for document_id in unindexed if document_id in still]
    except Exception as e:
        result["unindexed"] = None
        result["notes"] = [f"Could not compare the documents with the index: {error_message(e)}"]
        return result
    result["unindexed"] = {"count": len(unindexed), "ids": unindexed[:SHOWN_UNINDEXED]}
    if unindexed:
        result["notes"] = [
            f"{len(unindexed)} document(s) marked as indexed are missing from "
            f"{embedding['logical_collection_name']}, wholly or in part. "
            "Repair those in unindexed.ids with `docs index ID...` "
            "(MCP: index_documents, one at a time)"
        ]
    return result


async def _list_unindexed(storage: "QdrantStorage", expected: dict[str, bool]) -> list[str]:
    """Which of these documents have no summary or text in the index, or were only partly written.

    Writing a document first takes the layout from its former summary, and ends with a new
    one. A summary without a layout is fine if the chunks have none either, as they are
    from an older release then.

    Args:
        expected: Whether a document has any text, by ID
    """
    if not expected:
        return []
    from vector_core.storage.embedding_migration import active_embedding_collection
    from vector_core.storage.models import FieldCondition, MatchAny, MatchValue

    from mcp_docs.indexing.vocabulary import without_chunks

    async def layouts(collection: str, *conditions: FieldCondition) -> dict[str, bool]:
        """Whether any of these points has a layout, by document."""
        found: dict[str, bool] = {}
        fields = ["document_id", "source_layout"]
        async for record in storage.scroll_records(collection, conditions, payload_fields=fields):
            payload = record.payload or {}
            owner = str(payload.get("document_id"))
            found[owner] = found.get(owner, False) or payload.get("source_layout") is not None
        return found

    collection = await active_embedding_collection(storage, settings.collection_name)
    if collection is None:
        return list(expected)
    written = await layouts(
        collection, FieldCondition(key="type", match=MatchValue(value="document"))
    )
    unmarked = [document_id for document_id, marked in written.items() if not marked]
    partial = {}
    if unmarked:
        partial = await layouts(
            collection,
            FieldCondition(key="type", match=MatchValue(value="doc_chunk")),
            FieldCondition(key="document_id", match=MatchAny(any=unmarked)),
        )
    with_text = [key for key, has_text in expected.items() if has_text and key in written]
    gaps = await without_chunks(storage, collection, with_text)
    return [key for key in expected if key not in written or partial.get(key) or key in gaps]
