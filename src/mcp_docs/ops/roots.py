"""Document root operations: add, list, remove, and scan."""

import logging
from pathlib import Path
from uuid import UUID

from vector_core.errors import ErrorCode, error_response

from mcp_docs.models import DocumentRoot
from mcp_docs.ops._common import DEFAULT_DEPS, Deps
from mcp_docs.ops.documents import delete_document_artifacts
from mcp_docs.processing import DocumentProcessor
from mcp_docs.scanning.scanner import MAX_ERRORS, ScanResult


async def _enqueue_pending(
    processor: DocumentProcessor, pending: list[tuple[UUID, Path]], results: list[ScanResult]
) -> None:
    """One failed submission must not strand the rest of a completed scan."""
    for doc_id, file_path in pending:
        try:
            if await processor.enqueue(doc_id, file_path) is False:
                raise RuntimeError("Processing queue rejected the document")
        except Exception as error:
            recorded = False
            for result in results:
                if len(result.errors) < MAX_ERRORS and file_path.is_relative_to(
                    Path(result.root_path)
                ):
                    result.errors.append(f"{file_path}: enqueue failed: {error}")
                    recorded = True
            if recorded:
                logging.getLogger(__name__).exception(
                    "Failed to enqueue scanned document %s", doc_id
                )


async def add_document_root(
    path: str,
    name: str | None = None,
    recursive: bool = True,
    auto_scan: bool = True,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Add a document root directory for scanning."""
    root_path = Path(path).resolve()

    if not root_path.exists():
        return error_response(ErrorCode.FILE_NOT_FOUND, f"Directory not found: {path}")

    if not root_path.is_dir():
        return error_response(ErrorCode.INVALID_INPUT, f"Not a directory: {path}")

    store = deps.store()

    # Check if already registered
    existing = store.get_root(str(root_path))
    if existing:
        return {
            **existing.to_dict(),
            "already_registered": True,
        }

    # Add the root
    root = store.add_root(
        path=str(root_path),
        name=name,
        recursive=recursive,
    )

    result = root.to_dict()

    # Optionally scan immediately
    if auto_scan:
        try:
            result["scan_result"] = (await _scan(deps, root))[0]
        except Exception as e:
            result["scan_error"] = str(e)

    return result


async def list_document_roots(*, deps: Deps = DEFAULT_DEPS) -> list[dict]:
    """List all registered document roots."""
    store = deps.store()
    roots = store.list_roots()
    return [r.to_dict() for r in roots]


async def get_document_root(path: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Get info about a specific document root."""
    root_path = Path(path).resolve()
    store = deps.store()

    root = store.get_root(str(root_path))
    if root is None:
        return error_response(ErrorCode.NOT_FOUND, f"Root not found: {path}")

    return root.to_dict()


async def remove_document_root(
    path: str,
    delete_documents: bool = False,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Remove a document root."""
    root_path = Path(path).resolve()
    store = deps.store()

    # Check if exists
    root = store.get_root(str(root_path))
    if root is None:
        return error_response(ErrorCode.NOT_FOUND, f"Root not found: {path}")

    # Optionally delete documents. Remove each document fully - its
    # vector-index points and fact-source links, not just the registry row -
    # so deleting a root never orphans searchable points in Qdrant.
    deleted_count = 0
    sources_marked = 0
    if delete_documents:
        # iter_summaries is uncapped, so removing a root with a large number of
        # registered documents deletes every one (registry row, vector points,
        # fact sources) instead of orphaning the surplus beyond a row limit.
        docs = store.iter_summaries(document_root=str(root_path))
        for doc in docs:
            sources_marked += await delete_document_artifacts(
                store, doc.id, doc.content_hash, deps=deps
            )
            deleted_count += 1

    # Remove the root
    store.remove_root(str(root_path))

    return {
        "success": True,
        "removed_path": str(root_path),
        "documents_deleted": deleted_count if delete_documents else None,
        "sources_marked_deleted": sources_marked if delete_documents else None,
    }


async def scan_document_root(path: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Trigger a scan of a document root."""
    root_path = Path(path).resolve()
    store = deps.store()

    root = store.get_root(str(root_path))
    if root is None:
        return error_response(ErrorCode.NOT_FOUND, f"Root not found: {path}")

    return (await _scan(deps, root))[0]


async def scan_all_roots(*, deps: Deps = DEFAULT_DEPS) -> list[dict]:
    """Trigger a scan of all enabled document roots."""
    return await _scan(deps)


async def _scan(deps: Deps, root: DocumentRoot | None = None) -> list[dict]:
    """Collect submissions under the write lock, then enqueue only after releasing it."""
    scanner = await deps.scanner()
    processor = await deps.processor()
    indexer = await deps.indexer()
    pending: list[tuple[UUID, Path]] = []

    async def enqueue_doc(doc_id: UUID, file_path: Path) -> None:
        pending.append((doc_id, file_path))

    async def delete_doc_index(doc_id: UUID) -> None:
        await indexer.delete_document_index(doc_id)

    async def relocate_doc_index(doc_id: UUID, old_path: str, new_path: str) -> None:
        await indexer.update_document_path_in_index(doc_id, new_path)

    async with indexer.collection_operation(write=True):
        if root is None:
            results = await scanner.scan_all_roots(
                enqueue_callback=enqueue_doc,
                delete_callback=delete_doc_index,
                relocate_callback=relocate_doc_index,
            )
        else:
            result = await scanner.scan_root(
                root,
                enqueue_callback=enqueue_doc,
                delete_callback=delete_doc_index,
                relocate_callback=relocate_doc_index,
            )
            results = [result]
    await _enqueue_pending(processor, pending, results)
    return [r.to_dict() for r in results]
