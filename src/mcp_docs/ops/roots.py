"""Document root operations: add, list, remove, and scan."""

import logging
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from vector_core.cli_utils import make_list_envelope
from vector_core.errors import ErrorCode, error_response

from mcp_docs.errors import error_code, error_message
from mcp_docs.models import DocumentRoot, SourceChangedError
from mcp_docs.ops._common import DEFAULT_DEPS, Deps
from mcp_docs.ops.documents import delete_document_artifacts
from mcp_docs.scanning.scanner import MAX_ERRORS, ScanResult

if TYPE_CHECKING:
    from mcp_docs.processing import DocumentProcessor

# Documents listed in the preview of a removal, which also gives their number
PREVIEW_LIMIT = 50


def _blank_path() -> dict:
    """Refuse a blank path, which would stand for the current directory."""
    return error_response(ErrorCode.INVALID_INPUT, "The path of a root cannot be blank")


def _resolve_root(deps: Deps, path: str) -> DocumentRoot | dict:
    """Find a root by its path, or return an error."""
    if not path.strip():
        return _blank_path()
    root = deps.store().get_root(str(Path(path).expanduser().resolve()))
    return root or error_response(ErrorCode.NOT_FOUND, f"Root not found: {path}")


async def _enqueue_pending(
    processor: "DocumentProcessor", pending: dict[UUID, Path], results: list[ScanResult]
) -> None:
    """One failed submission must not strand the rest of a completed scan."""
    for doc_id, file_path in pending.items():
        try:
            if await processor.enqueue(doc_id) is False:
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
    if not path.strip():
        return _blank_path()
    root_path = Path(path).expanduser().resolve()

    if not root_path.exists():
        return error_response(ErrorCode.FILE_NOT_FOUND, f"Directory not found: {path}")

    if not root_path.is_dir():
        return error_response(ErrorCode.INVALID_INPUT, f"Not a directory: {path}")

    store = deps.store()

    existing = store.get_root(str(root_path))
    root = existing or store.add_root(
        path=str(root_path),
        name=name,
        recursive=recursive,
    )

    result = root.to_dict()
    if existing:
        result["already_registered"] = True

    # A previous add may have stopped after creating the root, before it
    # could complete its first scan.
    if auto_scan and root.last_scanned is None:
        try:
            result["scan_result"] = (await _scan(deps, root))[0]
        except Exception as e:
            result["scan_error"] = f"The root was added, but not scanned: {error_message(e)}"

    return result


async def list_document_roots(*, deps: Deps = DEFAULT_DEPS) -> dict:
    """List all registered document roots."""
    return make_list_envelope([root.to_dict() for root in deps.store().list_roots()])


async def remove_document_root(
    path: str,
    delete_documents: bool = False,
    apply: bool = False,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Remove a document root. With its documents only if ``apply`` is set, else preview that."""
    root = _resolve_root(deps, path)
    if isinstance(root, dict):
        return root
    store = deps.store()

    # iter_summaries is uncapped, so removing a root with a large number of
    # registered documents deletes every one (registry row, vector points,
    # fact sources) instead of orphaning the surplus beyond a row limit.
    documents = list(store.iter_summaries(document_root=root.path)) if delete_documents else []
    if delete_documents and not apply:
        return {
            "dry_run": True,
            "path": root.path,
            "affected_count": len(documents),
            "affected_documents": [
                {"id": str(document.id), "path": document.path}
                for document in documents[:PREVIEW_LIMIT]
            ],
            "truncated": len(documents) > PREVIEW_LIMIT,
        }

    # Remove each document fully - its vector-index points and fact-source
    # links, not just the registry row - so deleting a root never orphans
    # searchable points in Qdrant. After a failure the root is still there with
    # the documents that are left, for another try.
    deleted = sources_marked = 0

    def failed(code: str, message: str) -> dict:
        left = store.count(document_root=root.path)
        return {
            "error_code": code,
            "message": f"{message}. The root and {left} of its documents stay registered, "
            "so try again later",
            "details": {
                "documents_deleted": deleted,
                "documents_left": left,
                "sources_marked_deleted": sources_marked,
            },
        }

    for document in documents:
        try:
            marked = await delete_document_artifacts(
                store, document.id, document_root=root.path, deps=deps
            )
        except Exception as e:
            code = ErrorCode.CONFLICT.value if isinstance(e, SourceChangedError) else error_code(e)
            return failed(code, f"{document.path}: {error_message(e)}")
        if marked is not None:
            deleted += 1
            sources_marked += marked

    # Authors can add files while the index is being cleaned up. Do not
    # unregister those documents or leave them without their root.
    if not store.remove_root(root.path, if_empty=delete_documents):
        if store.get_root(root.path) is None:
            return error_response(ErrorCode.NOT_FOUND, f"Root not found: {root.path}")
        return failed(ErrorCode.CONFLICT.value, "The root still contains documents")

    return {
        "success": True,
        "removed_path": root.path,
        "documents_deleted": deleted if delete_documents else None,
        "sources_marked_deleted": sources_marked if delete_documents else None,
    }


async def scan_document_root(path: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Trigger a scan of a document root."""
    root = _resolve_root(deps, path)
    if isinstance(root, dict):
        return root
    return (await _scan(deps, root))[0]


async def scan_all_roots(*, deps: Deps = DEFAULT_DEPS) -> dict:
    """Trigger a scan of all enabled document roots."""
    return make_list_envelope(await _scan(deps))


async def _scan(deps: Deps, root: DocumentRoot | None = None) -> list[dict]:
    """Collect submissions under the write lock, then enqueue only after releasing it."""
    scanner = await deps.scanner()
    processor = await deps.processor()
    indexer = await deps.indexer()
    pending: dict[UUID, Path] = {}  # Several files can have the same content, and so one document.

    async def enqueue_doc(doc_id: UUID, file_path: Path) -> None:
        pending[doc_id] = file_path

    callbacks = (enqueue_doc, indexer.delete_document_index, indexer.relocate_document)
    async with indexer.collection_operation(write=True):
        if root is None:
            results = await scanner.scan_all_roots(*callbacks)
        else:
            results = [await scanner.scan_root(root, *callbacks)]
    await _enqueue_pending(processor, pending, results)
    return [r.to_dict() for r in results]
