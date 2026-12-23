"""Document root management tool."""

from typing import Literal

from vector_core.errors import ErrorCode, error_response

from mcp_docs.app import mcp
from mcp_docs.ops import roots as ops
from mcp_docs.ops._common import Deps
from mcp_docs.singletons import (
    get_document_indexer,
    get_document_processor,
    get_document_scanner,
    get_document_store,
    get_integrity_manager,
)


def _deps() -> Deps:
    """Providers resolved from this module's globals at call time (patchable)."""
    return Deps(
        get_document_indexer=get_document_indexer,
        get_document_processor=get_document_processor,
        get_document_scanner=get_document_scanner,
        get_document_store=get_document_store,
        get_integrity_manager=get_integrity_manager,
    )


@mcp.tool()
async def manage_roots(
    action: Literal["list", "add", "remove", "scan"] = "list",
    path: str | None = None,
    name: str | None = None,
    recursive: bool = True,
    auto_scan: bool = True,
    delete_documents: bool = False,
) -> list[dict] | dict:
    """
    List, add, remove or scan document roots (directories of indexed files).

    A scan registers new files, re-queues modified ones, follows moves and
    renames by content hash, and marks missing files deleted.

    Args:
        action: "list" all roots (default), "add", "remove" or "scan"
        path: Root directory; required for add and remove. Omit it with scan
            to scan every enabled root.
        name: Optional friendly name (add)
        recursive: Include subdirectories (add)
        auto_scan: Scan immediately after adding (add)
        delete_documents: Also unregister the root's documents (remove). Files
            on disk are never deleted.

    Returns:
        Root list, root info, removal counts or scan statistics, or error dict
    """
    if action == "list":
        return await ops.list_document_roots(deps=_deps())
    if action == "scan":
        if path is None:
            return await ops.scan_all_roots(deps=_deps())
        if not path.strip():
            return error_response(ErrorCode.INVALID_INPUT, "path cannot be empty")
        return await ops.scan_document_root(path, deps=_deps())
    if action not in {"add", "remove"}:
        return error_response(ErrorCode.INVALID_INPUT, f"Unknown action: {action}")
    if not path or not path.strip():
        return error_response(ErrorCode.INVALID_INPUT, f"path is required to {action} a root")
    if action == "add":
        return await ops.add_document_root(
            path, name=name, recursive=recursive, auto_scan=auto_scan, deps=_deps()
        )
    return await ops.remove_document_root(path, delete_documents=delete_documents, deps=_deps())
