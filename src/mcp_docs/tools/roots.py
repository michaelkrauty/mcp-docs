"""Document root management operations.

Tools:
- add_document_root: Add a document root directory for scanning
- list_document_roots: List all registered document roots
- get_document_root: Get info about a specific document root
- remove_document_root: Remove a document root
- scan_document_root: Trigger a scan of a document root
- scan_all_roots: Trigger a scan of all enabled document roots
"""

from mcp_docs.app import mcp
from mcp_docs.ops import roots as ops
from mcp_docs.ops._common import Deps
from mcp_docs.ops.roots import _enqueue_pending as _enqueue_pending  # noqa: PLC0414
from mcp_docs.singletons import (
    get_document_indexer,
    get_document_processor,
    get_document_scanner,
    get_document_store,
)
from mcp_docs.tools import documents


def _deps() -> Deps:
    """Providers resolved from this module's globals at call time (patchable)."""
    return Deps(
        get_document_indexer=get_document_indexer,
        get_document_processor=get_document_processor,
        get_document_scanner=get_document_scanner,
        get_document_store=get_document_store,
    )


@mcp.tool()
async def add_document_root(
    path: str,
    name: str | None = None,
    recursive: bool = True,
    auto_scan: bool = True,
) -> dict:
    """
    Add a document root directory for scanning.

    Document roots are directories that will be monitored for new documents.
    All supported files in the directory will be registered and indexed.

    Args:
        path: Absolute path to the directory
        name: Optional friendly name for the root
        recursive: Whether to scan subdirectories (default True)
        auto_scan: Whether to scan immediately after adding (default True)

    Returns:
        Created root info or error dict
    """
    return await ops.add_document_root(
        path, name=name, recursive=recursive, auto_scan=auto_scan, deps=_deps()
    )


@mcp.tool()
async def list_document_roots() -> list[dict]:
    """
    List all registered document roots.

    Returns:
        List of document root info dicts
    """
    return await ops.list_document_roots(deps=_deps())


@mcp.tool()
async def get_document_root(path: str) -> dict:
    """
    Get info about a specific document root.

    Args:
        path: Path to the document root

    Returns:
        Root info dict or error
    """
    return await ops.get_document_root(path, deps=_deps())


@mcp.tool()
async def remove_document_root(
    path: str,
    delete_documents: bool = False,
) -> dict:
    """
    Remove a document root.

    By default, keeps registered documents but they won't be monitored.

    Args:
        path: Path to the document root
        delete_documents: If True, also delete all documents from this root

    Returns:
        Success status or error
    """
    return await ops.remove_document_root(
        path,
        delete_documents=delete_documents,
        deps=Deps(
            get_document_store=get_document_store,
            get_document_indexer=documents.get_document_indexer,
            get_integrity_manager=documents.get_integrity_manager,
        ),
    )


@mcp.tool()
async def scan_document_root(path: str) -> dict:
    """
    Trigger a scan of a document root.

    Finds new files, detects modified files, and marks deleted files.

    Args:
        path: Path to the document root to scan

    Returns:
        Scan result with statistics
    """
    return await ops.scan_document_root(path, deps=_deps())


@mcp.tool()
async def scan_all_roots() -> list[dict]:
    """
    Trigger a scan of all enabled document roots.

    Returns:
        List of scan results for each root
    """
    return await ops.scan_all_roots(deps=_deps())
