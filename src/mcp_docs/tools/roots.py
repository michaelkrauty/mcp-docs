"""Document root management tool."""

from typing import Literal

from pydantic import StrictBool
from vector_core.errors import ErrorCode, error_response
from vector_core.mcp import wrap_mcp_error_envelope

from mcp_docs.app import mcp
from mcp_docs.ops import roots as ops
from mcp_docs.ops._common import check_complete
from mcp_docs.tools._types import DESTRUCTIVE


@mcp.tool(annotations=DESTRUCTIVE)
@wrap_mcp_error_envelope
async def manage_roots(
    action: Literal["list", "add", "remove", "scan"] = "list",
    path: str | None = None,
    name: str | None = None,
    recursive: StrictBool = True,
    auto_scan: StrictBool = True,
    delete_documents: StrictBool = False,
    apply: StrictBool = False,
) -> dict:
    """
    List, add, remove or scan document roots (directories of indexed files).

    A scan registers new files, re-queues modified ones, follows moves and
    renames by content hash, and marks missing files deleted. If that fails for
    some files, so does the call, with the code incomplete and the result in the
    details of the error. The documents are then processed in the background, and
    those that this fails for have the extraction_status failed or extracted.

    Args:
        action: What to do
        path: Root directory, required for add and remove. Omit it with scan
            to scan every enabled root.
        name: Friendly name (add)
        recursive: Include subdirectories (add)
        auto_scan: Scan immediately (add)
        delete_documents: Also unregister the root's documents (remove). Lists
            them without removing anything unless apply is true. Files are kept.
        apply: Carry out delete_documents
    """
    if action == "list":
        return await ops.list_document_roots()
    if action == "scan":
        scan = ops.scan_all_roots() if path is None else ops.scan_document_root(path)
        return check_complete(await scan)
    if path is None:
        return error_response(ErrorCode.INVALID_INPUT, f"path is required to {action} a root")
    if action == "remove":
        return await ops.remove_document_root(path, delete_documents=delete_documents, apply=apply)
    added = ops.add_document_root(path, name=name, recursive=recursive, auto_scan=auto_scan)
    return check_complete(await added)
