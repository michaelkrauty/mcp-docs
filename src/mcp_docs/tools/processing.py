"""Document processing queue operations.

Tools:
- get_processing_status: Get processing status for a document
- list_queued_documents: List documents in processing queue
- wait_for_document: Wait for document processing to complete
- cancel_processing: Cancel queued document processing
"""

from mcp_docs.app import mcp
from mcp_docs.ops import processing as ops
from mcp_docs.ops._common import Deps
from mcp_docs.singletons import (
    get_document_processor,
    get_document_store,
)


def _deps() -> Deps:
    """Providers resolved from this module's globals at call time (patchable)."""
    return Deps(
        get_document_processor=get_document_processor, get_document_store=get_document_store
    )


@mcp.tool()
async def get_processing_status(document_id: str) -> dict:
    """
    Get processing status for a document.

    Args:
        document_id: Document UUID string

    Returns:
        Status dict with processing state, queue position, etc.
    """
    return await ops.get_processing_status(document_id, deps=_deps())


@mcp.tool()
async def list_queued_documents() -> list[dict]:
    """
    List documents currently in the processing queue.

    Returns:
        List of queued/processing documents with their status
    """
    return await ops.list_queued_documents(deps=_deps())


@mcp.tool()
async def wait_for_document(
    document_id: str,
    timeout: float = 300.0,
) -> dict:
    """
    Wait for document processing to complete.

    Blocks until the document is fully processed or timeout expires.

    Args:
        document_id: Document UUID string
        timeout: Maximum time to wait in seconds (default 300s = 5 min)

    Returns:
        Processing result dict or error on timeout
    """
    return await ops.wait_for_document(document_id, timeout=timeout, deps=_deps())


@mcp.tool()
async def cancel_processing(document_id: str) -> dict:
    """
    Cancel a queued document's processing.

    Only documents that are still queued can be cancelled; a document that is
    already being processed, extracted, indexed, failed, or cancelled is left
    unchanged.

    Args:
        document_id: Document UUID string

    Returns:
        Success status or error
    """
    return await ops.cancel_processing(document_id, deps=_deps())
