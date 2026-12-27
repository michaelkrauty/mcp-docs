"""Indexing and status tools."""

from pydantic import StrictBool
from vector_core.mcp import wrap_mcp_error_envelope

from mcp_docs.app import mcp
from mcp_docs.ops import indexing as ops
from mcp_docs.ops._common import check_complete
from mcp_docs.tools._types import DESTRUCTIVE, READ_ONLY


@mcp.tool(annotations=DESTRUCTIVE)
@wrap_mcp_error_envelope
async def index_documents(
    document_id: str | None = None, force: StrictBool = False, visuals: StrictBool = False
) -> dict:
    """
    Reindex one document, or all documents whose files are available.

    Registration and scans index automatically; use this to repair or rebuild.
    Documents without their file keep their index, listed in unavailable_sources.
    If some documents fail, so does the call, with the code incomplete and the
    result in the details of the error.

    Args:
        document_id: Document ID or file path. Omit it for all documents.
        force: Rebuild documents or visuals that are already current. Only for
            all documents, or with visuals=True.
        visuals: Embed only PDF page images and standalone images, which needs an
            image-capable embedding profile
    """
    return check_complete(await ops.index_documents(document_id, force=force, visuals=visuals))


@mcp.tool(annotations=READ_ONLY)
@wrap_mcp_error_envelope
async def get_status() -> dict:
    """
    Report the embedding configuration, index generations and document counts.

    matches_active is false if the index needs a migration to the configured
    embedding model. queue counts documents by processing state. unindexed names
    those that count as indexed, but are missing or incomplete in the index.
    """
    return await ops.get_status()
