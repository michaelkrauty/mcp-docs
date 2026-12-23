"""Core document CRUD operations.

Tools:
- register_document: Register a document for indexing
- get_document: Get document metadata by ID
- get_document_by_hash: Get document by content hash
- update_document_tags: Update tags for a document
- delete_document: Delete a document from the registry
- list_documents: List registered documents with filters
- get_document_page_image: Return one page image of a PDF or a standalone image
"""

import json

from mcp.types import ImageContent, TextContent

from mcp_docs.app import mcp
from mcp_docs.ops import documents as ops
from mcp_docs.ops._common import Deps
from mcp_docs.singletons import (
    get_document_indexer,
    get_document_processor,
    get_document_store,
    get_integrity_manager,
)


def _deps() -> Deps:
    """Providers resolved from this module's globals at call time (patchable)."""
    return Deps(
        get_document_indexer=get_document_indexer,
        get_document_processor=get_document_processor,
        get_document_store=get_document_store,
        get_integrity_manager=get_integrity_manager,
    )


@mcp.tool()
async def register_document(
    path: str,
    tags: list[str] | None = None,
) -> dict:
    """
    Register a document for indexing.

    Computes content hash to detect duplicates. If the same content
    exists under a different path, returns the existing document.

    Args:
        path: Absolute path to the document file
        tags: Optional list of tags to apply

    Returns:
        Document metadata dict with id, status, and extraction_status
    """
    return await ops.register_document(path, tags=tags, deps=_deps())


@mcp.tool()
async def get_document(document_id: str) -> dict:
    """
    Get document metadata by ID.

    Args:
        document_id: Document UUID string

    Returns:
        Document metadata dict or error
    """
    return await ops.get_document(document_id, deps=_deps())


@mcp.tool()
async def get_document_by_hash(content_hash: str) -> dict:
    """
    Get document metadata by content hash.

    Useful when you have a file and want to check if it's registered.

    Args:
        content_hash: SHA-256 hash of file content

    Returns:
        Document metadata dict or error
    """
    return await ops.get_document_by_hash(content_hash, deps=_deps())


@mcp.tool()
async def update_document_tags(
    document_id: str,
    tags: list[str],
) -> dict:
    """
    Update tags for a document.

    Replaces all existing tags with the provided list.

    Args:
        document_id: Document UUID string
        tags: New list of tags (replaces existing)

    Returns:
        Updated document metadata dict or error
    """
    return await ops.update_document_tags(document_id, tags, deps=_deps())


@mcp.tool()
async def delete_document(document_id: str) -> dict:
    """
    Delete a document from the registry.

    Does not delete the actual file, only removes from registry.

    Args:
        document_id: Document UUID string

    Returns:
        Success status or error
    """
    return await ops.delete_document(document_id, deps=_deps())


@mcp.tool()
async def list_documents(
    tags: list[str] | None = None,
    status: str | None = None,
    extraction_status: str | None = None,
    doc_type: str | None = None,
    document_root: str | None = None,
    limit: int = 50,
) -> list[dict] | dict:
    """
    List registered documents with optional filters.

    Args:
        tags: Filter by tags (document must have ALL tags)
        status: Filter by document status (active, modified, relocated, deleted)
        extraction_status: Filter by extraction status (queued, processing, extracted, etc.)
        doc_type: Filter by document type (pdf, docx, txt, md, etc.)
        document_root: Filter by document root path
        limit: Maximum documents to return (default 50)

    Returns:
        List of document summary dicts, or error dict on invalid input
    """
    return await ops.list_documents(
        tags=tags,
        status=status,
        extraction_status=extraction_status,
        doc_type=doc_type,
        document_root=document_root,
        limit=limit,
        deps=_deps(),
    )


@mcp.tool(structured_output=False)
async def get_document_page_image(
    document_id: str, page: int = 1
) -> list[TextContent | ImageContent] | dict:
    """
    Return one page image of a PDF, or a standalone image, so it can be viewed.

    Serves the image indexed for visual search when there is one, and otherwise
    renders the page from the registered file.

    Args:
        document_id: Document UUID string
        page: 1-based page number (default 1; standalone images have one page)

    Returns:
        A text block with the image metadata followed by the image, or error dict
    """
    result = await ops.get_document_page_image(document_id, page, deps=_deps())
    if "data_base64" not in result:
        return result
    data = result.pop("data_base64")
    return [
        TextContent(type="text", text=json.dumps(result)),
        ImageContent(type="image", data=data, mime_type=result["mime"]),
    ]
