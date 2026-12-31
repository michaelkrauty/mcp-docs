"""Document registry tools."""

import json

from mcp.types import ImageContent, TextContent
from vector_core.mcp import wrap_mcp_error_envelope

from mcp_docs.app import mcp
from mcp_docs.ops import documents as ops
from mcp_docs.tools._types import DESTRUCTIVE, READ_ONLY, DocType, Extraction, FileStatus


@mcp.tool(annotations=DESTRUCTIVE)
@wrap_mcp_error_envelope
async def register_document(path: str, tags: list[str] | None = None) -> dict:
    """
    Register a file, then extract and index it in the background.

    How far that got is in the document's extraction_status and extraction_error.
    A file is recognized by its content, so a moved or copied one keeps its
    document. Register a file again to retry after a failure or a change.

    Args:
        path: Absolute path of the file
        tags: Tags to add
    """
    return await ops.register_document(path, tags=tags)


@mcp.tool(annotations=READ_ONLY)
@wrap_mcp_error_envelope
async def get_document(
    document_id: str | None = None,
    content_hash: str | None = None,
    include_chunks: bool = False,
    chunk_offset: int = 0,
    chunk_limit: int = 10,
    include_full_content: bool = False,
    start_char: int | None = None,
) -> dict:
    """
    Get a document's metadata, and read its indexed text.

    Pass exactly one of document_id and content_hash. To read the text around a
    search result, pass a start_char somewhat before its char_start.

    Args:
        document_id: Document ID or file path
        content_hash: SHA-256 hash of the file content
        include_chunks: Also return the beginnings of the text's chunks, in order
        chunk_offset: Chunks to skip
        chunk_limit: Maximum chunks to return
        include_full_content: Return whole chunks, of up to 80,000 characters,
            instead of the first 800 characters of each
        start_char: Return up to 8,000 characters of the text from this one on, 0
            being the first. While truncated is true, continue at char_end.
    """
    return await ops.get_document(
        document_id,
        content_hash=content_hash,
        include_chunks=include_chunks,
        chunk_offset=chunk_offset,
        chunk_limit=chunk_limit,
        include_full_content=include_full_content,
        start_char=start_char,
    )


@mcp.tool(annotations=DESTRUCTIVE)
@wrap_mcp_error_envelope
async def update_document_tags(document_id: str, tags: list[str]) -> dict:
    """
    Replace all tags of a document.

    Args:
        document_id: Document ID or file path
        tags: The new tags. An empty list removes all.
    """
    return await ops.update_document_tags(document_id, tags)


@mcp.tool(annotations=DESTRUCTIVE)
@wrap_mcp_error_envelope
async def delete_document(document_id: str) -> dict:
    """
    Remove a document from the registry and the index, keeping its file.

    Args:
        document_id: Document ID or file path
    """
    return await ops.delete_document(document_id)


@mcp.tool(annotations=READ_ONLY)
@wrap_mcp_error_envelope
async def list_documents(
    tags: list[str] | None = None,
    status: FileStatus | None = None,
    extraction_status: Extraction | None = None,
    doc_type: DocType | None = None,
    document_root: str | None = None,
    limit: int = 50,
) -> dict:
    """
    List registered documents, the most recently updated first.

    Args:
        tags: Only documents with ALL of these tags
        status: Only files in this state. Deleted ones are left out by default.
        extraction_status: Only documents in this processing state
        doc_type: Only this document type
        document_root: Only documents of this root path
        limit: Maximum documents to return
    """
    return await ops.list_documents(
        tags=tags,
        status=status,
        extraction_status=extraction_status,
        doc_type=doc_type,
        document_root=document_root,
        limit=limit,
    )


@mcp.tool(annotations=READ_ONLY, structured_output=False)
@wrap_mcp_error_envelope
async def get_document_page_image(
    document_id: str, page: int = 1
) -> list[TextContent | ImageContent] | dict:
    """
    View one page of a PDF, or a standalone image.

    Args:
        document_id: Document ID or file path
        page: Page number from 1, as in the page_number of a search result. A
            standalone image has one page.
    """
    result = await ops.get_document_page_image(document_id, page)
    if "data_base64" not in result:
        return result
    data = result.pop("data_base64")
    return [
        TextContent(type="text", text=json.dumps(result)),
        ImageContent(type="image", data=data, mime_type=result["mime"]),
    ]
