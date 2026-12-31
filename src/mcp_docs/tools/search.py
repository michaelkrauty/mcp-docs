"""Search tools."""

from typing import Literal

from vector_core.mcp import wrap_mcp_error_envelope

from mcp_docs.app import mcp
from mcp_docs.ops import search as ops
from mcp_docs.tools._types import READ_ONLY, DocType


@mcp.tool(annotations=READ_ONLY)
@wrap_mcp_error_envelope
async def search_documents(
    query: str = "",
    limit: int = 10,
    doc_type: DocType | None = None,
    tags: list[str] | None = None,
    include_chunks: bool = True,
    modality: Literal["text", "visual", "all"] = "text",
    image_path: str | None = None,
    similar_to: str | None = None,
    include_full_content: bool = False,
) -> dict:
    """
    Search documents by meaning and keywords, by image, or by similarity.

    Each result shows an excerpt of its passage around the best match, and its
    page_number if that is known. content_chars is the length of the whole
    passage. Read on with get_document and a start_char.

    Args:
        query: What to look for. Optional with image_path, not allowed with
            similar_to.
        limit: Maximum results to return
        doc_type: Only this document type
        tags: Only documents with ALL of these tags
        include_chunks: Return every matching passage. False returns only the
            best one of each document.
        modality: Search text, page images and standalone images ("visual",
            which needs an image-capable embedding profile), or both
        image_path: Path of a query image (png, jpeg, webp), with query as its
            caption. Searches visuals, and text too with modality="all".
        similar_to: ID or file path of a document to find similar ones for,
            each returned once. Only limit and include_full_content apply.
        include_full_content: Return whole passages, of up to 80,000 characters
            each, instead of excerpts
    """
    return await ops.search_documents(
        query,
        limit=limit,
        doc_type=doc_type,
        tags=tags,
        include_chunks=include_chunks,
        modality=modality,
        image_path=image_path,
        similar_to=similar_to,
        include_full_content=include_full_content,
    )


@mcp.tool(annotations=READ_ONLY)
@wrap_mcp_error_envelope
async def keyword_search(
    keyword: str,
    limit: int = 20,
    doc_type: DocType | None = None,
    search_filename: bool = True,
    search_content: bool = True,
    include_full_content: bool = False,
) -> dict:
    """
    Find documents that contain an exact word or phrase, ignoring case.

    Use this for names, terms and phrases that search_documents may miss. It
    matches whole words: "invoice" does not match "invoices", and "annual
    report" matches the filename "Annual-Report-2024.pdf". Each document is
    returned once, with an excerpt around the match.

    Args:
        keyword: Word or phrase to look for
        limit: Maximum documents to return, up to 1000
        doc_type: Only this document type
        search_filename: Search filenames
        search_content: Search text, titles and tags
        include_full_content: Return whole passages, of up to 80,000 characters
            each, instead of excerpts
    """
    return await ops.keyword_search(
        keyword,
        limit=limit,
        doc_type=doc_type,
        search_filename=search_filename,
        search_content=search_content,
        include_full_content=include_full_content,
    )
