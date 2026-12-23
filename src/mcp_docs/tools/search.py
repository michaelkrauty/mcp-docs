"""Search tools."""

from mcp_docs.app import mcp
from mcp_docs.ops import search as ops
from mcp_docs.ops._common import Deps
from mcp_docs.singletons import (
    get_search_engine,
)


def _deps() -> Deps:
    """Providers resolved from this module's globals at call time (patchable)."""
    return Deps(get_search_engine=get_search_engine)


@mcp.tool()
async def search_documents(
    query: str = "",
    limit: int = 10,
    doc_type: str | None = None,
    tags: list[str] | None = None,
    include_chunks: bool = True,
    modality: str = "text",
    image_path: str | None = None,
    similar_to: str | None = None,
) -> list[dict] | dict:
    """
    Search documents using hybrid semantic search.

    Combines dense (meaning) and sparse (keyword) vectors for best results.
    Under an image-capable embedding profile it also searches page images of
    PDFs and standalone images, by text or by a query image. With similar_to it
    ranks other documents by their best matching passage pair instead.

    Args:
        query: Natural language search query (optional with image_path,
            not allowed with similar_to)
        limit: Maximum results to return (default 10)
        doc_type: Filter by document type (pdf, docx, txt, md, etc.)
        tags: Filter by tags (document must have ALL tags)
        include_chunks: If True, return matching passages and auxiliary metadata.
            If False, return one best matching passage or metadata result per
            document. Both modes search document content.
        modality: "text" (default) searches text, "visual" searches page images
            and standalone images, "all" fuses both rankings.
        image_path: Path to a query image (png, jpeg, webp). The query may then
            be empty; it is used as a caption when given. Searches visuals, or
            visuals and text with modality="all".
        similar_to: Document UUID string to find similar documents for. Combine
            only with limit; returns one result per document.

    Returns:
        List of search results with relevance scores, or an error dict on
        invalid input.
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
        deps=_deps(),
    )


@mcp.tool()
async def keyword_search(
    keyword: str,
    limit: int = 10,
    doc_type: str | None = None,
    search_filename: bool = True,
    search_content: bool = True,
) -> list[dict] | dict:
    """
    Search documents for an exact word or phrase, ignoring case.

    Use this for proper nouns, specific terms, or exact phrase searches
    where semantic search may miss results. Matching is by whole words:
    "invoice" does not match "invoices", and punctuation separates words,
    so "annual report" matches the filename "Annual-Report-2024.pdf".

    Args:
        keyword: Word or phrase to search for (case-insensitive)
        limit: Maximum results to return (default 10, max 1000)
        doc_type: Filter by document type (pdf, docx, txt, md, etc.)
        search_filename: Search in filenames (default True)
        search_content: Search in document content (default True)

    Returns:
        List of matching documents with their paths
    """
    return await ops.keyword_search(
        keyword,
        limit=limit,
        doc_type=doc_type,
        search_filename=search_filename,
        search_content=search_content,
        deps=_deps(),
    )
