"""Document search and similarity operations.

Tools:
- search_documents: Search documents using hybrid semantic search
- keyword_search: Search documents for an exact word or phrase
- find_similar_documents: Find documents similar to a given document
- get_document_chunks: Get all indexed chunks for a document
"""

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
) -> list[dict] | dict:
    """
    Search documents using hybrid semantic search.

    Combines dense (meaning) and sparse (keyword) vectors for best results.
    Under an image-capable embedding profile it also searches page images of
    PDFs and standalone images, by text or by a query image.

    Args:
        query: Natural language search query (optional with image_path)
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
        deps=_deps(),
    )


@mcp.tool()
async def keyword_search(
    keyword: str,
    limit: int = 100,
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
        limit: Maximum results to return (default 100, max 1000)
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


@mcp.tool()
async def find_similar_documents(
    document_id: str,
    limit: int = 5,
) -> list[dict] | dict:
    """
    Find documents similar to a given document.

    Compares every indexed source passage with other documents' passages.
    Each document is ranked by its best passage-pair similarity; metadata
    summaries are auxiliary and are not substituted for document content.

    Args:
        document_id: Document UUID string
        limit: Maximum results to return (default 5)

    Returns:
        List of similar documents with similarity scores (empty when the
        document is indexed but has no similar neighbors), or an error dict
        when the document is not in the index.
    """
    return await ops.find_similar_documents(document_id, limit=limit, deps=_deps())


@mcp.tool()
async def get_document_chunks(document_id: str) -> list[dict] | dict:
    """
    Get all indexed chunks for a document.

    Useful for seeing how a document was chunked for search.

    Args:
        document_id: Document UUID string

    Returns:
        List of document chunks ordered by position, or error dict
    """
    return await ops.get_document_chunks(document_id, deps=_deps())
