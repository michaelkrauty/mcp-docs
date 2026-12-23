"""Document indexing operations.

Tools:
- index_document: Index a single document for search
- index_all_documents: Index all extracted documents
- index_document_visuals: Embed PDF page images and standalone images
- get_embedding_status: Inspect the embedding configuration and index generations
"""

from vector_core import QdrantStorage, list_embedding_generations

from mcp_docs.app import mcp
from mcp_docs.ops import indexing as ops
from mcp_docs.ops._common import Deps
from mcp_docs.singletons import (
    get_document_indexer,
    get_document_store,
)


def _deps() -> Deps:
    """Providers resolved from this module's globals at call time (patchable)."""
    return Deps(
        get_document_indexer=get_document_indexer,
        get_document_store=get_document_store,
        qdrant_storage=QdrantStorage,
        list_embedding_generations=list_embedding_generations,
    )


@mcp.tool()
async def index_document(document_id: str) -> dict:
    """
    Index a single document for search.

    The document must already be extracted or indexed
    (extraction_status=extracted or indexed).
    Creates dense and sparse vectors for hybrid search.

    Args:
        document_id: Document UUID string

    Returns:
        Indexing result with points count, or error dict
    """
    return await ops.index_document(document_id, deps=_deps())


@mcp.tool()
async def index_all_documents(force: bool = False) -> dict:
    """
    Index extracted and previously indexed documents from available source files.

    Uses two-pass indexing:
    1. Collect tokens from all documents for vocabulary training
    2. Generate embeddings and sparse vectors for each document

    Args:
        force: If True, reindex all documents. If False, index new/changed
            documents and old source layouts, skipping matching current layouts.

    Returns:
        Indexing counts, errors and unavailable_sources (document IDs and paths).
        Missing originals keep their retained searchable index unchanged.
    """
    return await ops.index_all_documents(force=force, deps=_deps())


@mcp.tool()
async def index_document_visuals(document_id: str | None = None, force: bool = False) -> dict:
    """
    Embed page images of PDFs and standalone images for visual search.

    Requires an image-capable embedding profile. PDF pages are chosen by the
    visual_pages setting (off, auto or all) up to visual_max_pages.

    Args:
        document_id: One indexed document, or omit for every indexed PDF and image
        force: Re-embed even when the stored visuals are current

    Returns:
        Counts of documents and pages embedded, or error dict
    """
    return await ops.index_document_visuals(document_id, force=force, deps=_deps())


@mcp.tool()
async def get_embedding_status() -> dict:
    """
    Inspect the embedding configuration and the index's generations.

    Read-only: never contacts the embedding backend, migrates or writes.

    Returns:
        Configured embedding settings, document_fingerprint (null when embedding_dim
        is 0), generations, and matches_active: True if the active generation holds
        the configured embedding space, False if a migration is needed, null if
        unknown (no readable active generation, or embedding_dim is 0).
    """
    return await ops.get_embedding_status(deps=_deps())
