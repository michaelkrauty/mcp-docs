"""Indexing and status tools."""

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
async def index_documents(
    document_id: str | None = None, force: bool = False, visuals: bool = False
) -> dict:
    """
    Index one extracted document, or every document with an available source.

    Registration and scans index automatically; use this to repair or rebuild.
    Missing originals keep their retained searchable index unchanged.

    Args:
        document_id: Document UUID string, or omit for all documents. A single
            document is always reindexed.
        force: Rebuild documents or visuals that are already current. Not
            accepted for a single document unless visuals=True.
        visuals: Embed only PDF page images and standalone images. Requires an
            image-capable embedding profile; pages follow the visual_pages and
            visual_max_pages settings.

    Returns:
        Indexing counts, errors and unavailable_sources, or error dict
    """
    return await ops.index_documents(document_id, force=force, visuals=visuals, deps=_deps())


@mcp.tool()
async def get_status() -> dict:
    """
    Report the embedding configuration, index generations and registry counts.

    Read-only: never contacts the embedding backend, migrates or writes.

    Returns:
        embedding (settings, generations, and matches_active: False when a
        migration is needed, null if unknown), documents (total), queue (count
        per extraction status) and visuals (counts), or error dict
    """
    return await ops.get_status(deps=_deps())
