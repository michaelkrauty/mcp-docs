"""Document indexing module. Loading vocabulary helpers needs no extractors."""

from typing import TYPE_CHECKING

from vector_core._lazy import lazy_exports

if TYPE_CHECKING:
    from mcp_docs.indexing.chunker import DocumentChunker, chunk_document
    from mcp_docs.indexing.indexer import DocumentIndexer

__all__ = ["DocumentChunker", "DocumentIndexer", "chunk_document"]

__getattr__, __dir__ = lazy_exports(
    __name__,
    {
        "mcp_docs.indexing.chunker": ("DocumentChunker", "chunk_document"),
        "mcp_docs.indexing.indexer": ("DocumentIndexer",),
    },
)
