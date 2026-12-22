"""Injectable service providers shared by the operations."""

from __future__ import annotations

import shutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any

from mcp_docs import singletons

if TYPE_CHECKING:
    from vector_core.facts import SourceIntegrityManager
    from vector_core.glossary import GlossaryToolHelper

    from mcp_docs.indexing import DocumentIndexer
    from mcp_docs.processing import DocumentProcessor
    from mcp_docs.scanning import DocumentScanner
    from mcp_docs.search import DocumentSearchEngine
    from mcp_docs.storage.database import DocumentStore


@dataclass(frozen=True)
class Deps:
    """Providers for the services an operation needs.

    A provider left as ``None`` resolves to the process-wide singleton at call
    time. The MCP tool modules pass their own module-level names, so code that
    patches those names keeps working. The CLI passes its own processor so it
    never starts the shared background workers or their startup recovery.
    """

    shutil: ModuleType = shutil
    qdrant_storage: Callable[..., Any] | None = None
    list_embedding_generations: Callable[..., Awaitable[Any]] | None = None
    get_document_store: Callable[[], DocumentStore] | None = None
    get_document_processor: Callable[[], Awaitable[DocumentProcessor]] | None = None
    get_document_indexer: Callable[[], Awaitable[DocumentIndexer]] | None = None
    get_document_scanner: Callable[[], Awaitable[DocumentScanner]] | None = None
    get_search_engine: Callable[[], Awaitable[DocumentSearchEngine]] | None = None
    get_integrity_manager: Callable[[], SourceIntegrityManager] | None = None
    get_glossary_helper: Callable[[], Awaitable[GlossaryToolHelper]] | None = None

    def store(self) -> DocumentStore:
        return (self.get_document_store or singletons.get_document_store)()

    async def processor(self) -> DocumentProcessor:
        return await (self.get_document_processor or singletons.get_document_processor)()

    async def indexer(self) -> DocumentIndexer:
        return await (self.get_document_indexer or singletons.get_document_indexer)()

    async def scanner(self) -> DocumentScanner:
        return await (self.get_document_scanner or singletons.get_document_scanner)()

    async def search_engine(self) -> DocumentSearchEngine:
        return await (self.get_search_engine or singletons.get_search_engine)()

    def integrity_manager(self) -> SourceIntegrityManager:
        return (self.get_integrity_manager or singletons.get_integrity_manager)()

    async def glossary_helper(self) -> GlossaryToolHelper:
        return await (self.get_glossary_helper or singletons.get_glossary_helper)()


DEFAULT_DEPS = Deps()


def is_error(result: Any) -> bool:
    """Whether an operation result is an ``error_response`` dict."""
    return isinstance(result, dict) and "error_code" in result and "message" in result
