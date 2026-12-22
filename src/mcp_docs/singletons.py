"""Singleton instances for mcp-docs services.

Provides thread-safe and async-safe singleton patterns for:
- DocumentStore (sync)
- GlossaryStore (sync)
- SourceIntegrityManager (sync)
- DocumentProcessor (async)
- DocumentScanner (async)
- DocumentIndexer (async)
- DocumentSearchEngine (async)
- GlossaryIndexer (async)
- GlossaryToolHelper (async)
"""

from collections.abc import Awaitable, Callable

from vector_core import AsyncSingleton, SyncSingleton
from vector_core.facts import FactStore, SourceIntegrityManager
from vector_core.glossary import GlossaryIndexer, GlossaryStore, GlossaryToolHelper

from mcp_docs.indexing import DocumentIndexer
from mcp_docs.processing import DocumentProcessor
from mcp_docs.scanning import DocumentScanner
from mcp_docs.search import DocumentSearchEngine
from mcp_docs.settings import settings
from mcp_docs.storage.database import DocumentStore

# Sync singletons using SyncSingleton pattern from vector-core
# Provides thread-safe initialization with reentrant lock
_document_store: SyncSingleton[DocumentStore] = SyncSingleton("document_store")
_glossary_store: SyncSingleton[GlossaryStore] = SyncSingleton("glossary_store")
_integrity_manager: SyncSingleton[SourceIntegrityManager] = SyncSingleton(
    "integrity_manager"
)

# Async singletons (use AsyncSingleton pattern)
_document_processor: AsyncSingleton[DocumentProcessor] = AsyncSingleton("document_processor")
_document_scanner: AsyncSingleton[DocumentScanner] = AsyncSingleton("document_scanner")
_document_indexer: AsyncSingleton[DocumentIndexer] = AsyncSingleton("document_indexer")
_search_engine: AsyncSingleton[DocumentSearchEngine] = AsyncSingleton("search_engine")
_glossary_indexer: AsyncSingleton[GlossaryIndexer] = AsyncSingleton("glossary_indexer")
_glossary_helper: AsyncSingleton[GlossaryToolHelper] = AsyncSingleton("glossary_helper")


def get_document_store() -> DocumentStore:
    """Get or create DocumentStore instance (thread-safe via SyncSingleton)."""
    return _document_store.get(DocumentStore)


async def get_document_processor() -> DocumentProcessor:
    """Get or create DocumentProcessor instance (async-safe).

    Automatically configures the indexer for immediate indexing after extraction.
    """
    async def _create_processor() -> DocumentProcessor:
        # Get indexer first so documents are indexed immediately after extraction
        indexer = await get_document_indexer()
        processor = DocumentProcessor(
            document_store=get_document_store(),
            indexer=indexer,
        )
        await processor.start()
        return processor

    return await _document_processor.get(_create_processor)


async def get_document_scanner() -> DocumentScanner:
    """Get or create DocumentScanner instance (async-safe)."""
    return await _document_scanner.get(
        lambda: DocumentScanner(document_store=get_document_store())
    )


async def get_search_engine() -> DocumentSearchEngine:
    """Get or create DocumentSearchEngine instance (async-safe)."""
    return await _search_engine.get(DocumentSearchEngine)


async def get_document_indexer() -> DocumentIndexer:
    """Get or create DocumentIndexer instance (async-safe)."""
    return await _document_indexer.get(
        lambda: DocumentIndexer(document_store=get_document_store())
    )


def get_glossary_store() -> GlossaryStore:
    """Get or create GlossaryStore instance (thread-safe via SyncSingleton)."""
    return _glossary_store.get(GlossaryStore)


async def get_glossary_indexer() -> GlossaryIndexer:
    """Get or create GlossaryIndexer instance (async-safe).

    Reuses storage/embedder from DocumentIndexer for resource efficiency.
    """
    async def _create_glossary_indexer() -> GlossaryIndexer:
        # Get document indexer to reuse its storage/embedder
        doc_indexer = await get_document_indexer()
        await doc_indexer._ensure_components()

        return GlossaryIndexer(
            glossary_store=get_glossary_store(),
            collection_name=settings.collection_name,
            storage=doc_indexer.storage,
            embedder=doc_indexer.embedder,
            global_vocab=doc_indexer.global_vocab,
        )

    return await _glossary_indexer.get(_create_glossary_indexer)


async def get_glossary_helper() -> GlossaryToolHelper:
    """Get or create GlossaryToolHelper instance (async-safe)."""
    async def _create_helper() -> GlossaryToolHelper:
        indexer = await get_glossary_indexer()
        return GlossaryToolHelper(
            store=get_glossary_store(),
            indexer=indexer,
        )

    return await _glossary_helper.get(_create_helper)


def get_integrity_manager() -> SourceIntegrityManager:
    """
    Get or create SourceIntegrityManager instance (thread-safe via SyncSingleton).

    Uses the shared facts.db from vector-core for marking document sources.
    """
    return _integrity_manager.get(
        lambda: SourceIntegrityManager(
            fact_store=FactStore(db_path=settings.facts_db_path),
        )
    )


async def cleanup_async_resources() -> None:
    """Release all services before reporting the first shutdown failure."""
    from mcp_docs.ops.indexing import shutdown_extraction_pool

    errors: list[Exception] = []

    async def close[T](
        singleton: AsyncSingleton[T], cleanup: Callable[[T], Awaitable[None]] | None = None
    ) -> None:
        # AsyncSingleton logs and suppresses callback errors. Capture them here
        # so a caller can distinguish a failed cleanup from a successful one.
        async def release(instance: T) -> None:
            if cleanup is not None:
                try:
                    await cleanup(instance)
                except Exception as exc:
                    errors.append(exc)

        try:
            await singleton.close(release if cleanup else None)
        except Exception as exc:
            errors.append(exc)

    try:
        await close(_document_processor, lambda p: p.stop())
        await close(_document_scanner, lambda s: s.stop_background_scanning())
        await close(_document_indexer, lambda i: i.close())
        await close(_search_engine, lambda e: e.close())
        await close(_glossary_indexer, lambda i: i.close())
        await close(_glossary_helper)
    finally:
        try:
            shutdown_extraction_pool()
        except Exception as exc:
            errors.append(exc)
    if errors:
        raise errors[0]


def cleanup_sync_resources() -> None:
    """Close only stores used by this invocation, without importing the server."""
    manager = _integrity_manager.get_if_initialized()
    stores = (
        _document_store.get_if_initialized(),
        _glossary_store.get_if_initialized(),
        manager.fact_store if manager else None,
    )
    _document_store.reset()
    _glossary_store.reset()
    _integrity_manager.reset()
    errors: list[Exception] = []
    for store in stores:
        if store is not None:
            try:
                store.close()
            except Exception as exc:
                errors.append(exc)
    if errors:
        raise errors[0]
