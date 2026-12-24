"""Singleton instances for mcp-docs services.

Provides thread-safe and async-safe singleton patterns for:
- DocumentStore (sync)
- SourceIntegrityManager (sync)
- DocumentProcessor (async)
- DocumentScanner (async)
- DocumentIndexer (async)
- DocumentSearchEngine (async)

A getter imports its service on first use, so that commands which only read the
registry do not load the vector database client.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from importlib import import_module
from typing import TYPE_CHECKING

from vector_core import AsyncSingleton, SyncSingleton

if TYPE_CHECKING:
    from vector_core.facts import SourceIntegrityManager

    from mcp_docs.indexing import DocumentIndexer
    from mcp_docs.processing import DocumentProcessor
    from mcp_docs.scanning import DocumentScanner
    from mcp_docs.search import DocumentSearchEngine
    from mcp_docs.storage.database import DocumentStore

logger = logging.getLogger(__name__)

# Sync singletons using SyncSingleton pattern from vector-core
# Provides thread-safe initialization with reentrant lock
_document_store: SyncSingleton[DocumentStore] = SyncSingleton("document_store")
_integrity_manager: SyncSingleton[SourceIntegrityManager] = SyncSingleton("integrity_manager")

# Async singletons (use AsyncSingleton pattern)
_document_processor: AsyncSingleton[DocumentProcessor] = AsyncSingleton("document_processor")
_document_scanner: AsyncSingleton[DocumentScanner] = AsyncSingleton("document_scanner")
_document_indexer: AsyncSingleton[DocumentIndexer] = AsyncSingleton("document_indexer")
_search_engine: AsyncSingleton[DocumentSearchEngine] = AsyncSingleton("search_engine")


def get_document_store() -> DocumentStore:
    """Get or create DocumentStore instance (thread-safe via SyncSingleton)."""
    from mcp_docs.storage.database import DocumentStore

    return _document_store.get(DocumentStore)


async def get_document_processor() -> DocumentProcessor:
    """Get or create DocumentProcessor instance (async-safe).

    Automatically configures the indexer for immediate indexing after extraction.
    """
    from mcp_docs.processing import DocumentProcessor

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


async def recover_queue() -> None:
    """Process what earlier processes left queued or unindexed, if there is anything."""
    try:
        if get_document_store().queue_counts().keys() <= {"indexed", "cancelled"}:
            return
        # Importing the services takes a while, and the client waits for a handshake.
        await asyncio.to_thread(import_module, "mcp_docs.indexing")
        processor = await get_document_processor()
        await processor.recover()
    except Exception:
        logger.exception("Could not recover the document queue")


async def get_document_scanner() -> DocumentScanner:
    """Get or create DocumentScanner instance (async-safe)."""
    from mcp_docs.scanning import DocumentScanner

    return await _document_scanner.get(
        lambda: DocumentScanner(document_store=get_document_store())
    )


async def get_search_engine() -> DocumentSearchEngine:
    """Get or create DocumentSearchEngine instance (async-safe)."""
    from mcp_docs.search import DocumentSearchEngine

    return await _search_engine.get(DocumentSearchEngine)


async def get_document_indexer() -> DocumentIndexer:
    """Get or create DocumentIndexer instance (async-safe)."""
    from mcp_docs.indexing import DocumentIndexer

    return await _document_indexer.get(
        lambda: DocumentIndexer(document_store=get_document_store())
    )


def get_integrity_manager() -> SourceIntegrityManager:
    """
    Get or create SourceIntegrityManager instance (thread-safe via SyncSingleton).

    Uses the shared facts.db from vector-core for marking document sources.
    """
    from vector_core.facts import FactStore, SourceIntegrityManager

    from mcp_docs.settings import settings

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
        await close(_document_scanner)
        await close(_document_indexer, lambda i: i.close())
        await close(_search_engine, lambda e: e.close())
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
        manager.fact_store if manager else None,
    )
    _document_store.reset()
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
