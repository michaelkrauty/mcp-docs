"""Transport-independent operations and their dependencies."""

import subprocess
import sys


def test_ops_import_without_mcp() -> None:
    script = """
import importlib.abc
import sys
class BlockMCP(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "mcp" or fullname.startswith("mcp."):
            raise ImportError("MCP is unavailable")
sys.meta_path.insert(0, BlockMCP())
from mcp_docs.ops import (documents, filesystem, glossary, hashes, indexing,
                          processing, roots, search)
assert indexing._extraction_pool is None
"""
    subprocess.run([sys.executable, "-c", script], check=True)


async def test_dependencies_override_singletons(tmp_path):
    from unittest.mock import AsyncMock

    from mcp_docs.ops import documents
    from mcp_docs.ops._common import Deps
    from mcp_docs.storage.database import DocumentStore

    store = DocumentStore(tmp_path / "registry.db")
    processor = AsyncMock()
    deps = Deps(
        get_document_store=lambda: store, get_document_processor=AsyncMock(return_value=processor)
    )
    path = tmp_path / "invoice.txt"
    path.write_text("invoice")
    try:
        first = await documents.register_document(str(path), deps=deps)
        second = await documents.register_document(str(path), deps=deps)
        assert first["id"] == second["id"] and second["already_registered"]
        processor.enqueue.assert_awaited_once()
        assert (await documents.get_document(first["id"], deps=deps))["path"] == str(path)
    finally:
        store.close()


async def test_pool_is_released_and_can_be_recreated():
    import pytest

    from mcp_docs.ops import indexing
    from mcp_docs.singletons import cleanup_async_resources

    pool = indexing._get_extraction_pool()
    assert indexing._get_extraction_pool() is pool
    await cleanup_async_resources()
    assert indexing._extraction_pool is None
    with pytest.raises(RuntimeError):
        pool.submit(int, "1")
    assert indexing._get_extraction_pool() is not pool
    await cleanup_async_resources()


async def test_processor_start_recovery_is_opt_out(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    from mcp_docs.processing import DocumentProcessor
    from mcp_docs.storage.database import DocumentStore

    store = DocumentStore(tmp_path / "registry.db")
    recover = AsyncMock()
    monkeypatch.setattr(DocumentProcessor, "_reenqueue_orphaned_documents", recover)
    try:
        local = DocumentProcessor(store)
        await local.start(recover=False)
        await local.stop()
        recover.assert_not_awaited()
        server = DocumentProcessor(store)
        await server.start()
        await server.stop()
        recover.assert_awaited_once()
    finally:
        store.close()


async def test_async_cleanup_attempts_every_close_and_pool(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    import pytest
    from vector_core import AsyncSingleton

    from mcp_docs import singletons
    from mcp_docs.ops import indexing

    processor = AsyncMock()
    processor.stop.side_effect = OSError("processor close")
    # Exercise real vector-core callback handling as well as a failing singleton.
    first = AsyncSingleton("processor")
    await first.get(lambda: processor)
    monkeypatch.setattr(singletons, "_document_processor", first)
    remaining = []
    for name in (
        "_document_scanner",
        "_document_indexer",
        "_search_engine",
        "_glossary_indexer",
        "_glossary_helper",
    ):
        resource = AsyncMock()
        monkeypatch.setattr(singletons, name, resource)
        remaining.append(resource)
    remaining[1].close.side_effect = OSError("indexer close")
    shutdown = MagicMock(side_effect=OSError("pool shutdown"))
    monkeypatch.setattr(indexing, "shutdown_extraction_pool", shutdown)
    with pytest.raises(OSError, match="processor close"):
        await singletons.cleanup_async_resources()
    processor.stop.assert_awaited_once()
    for resource in remaining:
        resource.close.assert_awaited_once()
    shutdown.assert_called_once()


def test_server_and_cli_close_all_sync_stores(monkeypatch):
    from unittest.mock import MagicMock

    import pytest
    from vector_core import SyncSingleton

    from mcp_docs import server, singletons

    docs, glossary, manager = MagicMock(), MagicMock(), MagicMock()
    docs.close.side_effect = OSError("documents close")
    glossary.close.side_effect = OSError("glossary close")
    for name, instance in (
        ("_document_store", docs),
        ("_glossary_store", glossary),
        ("_integrity_manager", manager),
    ):
        holder = SyncSingleton(name)
        holder.set_instance(instance)
        monkeypatch.setattr(singletons, name, holder)
    with pytest.raises(OSError, match="documents close"):
        server._cleanup_sync_resources()
    singletons.cleanup_sync_resources()
    for store in (docs, glossary, manager.fact_store):
        store.close.assert_called_once()


async def test_filesystem_module_replacement(monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    from mcp_docs.tools import filesystem

    store = MagicMock()
    store.list_roots.return_value = []
    store.query_by_path_prefix.return_value = []
    monkeypatch.setattr(filesystem, "get_document_store", lambda: store)
    replacement = MagicMock()
    monkeypatch.setattr(filesystem, "shutil", replacement)
    directory = tmp_path / "empty"
    directory.mkdir()
    result = await filesystem.delete_directory(str(directory), recursive=True)
    assert result["success"] and directory.exists()
    replacement.rmtree.assert_called_once_with(str(directory))
