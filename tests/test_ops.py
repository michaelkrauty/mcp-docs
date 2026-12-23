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
from mcp_docs.ops import documents, indexing, roots, search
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


def test_close_all_sync_stores(monkeypatch):
    from unittest.mock import MagicMock

    import pytest
    from vector_core import SyncSingleton

    from mcp_docs import singletons

    docs, manager = MagicMock(), MagicMock()
    docs.close.side_effect = OSError("documents close")
    manager.fact_store.close.side_effect = OSError("facts close")
    for name, instance in (
        ("_document_store", docs),
        ("_integrity_manager", manager),
    ):
        holder = SyncSingleton(name)
        holder.set_instance(instance)
        monkeypatch.setattr(singletons, name, holder)
    with pytest.raises(OSError, match="documents close"):
        singletons.cleanup_sync_resources()
    singletons.cleanup_sync_resources()
    for store in (docs, manager.fact_store):
        store.close.assert_called_once()


async def test_get_document_lookup_and_chunks(document_store, sample_text):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from mcp_docs.ops._common import Deps
    from mcp_docs.ops.documents import get_document

    doc = document_store.register(sample_text)
    chunk = SimpleNamespace(to_dict=lambda: {"content": "passage"})
    engine = AsyncMock()
    engine.get_document_chunks.return_value = [chunk]
    get_engine = AsyncMock(return_value=engine)
    deps = Deps(get_document_store=lambda: document_store, get_search_engine=get_engine)

    by_id = await get_document(str(doc.id), deps=deps)
    assert by_id == await get_document(content_hash=doc.content_hash, deps=deps)
    assert "chunks" not in by_id
    for args in ({}, {"document_id": str(doc.id), "content_hash": doc.content_hash}):
        assert (await get_document(**args, deps=deps))["error_code"] == "invalid_input"
    missing = await get_document(content_hash="missing", include_chunks=True, deps=deps)
    assert missing["error_code"] == "not_found"
    get_engine.assert_not_awaited()

    result = await get_document(content_hash=doc.content_hash, include_chunks=True, deps=deps)
    assert result == {**by_id, "chunks": [{"content": "passage"}]}
    engine.get_document_chunks.assert_awaited_once_with(doc.id)


async def test_scan_follows_rename_in_registry_and_index(document_store, tmp_path):
    from unittest.mock import AsyncMock, MagicMock

    from mcp_docs.ops._common import Deps
    from mcp_docs.ops.roots import scan_document_root
    from mcp_docs.scanning import DocumentScanner

    path = tmp_path / "docs" / "draft.txt"
    path.parent.mkdir()
    path.write_text("report")
    root = document_store.add_root(str(path.parent))
    doc = document_store.register(path, document_root=root.path)
    indexer = AsyncMock()
    indexer.collection_operation = MagicMock(return_value=AsyncMock())
    processor = AsyncMock()
    deps = Deps(
        get_document_store=lambda: document_store,
        get_document_indexer=AsyncMock(return_value=indexer),
        get_document_processor=AsyncMock(return_value=processor),
        get_document_scanner=AsyncMock(return_value=DocumentScanner(document_store)),
    )

    renamed = path.rename(path.with_name("final.txt"))
    await scan_document_root(root.path, deps=deps)
    current = document_store.read(doc.id)
    assert (current.path, current.filename) == (str(renamed), "final.txt")
    indexer.update_document_path_in_index.assert_awaited_once_with(doc.id, str(renamed))
    indexer.update_document_filename_in_index.assert_awaited_once_with(current)

    (path.parent / "sub").mkdir()
    moved = renamed.rename(path.parent / "sub" / "final.txt")
    await scan_document_root(root.path, deps=deps)
    assert document_store.read(doc.id).path == str(moved)
    assert indexer.update_document_filename_in_index.await_count == 1
    processor.enqueue.assert_not_awaited()
