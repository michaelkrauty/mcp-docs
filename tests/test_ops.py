"""Transport-independent operations and their dependencies."""

import subprocess
import sys
from uuid import UUID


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

    from mcp_docs.models import ExtractionStatus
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
        assert "already_registered" not in first
        # Until it is indexed or being worked on, it is submitted again.
        second = await documents.register_document(str(path), deps=deps)
        assert first["id"] == second["id"] and second["already_registered"]
        assert processor.enqueue.await_count == 2
        document_id = UUID(first["id"])
        attempt = store.mark_queued(document_id)
        await documents.register_document(str(path), deps=deps)
        store.release_attempt(document_id, attempt)
        store.update(document_id, extraction_status=ExtractionStatus.INDEXED)
        await documents.register_document(str(path), deps=deps)
        assert processor.enqueue.await_count == 2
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
    from unittest.mock import AsyncMock

    from mcp_docs.ops._common import Deps
    from mcp_docs.ops.documents import get_document

    doc = document_store.register(sample_text)
    engine = AsyncMock()
    engine.get_document_chunks.return_value = ([{"content": "passage"}], 3)
    get_engine = AsyncMock(return_value=engine)
    deps = Deps(get_document_store=lambda: document_store, get_search_engine=get_engine)

    by_id = await get_document(str(doc.id), deps=deps)
    assert by_id == await get_document(content_hash=doc.content_hash, deps=deps)
    assert by_id == await get_document(str(sample_text), deps=deps)
    assert "chunks" not in by_id
    for args in ({}, {"document_id": str(doc.id), "content_hash": doc.content_hash}):
        assert (await get_document(**args, deps=deps))["error_code"] == "invalid_input"
    missing = await get_document(content_hash="missing", include_chunks=True, deps=deps)
    assert missing["error_code"] == "not_found"
    get_engine.assert_not_awaited()

    result = await get_document(content_hash=doc.content_hash, include_chunks=True, deps=deps)
    chunks = [{"content": "passage"}]
    assert "--chunk-offset 1 " in result.pop("notes")[0]
    assert result == {**by_id, "chunks": chunks, "total_chunks": 3, "truncated": True}
    engine.get_document_chunks.assert_awaited_once_with(
        doc.id, offset=0, limit=10, include_full_content=False
    )


async def test_cancelled_delete_is_completed(document_store, sample_text):
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    import anyio

    from mcp_docs.ops._common import Deps
    from mcp_docs.ops.documents import delete_document

    doc = document_store.register(sample_text)
    indexer = AsyncMock()
    indexer.collection_operation = MagicMock(return_value=AsyncMock())
    deps = Deps(
        get_document_store=lambda: document_store,
        get_document_indexer=AsyncMock(return_value=indexer),
        get_integrity_manager=lambda: MagicMock(mark_document_deleted=lambda _: 0),
    )
    with anyio.CancelScope() as request:

        async def cancel(document_id):
            request.cancel()
            await asyncio.sleep(0)

        indexer.delete_document_index = cancel
        await delete_document(str(doc.id), deps=deps)
        await asyncio.sleep(0)
    assert request.cancelled_caught
    assert document_store.read(doc.id) is None


async def test_registration_tells_that_the_queue_is_full(document_store, sample_text):
    from unittest.mock import AsyncMock

    from mcp_docs.ops._common import Deps
    from mcp_docs.ops.documents import register_document

    processor = AsyncMock()
    processor.enqueue.return_value = False
    deps = Deps(
        get_document_store=lambda: document_store,
        get_document_processor=AsyncMock(return_value=processor),
    )
    result = await register_document(str(sample_text), deps=deps)
    assert result["error_code"] == "incomplete" and "too many" in result["message"]
    (document,) = document_store.iter_all()
    assert result["details"]["id"] == str(document.id)


async def test_document_that_vanishes_before_its_deletion(document_store, sample_text):
    from unittest.mock import AsyncMock, MagicMock

    from mcp_docs.ops._common import Deps
    from mcp_docs.ops.documents import delete_document

    doc = document_store.register(sample_text)
    indexer = AsyncMock()
    indexer.collection_operation = MagicMock(return_value=AsyncMock())

    async def wait():
        document_store.delete(doc.id)  # Another process was faster.
        return indexer

    deps = Deps(get_document_store=lambda: document_store, get_document_indexer=wait)
    result = await delete_document(str(sample_text), deps=deps)
    assert result["error_code"] == "not_found" and str(sample_text) in result["message"]
    indexer.delete_document_index.assert_not_awaited()


async def test_deletion_does_not_forget_a_newer_registration(document_store, sample_text):
    from unittest.mock import AsyncMock, MagicMock

    from mcp_docs.models import ExtractionStatus
    from mcp_docs.ops._common import Deps
    from mcp_docs.ops.documents import delete_document
    from mcp_docs.storage.database import DocumentStore, compute_file_hash

    doc = document_store.register(sample_text)
    indexer = AsyncMock()
    indexer.collection_operation = MagicMock(return_value=AsyncMock())
    integrity = MagicMock()
    deps = Deps(
        get_document_store=lambda: document_store,
        get_document_indexer=AsyncMock(return_value=indexer),
        get_integrity_manager=lambda: integrity,
    )

    async def change_during_deletion(document_id):
        sample_text.write_text("revised")
        other = DocumentStore(document_store.db_path)
        try:
            other.update(
                document_id,
                content_hash=compute_file_hash(sample_text),
                extraction_status=ExtractionStatus.QUEUED,
            )
        finally:
            other.close()

    indexer.delete_document_index.side_effect = change_during_deletion
    result = await delete_document(str(doc.id), deps=deps)
    assert result["error_code"] == "conflict"
    assert document_store.read(doc.id).content_hash == compute_file_hash(sample_text)
    integrity.mark_document_deleted.assert_not_called()


async def test_root_removal_keeps_newly_registered_documents(document_store, sample_text):
    from unittest.mock import AsyncMock, MagicMock

    from mcp_docs.ops._common import Deps
    from mcp_docs.ops.roots import remove_document_root

    root = document_store.add_root(str(sample_text.parent))
    document_store.register(sample_text, document_root=root.path)
    indexer = AsyncMock()
    indexer.collection_operation = MagicMock(return_value=AsyncMock())
    deps = Deps(
        get_document_store=lambda: document_store,
        get_document_indexer=AsyncMock(return_value=indexer),
        get_integrity_manager=lambda: MagicMock(mark_document_deleted=lambda _: 0),
    )
    new = sample_text.with_name("new.txt")

    async def add_during_deletion(document_id):
        new.write_text("new entry")
        document_store.register(new, document_root=root.path)

    indexer.delete_document_index.side_effect = add_during_deletion
    result = await remove_document_root(root.path, delete_documents=True, apply=True, deps=deps)
    assert result["error_code"] == "conflict"
    assert result["details"]["documents_left"] == 1
    assert document_store.get_root(root.path) == root
    assert document_store.get_by_path(str(new)) is not None


async def test_add_root_retries_an_interrupted_first_scan(document_store, tmp_path):
    from contextlib import nullcontext
    from unittest.mock import AsyncMock, MagicMock

    from mcp_docs.ops._common import Deps
    from mcp_docs.ops.roots import add_document_root
    from mcp_docs.scanning import DocumentScanner

    directory = tmp_path / "reports"
    directory.mkdir()
    (directory / "report.txt").write_text("report")
    indexer = MagicMock()
    indexer.collection_operation.side_effect = [OSError("interrupted"), nullcontext()]
    processor = AsyncMock()
    deps = Deps(
        get_document_store=lambda: document_store,
        get_document_indexer=AsyncMock(return_value=indexer),
        get_document_processor=AsyncMock(return_value=processor),
        get_document_scanner=AsyncMock(return_value=DocumentScanner(document_store)),
    )
    first = await add_document_root(str(directory), name="reports", deps=deps)
    assert "interrupted" in first["scan_error"]
    added = await add_document_root(str(directory), deps=deps)
    assert added["already_registered"] and added["name"] == "reports"
    assert added["scan_result"]["files_new"] == 1
    again = await add_document_root(str(directory), deps=deps)
    assert again["file_count"] == 1 and "scan_result" not in again
    processor.enqueue.assert_awaited_once()


async def test_scan_adopts_a_changed_file_registered_on_its_own(document_store, tmp_path):
    from mcp_docs.scanning import DocumentScanner

    path = tmp_path / "docs" / "report.txt"
    path.parent.mkdir()
    path.write_text("first")
    doc = document_store.register(path, tags=["finance"])
    path.write_text("second")
    root = document_store.add_root(str(path.parent))
    submitted = []

    async def enqueue(document_id, path):
        submitted.append(document_id)

    result = await DocumentScanner(document_store).scan_root(root, enqueue)
    assert (result.files_new, result.files_modified, submitted) == (0, 1, [doc.id])
    (adopted,) = document_store.query()
    assert (adopted.id, adopted.document_root, adopted.tags) == (doc.id, root.path, ["finance"])
    assert adopted.content_hash != doc.content_hash and adopted.size_bytes == len("second")


async def test_scan_follows_rename_in_registry_and_index(document_store, tmp_path):
    from unittest.mock import AsyncMock, MagicMock

    from mcp_docs.models import ExtractionStatus
    from mcp_docs.ops._common import Deps
    from mcp_docs.ops.roots import scan_document_root
    from mcp_docs.scanning import DocumentScanner

    path = tmp_path / "docs" / "draft.txt"
    path.parent.mkdir()
    path.write_text("report")
    root = document_store.add_root(str(path.parent))
    doc = document_store.register(path, document_root=root.path)
    document_store.update(doc.id, extraction_status=ExtractionStatus.INDEXED)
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
    indexer.relocate_document.assert_awaited_once_with(doc.id, str(path), str(renamed))

    (path.parent / "sub").mkdir()
    moved = renamed.rename(path.parent / "sub" / "final.txt")
    await scan_document_root(root.path, deps=deps)
    assert document_store.read(doc.id).path == str(moved)
    indexer.relocate_document.assert_awaited_with(doc.id, str(renamed), str(moved))
    processor.enqueue.assert_not_awaited()
