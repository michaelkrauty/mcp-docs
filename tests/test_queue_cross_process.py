"""Queue state shared by independent server and CLI connections."""

import asyncio
from contextlib import nullcontext
from unittest.mock import AsyncMock, MagicMock

import pytest

from mcp_docs import singletons
from mcp_docs.cli_format import Printer
from mcp_docs.cli_processing import CliProcessor
from mcp_docs.models import ExtractedContent, ExtractionStatus
from mcp_docs.processing import DocumentProcessor, ProcessingStatus
from mcp_docs.storage.database import DocumentStore


@pytest.fixture
def registry(tmp_path, monkeypatch):
    path = tmp_path / "report.txt"
    path.write_text("sample text")
    store = DocumentStore(tmp_path / "documents.db")
    other = DocumentStore(store.db_path)
    monkeypatch.setattr(singletons, "get_document_store", lambda: other)
    try:
        yield store, CliProcessor(Printer(quiet=True)), store.register(path).id, path
    finally:
        other.close()
        store.close()


async def test_remote_cancel_wins_before_worker_claim(registry):
    store, cli, doc_id, path = registry
    server = DocumentProcessor(store, max_workers=1, indexer=AsyncMock(), extractor=MagicMock())
    await server.enqueue(doc_id, path)
    assert cli.cancel(doc_id)
    assert doc_id not in server.cancelled
    assert store.start_processing_attempt(doc_id) is None
    await server.start(recover=False)
    try:
        await asyncio.wait_for(server.queue.join(), timeout=2)
        assert server.completed[doc_id].status == ProcessingStatus.CANCELLED
        assert store.read(doc_id).extraction_status == ExtractionStatus.CANCELLED
        server.extractor.extract.assert_not_called()
        server.indexer.index_document.assert_not_awaited()
    finally:
        await server.stop()
    # A new explicit submission, unlike a stale in-memory task, can restart it.
    await server.enqueue(doc_id, path)
    assert store.read(doc_id).extraction_status == ExtractionStatus.QUEUED
    assert store.start_processing_attempt(doc_id) is not None
    assert not cli.cancel(doc_id)
    assert store.read(doc_id).extraction_status == ExtractionStatus.PROCESSING


@pytest.mark.parametrize("fail", [False, True])
async def test_cli_wait_includes_automatic_indexing(registry, fail):
    store, cli, doc_id, path = registry
    started = asyncio.Event()
    release = asyncio.Event()

    async def index(document_id, text):
        started.set()
        await release.wait()
        if fail:
            raise RuntimeError("index unavailable")
        store.update(document_id, extraction_status=ExtractionStatus.INDEXED)
        return 1

    indexer = MagicMock()
    indexer.collection_operation.return_value = nullcontext()
    indexer.index_document = index
    server = DocumentProcessor(store, max_workers=1, indexer=indexer)
    await server.start(recover=False)
    try:
        await server.enqueue(doc_id, path)
        await asyncio.wait_for(started.wait(), timeout=2)
        assert store.read(doc_id).extraction_status == ExtractionStatus.EXTRACTED
        assert cli.get_status(doc_id)["status"] == "processing"
        assert await cli.wait_for(doc_id, timeout=0.01) is None
        waiter = asyncio.create_task(cli.wait_for(doc_id, timeout=2))
        release.set()
        result = await waiter
        assert result is not None
        if fail:
            assert result.status == ProcessingStatus.FAILED
            assert result.error == "index unavailable"
            assert store.read(doc_id).extraction_status == ExtractionStatus.EXTRACTED
            assert cli.get_status(doc_id)["status"] == "failed"
            # A later explicit index supersedes the old automatic indexing failure.
            store.update(doc_id, extraction_status=ExtractionStatus.INDEXED)
            assert (await cli.wait_for(doc_id)).status == ProcessingStatus.COMPLETED
        else:
            assert result.status == ProcessingStatus.COMPLETED
            assert store.read(doc_id).extraction_status == ExtractionStatus.INDEXED
    finally:
        release.set()
        await server.stop()


@pytest.mark.parametrize(("suffix", "method"), [("png", "image"), ("pdf", "visual_only")])
@pytest.mark.parametrize("outcome", ["success", "error", "interrupted"])
async def test_required_visual_indexing_stays_pending(registry, suffix, method, outcome):
    store, cli, _, path = registry
    path = path.with_suffix(f".{suffix}")
    path.write_bytes(b"visual document")
    doc_id = store.register(path).id
    started = asyncio.Event()
    release = asyncio.Event()

    async def index(document_id, text, *, mark_indexed=True):
        if mark_indexed:
            store.update(document_id, extraction_status=ExtractionStatus.INDEXED)
        return 1

    async def visuals(document, **kwargs):
        started.set()
        await release.wait()
        if outcome == "error":
            raise RuntimeError("render unavailable")
        return 1

    indexer = MagicMock()
    indexer.collection_operation.return_value = nullcontext()
    indexer.index_document = index
    indexer.index_document_visuals = visuals
    indexer.supports_images = AsyncMock(return_value=True)
    extractor = MagicMock()
    extractor.extract.return_value = ExtractedContent(
        text="", title=None, page_count=1, word_count=0, extraction_method=method
    )
    server = DocumentProcessor(store, max_workers=1, indexer=indexer, extractor=extractor)
    await server.start(recover=False)
    try:
        await server.enqueue(doc_id, path)
        await asyncio.wait_for(started.wait(), timeout=2)
        snapshot = singletons.get_document_store().processing_snapshot(doc_id)
        assert snapshot.extraction_status == ExtractionStatus.EXTRACTED
        assert snapshot.indexing
        assert cli.get_status(doc_id)["status"] == "processing"
        assert await cli.wait_for(doc_id, timeout=0.01) is None
        assert await server.wait_for(doc_id, timeout=0.01) is None

        if outcome == "interrupted":
            await server.stop(timeout=0.01)
            assert singletons.get_document_store().read(doc_id).extraction_status == (
                ExtractionStatus.EXTRACTED
            )
        else:
            waiter = asyncio.create_task(cli.wait_for(doc_id, timeout=2))
            release.set()
            result = await waiter
            assert result is not None
            expected = (
                ProcessingStatus.COMPLETED if outcome == "success" else ProcessingStatus.FAILED
            )
            assert result.status == expected
            status = (
                ExtractionStatus.INDEXED if outcome == "success" else ExtractionStatus.EXTRACTED
            )
            assert singletons.get_document_store().read(doc_id).extraction_status == status
    finally:
        release.set()
        await server.stop()


async def test_legacy_extracted_and_superseded_attempts(registry):
    store, cli, doc_id, _ = registry
    store.update(doc_id, extraction_status=ExtractionStatus.EXTRACTED)
    assert (await cli.wait_for(doc_id, timeout=0.01)).status == ProcessingStatus.COMPLETED
    previous = store.start_processing_attempt(doc_id, indexing=True)
    current = store.start_processing_attempt(doc_id, indexing=True)
    store.update(doc_id, extraction_status=ExtractionStatus.EXTRACTED)
    store.finish_indexing_attempt(doc_id, previous, "stale failure")
    assert await cli.wait_for(doc_id, timeout=0.01) is None
    store.finish_indexing_attempt(doc_id, current, None)
    assert (await cli.wait_for(doc_id, timeout=0.01)).status == ProcessingStatus.COMPLETED
