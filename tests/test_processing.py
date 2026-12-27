"""Tests for the document processing queue, which processes share through the registry."""

import asyncio
import os
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import anyio
import pytest

from mcp_docs.models import (
    DocumentNotFoundError,
    DocumentStatus,
    ExtractedContent,
    ExtractionStatus,
    SourceChangedError,
)
from mcp_docs.processing import (
    DocumentProcessor,
    ProcessingStatus,
    ProcessingTask,
)
from mcp_docs.storage.database import DocumentStore, _process_key, compute_file_hash


@pytest.fixture
def store(tmp_path):
    store = DocumentStore(db_path=tmp_path / "documents.db")
    yield store
    store.close()


@pytest.fixture
def register(store, tmp_path):
    """Register a new text file."""

    def run(name="report.txt", text=None, **state):
        path = tmp_path / name
        path.write_text(text or f"Contents of {name}")
        document = store.register(path)
        return store.update(document.id, **state) if state else document

    return run


@pytest.fixture
def start(store):
    """Start processors that report to a list, and stop them afterwards."""
    processors = []

    async def run(**options):
        results = []
        processor = DocumentProcessor(store, on_complete=results.append, **options)
        processors.append(processor)
        await processor.start()
        return processor, results

    yield run
    assert not any(processor._workers for processor in processors), "stop() was not called"


def fake_indexer(store, **methods):
    """An indexer that only records what is indexed."""
    indexer = MagicMock(**methods)

    async def index(document_id, text, *, expected_content_hash, verify_source, mark_indexed):
        assert store.read(document_id).content_hash == expected_content_hash and not mark_indexed
        return 1

    indexer.index_document = AsyncMock(side_effect=index)
    return indexer


def owned_by(store, document, process_id):
    """Pretend that another process has queued or claimed a document."""
    conn = store._get_conn()
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO processing_attempts VALUES (?, ?)",
            (str(document.id), f"{_process_key(process_id)}:{uuid4()}"),
        )


async def drain(processor, *documents):
    for document in documents:
        assert await processor.enqueue(document.id)
    await asyncio.wait_for(processor.queue.join(), timeout=60)
    await processor.stop()


def test_task_ordering_by_priority():
    """Higher priority (lower number) tasks come first, then those queued earlier."""
    low, first, second = (ProcessingTask(uuid4(), Path("x"), priority) for priority in (10, 1, 1))
    assert sorted([low, second, first]) == [first, second, low]


class TestProcessing:
    async def test_extracts_queued_documents(self, store, register, start):
        documents = [register("a.txt", "three words here"), register("b.md", "# Title\n\ntext")]
        processor, results = await start()
        await drain(processor, *documents)
        assert {result.document_id for result in results} == {doc.id for doc in documents}
        assert {result.status for result in results} == {ProcessingStatus.COMPLETED}
        text, markdown = (store.read(document.id) for document in documents)
        assert (text.extraction_status, text.word_count) == ("extracted", 3)
        assert markdown.title == "Title"

    async def test_failure_is_recorded(self, store, register, start):
        document = register()
        Path(document.path).unlink()
        processor, results = await start()
        await drain(processor, document)
        (result,) = results
        assert result.status == ProcessingStatus.FAILED and "not found" in result.error
        failed = store.read(document.id)
        assert (failed.extraction_status, failed.extraction_error) == ("failed", result.error)

    @pytest.mark.parametrize("superseded", [False, True])
    async def test_failed_publication_leaves_work_pending(
        self, store, register, start, monkeypatch, superseded
    ):
        document = register()

        def full(*args):
            if superseded:
                token = store.mark_queued(document.id)
                assert store.claim(document.id, token)
            raise sqlite3.OperationalError("database or disk is full")

        with monkeypatch.context() as context:
            context.setattr(store, "complete_extraction", full)
            processor, results = await start()
            await drain(processor, document)
        (result,) = results
        assert result.status == ProcessingStatus.FAILED and "disk is full" in result.error
        current = store.read(document.id)
        if superseded:
            assert (current.extraction_status, current.extraction_error) == ("processing", None)
            assert store.is_being_processed(document.id)
        else:
            assert (current.extraction_status, current.extraction_error) == ("queued", result.error)
            assert not store.is_being_processed(document.id)

    async def test_a_failing_callback_does_not_end_the_worker(self, store, register):
        callback = MagicMock(side_effect=[RuntimeError("callback"), None])
        processor = DocumentProcessor(store, max_workers=1, on_complete=callback)
        await processor.start()
        await drain(processor, register("a.txt"), register("b.txt"))
        assert callback.call_count == 2

    async def test_unknown_document_is_rejected(self, store):
        with pytest.raises(DocumentNotFoundError):
            await DocumentProcessor(store).enqueue(uuid4())

    async def test_full_queue_is_reported(self, store, register):
        processor = DocumentProcessor(store, max_queue_size=1)
        first, second = register("a.txt"), register("b.txt")
        assert await processor.enqueue(first.id)
        assert not await processor.enqueue(second.id, timeout=0.01)
        with anyio.move_on_after(0.01):
            await processor.enqueue(second.id)
        # It stays queued, for whoever takes it next.
        rejected = store.read(second.id)
        assert (rejected.extraction_status, rejected.extraction_error) == ("queued", None)
        assert store.is_being_processed(first.id) and not store.is_being_processed(second.id)

    async def test_timeout_leaves_a_newer_claim_alone(self, store, register):
        processor = DocumentProcessor(store, max_queue_size=1)
        first, second = register("first.txt"), register("second.txt")
        await processor.enqueue(first.id)
        waiting = asyncio.create_task(processor.enqueue(second.id, timeout=0.02))
        await asyncio.sleep(0)
        attempt = store.mark_queued(second.id)
        assert store.claim(second.id, attempt)
        assert not await waiting
        assert store.read_owned(second.id, attempt) is not None

    async def test_stop_releases_waiting_documents(self, store, register):
        processor = DocumentProcessor(store, max_workers=1)
        document = register()
        await processor.start()
        await processor.enqueue(document.id)
        await processor.stop()
        assert not store.is_being_processed(document.id)
        await asyncio.wait_for(processor.queue.join(), timeout=1)
        other = DocumentProcessor(store)
        await other.recover()
        assert other.queue.get_nowait().document_id == document.id

    async def test_delayed_submission_does_not_interrupt_another_worker(self, store, register):
        processor = DocumentProcessor(store, max_workers=1, max_queue_size=1)
        first, second = register("first.txt"), register("second.txt")
        await processor.enqueue(first.id)
        waiting = asyncio.create_task(processor.enqueue(second.id))
        await asyncio.sleep(0)
        attempt = store.mark_queued(second.id)
        assert store.claim(second.id, attempt)
        await processor.start()
        try:
            assert await asyncio.wait_for(waiting, timeout=10)
            await asyncio.wait_for(processor.queue.join(), timeout=10)
        finally:
            await processor.stop()
        assert store.read_owned(second.id, attempt) is not None

    async def test_submission_waits_for_room(self, store, register, start):
        processor, results = await start(max_workers=1, max_queue_size=1)
        await drain(processor, *(register(f"{number}.txt") for number in range(5)))
        assert {result.status for result in results} == {ProcessingStatus.COMPLETED}
        assert len(results) == 5

    async def test_moved_file_is_found_at_its_new_path(self, store, register, start):
        document = register("before.txt")
        processor, results = await start()
        await processor.stop()
        await processor.enqueue(document.id)
        path = Path(document.path)
        store.update(document.id, path=str(path.rename(path.with_name("after.txt"))))
        await processor.start()
        await asyncio.wait_for(processor.queue.join(), timeout=60)
        await processor.stop()
        assert [result.status for result in results] == [ProcessingStatus.COMPLETED]

    async def test_database_error_does_not_strand_a_document(
        self, monkeypatch, store, register, start
    ):
        document = register()
        processor, results = await start()
        with monkeypatch.context() as context:
            locked = sqlite3.OperationalError("database is locked")
            context.setattr(store, "claim", MagicMock(side_effect=locked))
            await drain(processor, document)
        assert not results and store.read(document.id).extraction_status == "queued"
        assert not store.is_being_processed(document.id)


class TestSharedRegistry:
    async def test_stale_queue_entry_does_not_take_a_newer_submission(self, store, register):
        document = register()
        processor = DocumentProcessor(store)
        await processor.enqueue(document.id)
        newer = store.mark_queued(document.id)
        await processor.start()
        try:
            await asyncio.wait_for(processor.queue.join(), timeout=10)
        finally:
            await processor.stop()
        assert store.claim(document.id, newer)

    async def test_late_handover_leaves_newer_registration_alone(
        self, store, register, start, monkeypatch
    ):
        owner, document = register("owner.txt"), register("old.txt")
        path = Path(document.path)
        path.write_text(Path(owner.path).read_text())
        processor, results = await start()
        hash_file = processor._hash_file
        calls = 0

        async def changing_hash(path):
            nonlocal calls
            calls += 1
            observed = await hash_file(path)
            if calls == 2:  # A newer submission arrives during the handover check.
                path.write_text("new registration")
                store.update(document.id, content_hash=compute_file_hash(path))
                store.mark_queued(document.id)
            return observed

        monkeypatch.setattr(processor, "_hash_file", changing_hash)
        await drain(processor, document)
        assert [result.status for result in results] == [ProcessingStatus.SKIPPED]
        current = store.read(document.id)
        assert (current.status, current.extraction_status) == ("active", "queued")
        assert current.content_hash == compute_file_hash(path)

    async def test_document_is_processed_by_one_process(self, store, register, start):
        document = register()
        extractor = MagicMock()
        processor, results = await start(extractor=extractor)
        other = DocumentStore(store.db_path)
        try:
            await processor.enqueue(document.id)
            assert other.claim(document.id, other.mark_queued(document.id))
            await asyncio.wait_for(processor.queue.join(), timeout=60)
        finally:
            other.close()
            await processor.stop()
        assert [result.status for result in results] == [ProcessingStatus.SKIPPED]
        extractor.extract.assert_not_called()
        assert store.read(document.id).extraction_status == "processing"  # Left to the other
        assert store.is_being_processed(document.id)

    async def test_file_changed_during_extraction_is_processed_again(self, store, register, start):
        document = register(text="first")
        path = Path(document.path)
        started, release = threading.Event(), threading.Event()
        extracted = []

        def extract(path):
            text = path.read_text()
            extracted.append(text)
            if text == "first":
                started.set()
                assert release.wait(60)
            return ExtractedContent(text=text, title=text, page_count=None, word_count=1)

        indexer = fake_indexer(store)
        extractor = MagicMock(extract=extract)
        processor, results = await start(max_workers=1, extractor=extractor, indexer=indexer)
        await processor.enqueue(document.id)
        assert await asyncio.to_thread(started.wait, 60)
        path.write_text("second")
        queued = ExtractionStatus.QUEUED
        store.update(
            document.id, content_hash=compute_file_hash(path), extraction_status=queued
        )
        await processor.enqueue(document.id)
        release.set()
        await asyncio.wait_for(processor.queue.join(), timeout=60)
        await processor.stop()

        assert [result.status.value for result in results] == ["skipped", "completed"]
        assert extracted == ["first", "second"]
        indexer.index_document.assert_awaited_once()
        assert indexer.index_document.await_args.args == (document.id, "second")
        current = store.read(document.id)
        assert (current.extraction_status, current.title) == ("indexed", "second")

    @pytest.mark.parametrize("noticed", [False, True])
    async def test_file_changed_during_indexing_stays_queued(
        self, store, register, start, noticed
    ):
        document = register()

        async def index(document_id, text, **kwargs):
            store.update(
                document_id, content_hash="changed", extraction_status=ExtractionStatus.QUEUED
            )
            if noticed:
                raise SourceChangedError("changed")
            return 1

        indexer = fake_indexer(store)
        indexer.index_document.side_effect = index
        processor, results = await start(indexer=indexer)
        await drain(processor, document)
        assert [result.status for result in results] == [ProcessingStatus.SKIPPED]
        current = store.read(document.id)
        assert (current.extraction_status, current.extraction_error) == ("queued", None)

    async def test_file_with_the_content_of_another_document(self, store, register, start):
        """That document takes over, also in a processor that does not index."""
        former = register("former.txt", "former", status=DocumentStatus.DELETED)
        document = register("report.txt", "report")
        Path(document.path).write_text("former")
        processor, results = await start()
        await drain(processor, document)
        assert [(result.document_id, result.status.value) for result in results] == [
            (document.id, "skipped"),
            (former.id, "completed"),
        ]
        assert store.get_by_path(document.path).id == former.id
        assert store.read(document.id).status == DocumentStatus.DELETED

    async def test_takeover_does_not_wait_for_room(self, monkeypatch, store, register, start):
        """The only worker would wait for itself."""
        former = register("former.txt", "former", status=DocumentStatus.DELETED)
        document, other = register("report.txt", "report"), register("other.txt")
        Path(document.path).write_text("former")
        started, release = threading.Event(), threading.Event()

        def slow_hash(path):
            if path.name == "report.txt":
                started.set()
                assert release.wait(60)
            return compute_file_hash(path)

        monkeypatch.setattr("mcp_docs.processing.queue.compute_file_hash", slow_hash)
        processor, results = await start(max_workers=1, max_queue_size=1)
        await processor.enqueue(document.id)
        assert await asyncio.to_thread(started.wait, 60)
        await processor.enqueue(other.id)
        assert not await processor.enqueue(other.id, timeout=0.01)  # Full
        release.set()
        await asyncio.wait_for(processor.queue.join(), timeout=20)
        await processor.stop()
        assert {(result.document_id, result.status.value) for result in results} == {
            (document.id, "skipped"),
            (other.id, "completed"),
            (former.id, "completed"),
        }

    async def test_interrupted_document_is_queued_again(self, store, register, start):
        document = register()
        started, release = threading.Event(), threading.Event()

        def extract(path):
            started.set()
            release.wait(60)

        processor, results = await start(extractor=MagicMock(extract=extract))
        await processor.enqueue(document.id)
        assert await asyncio.to_thread(started.wait, 60)
        await processor.stop(timeout=0)
        release.set()
        assert not results
        interrupted = store.read(document.id)
        assert (interrupted.extraction_status, interrupted.extraction_error) == ("queued", None)
        assert not store.is_being_processed(document.id)

    async def test_stop_lets_a_busy_worker_finish(self, store, register, start):
        document = register()
        started, release = threading.Event(), threading.Event()

        def extract(path):
            started.set()
            assert release.wait(60)
            return ExtractedContent(text="x", title=None, page_count=None, word_count=1)

        processor, results = await start(extractor=MagicMock(extract=extract))
        await processor.enqueue(document.id)
        assert await asyncio.to_thread(started.wait, 60)
        stopping = asyncio.create_task(processor.stop())
        await asyncio.sleep(0)
        release.set()
        await asyncio.wait_for(stopping, timeout=60)
        assert [result.status for result in results] == [ProcessingStatus.COMPLETED]
        assert store.read(document.id).extraction_status == "extracted"


class TestRecovery:
    @staticmethod
    def _queued(processor):
        return {processor.queue.get_nowait().document_id for _ in range(processor.queue.qsize())}

    async def test_takes_over_what_was_left_behind(self, store, register):
        waiting = register("waiting.txt")
        no_wait = register("no-wait.txt")
        interrupted = register("interrupted.txt", extraction_status=ExtractionStatus.PROCESSING)
        for document in (no_wait, interrupted):
            owned_by(store, document, process_id=2**22 + 1)  # No such process
        unindexed = register("extracted.txt", extraction_status=ExtractionStatus.EXTRACTED)
        for status in ("indexed", "cancelled"):
            register(f"{status}.txt", extraction_status=ExtractionStatus(status))
        register("deleted.txt", status=DocumentStatus.DELETED)
        processor = DocumentProcessor(store)
        await processor.recover()
        assert self._queued(processor) == {waiting.id, no_wait.id, interrupted.id, unindexed.id}
        assert store.read(interrupted.id).extraction_status == "queued"
        # They are now taken: another server that starts leaves them alone.
        second = DocumentProcessor(store)
        await second.recover()
        assert second.queue.empty()

    async def test_leaves_the_work_of_running_processes(self, store, register):
        for status in ("queued", "processing", "extracted"):
            document = register(f"{status}.txt", extraction_status=ExtractionStatus(status))
            owned_by(store, document, os.getppid())
        processor = DocumentProcessor(store)
        await processor.recover()
        assert processor.queue.empty()

    async def test_lets_the_server_answer_meanwhile(self, store, register):
        for number in range(20):
            register(f"{number}.txt")
        processor = DocumentProcessor(store)
        recovery = asyncio.create_task(processor.recover())
        turns = 0
        while not recovery.done():
            turns += 1
            await asyncio.sleep(0)
        assert processor.queue.qsize() == 20 and turns >= 20

    async def test_recovery_refills_a_bounded_queue_without_retrying_its_own_failures(
        self, store, register, start
    ):
        docs = [register(f"{i}.txt") for i in range(5)]
        indexer = fake_indexer(store)
        indexer.index_document.side_effect = RuntimeError("index offline")
        processor, results = await start(max_workers=1, max_queue_size=1, indexer=indexer)

        async def recover_all():
            await processor.recover()
            await processor.queue.join()

        recovery = asyncio.create_task(recover_all())
        idle_turns = 0
        try:
            while not recovery.done():
                await asyncio.sleep(0.01)
                # Whatever the speed of the host, one of the two always has something to do.
                idle_turns = 0 if processor._busy else idle_turns + 1
                assert idle_turns < 100, "Recovery and the worker wait for each other"
            await recovery
        finally:
            recovery.cancel()
            await processor.stop()
        assert sorted(r.document_id for r in results) == sorted(doc.id for doc in docs)
        assert store.queue_counts() == {"extracted": len(docs)}

    async def test_retries_failures_once_a_day(self, store, register):
        def fail(name, error, age):
            document = register(
                name, extraction_status=ExtractionStatus.FAILED, extraction_error=error
            )
            conn = store._get_conn()
            with conn:
                conn.execute(
                    "UPDATE documents SET indexed_at = ? WHERE id = ?",
                    ((datetime.now(UTC) - age).isoformat(), str(document.id)),
                )
            return document

        old = fail("old.txt", "boom", timedelta(days=2))
        fail("recent.txt", "boom", timedelta(hours=1))
        fail("drm.txt", "x is DRM-protected (Microsoft IRM)", timedelta(days=2))
        processor = DocumentProcessor(store)
        await processor.recover()
        assert self._queued(processor) == {old.id}
        assert store.read(old.id).extraction_error is None

    @pytest.mark.parametrize("error", ["transient", "DRM-protected"])
    async def test_recovery_leaves_a_new_failure_while_waiting_for_room(
        self, store, register, start, monkeypatch, error
    ):
        doc = register(extraction_status=ExtractionStatus.FAILED, extraction_error="transient")
        conn = store._get_conn()
        with conn:
            conn.execute(
                "UPDATE documents SET indexed_at = ? WHERE id = ?",
                ((datetime.now(UTC) - timedelta(days=2)).isoformat(), str(doc.id)),
            )
        processor, results = await start()

        async def retry_before_room_opens():
            attempt = store.mark_queued(doc.id)
            assert store.claim(doc.id, attempt)
            assert store.end_processing_attempt(doc.id, attempt, ExtractionStatus.FAILED, error)
            store.release_attempt(doc.id, attempt)
            return True

        monkeypatch.setattr(processor, "_is_full", lambda: True)
        monkeypatch.setattr(processor, "_wait_for_room", retry_before_room_opens)
        try:
            await processor.recover()
            assert processor.queue.empty() and not results
            latest = store.read(doc.id)
            assert (latest.extraction_status, latest.extraction_error) == ("failed", error)
        finally:
            await processor.stop()

    async def test_migrates_legacy_cancellation(self, store, register):
        """Old versions stored a cancellation as a failure with this error."""
        document = register(
            extraction_status=ExtractionStatus.FAILED, extraction_error="Processing cancelled"
        )
        processor = DocumentProcessor(store)
        await processor.recover()
        assert processor.queue.empty()
        migrated = store.read(document.id)
        assert (migrated.extraction_status, migrated.extraction_error) == ("cancelled", None)


class TestIndexing:
    @pytest.mark.parametrize("required", [False, True])
    async def test_failure_keeps_the_extraction(self, store, register, start, required):
        document = register()
        indexer = fake_indexer(store)
        indexer.index_document.side_effect = RuntimeError("index unavailable")
        processor, results = await start(indexer=indexer, require_indexing=required)
        await drain(processor, document)
        (result,) = results
        current = store.read(document.id)
        assert (current.extraction_status, current.extraction_error) == (
            "extracted",
            "index unavailable",
        )
        if required:
            assert (result.status, result.error) == (ProcessingStatus.FAILED, "index unavailable")
        else:
            assert result.status == ProcessingStatus.COMPLETED

    @pytest.mark.parametrize(("suffix", "method"), [("png", "image"), ("pdf", "visual_only")])
    @pytest.mark.parametrize("outcome", ["success", "error", "interrupted"])
    async def test_required_visuals_complete_a_document(
        self, store, register, start, suffix, method, outcome
    ):
        """Without them the document would count as indexed, but could not be found."""
        document = register(f"visual.{suffix}")
        started, release = asyncio.Event(), asyncio.Event()

        async def visuals(document, **kwargs):
            started.set()
            await release.wait()
            if outcome == "error":
                raise RuntimeError("render unavailable")
            return 1

        indexer = fake_indexer(
            store, index_document_visuals=visuals, supports_images=AsyncMock(return_value=True)
        )
        content = ExtractedContent(
            text="", title=None, page_count=1, word_count=0, extraction_method=method
        )
        extractor = MagicMock(extract=MagicMock(return_value=content))
        processor, results = await start(indexer=indexer, extractor=extractor)
        await processor.enqueue(document.id)
        await asyncio.wait_for(started.wait(), timeout=60)
        indexer.index_document.assert_awaited_once()
        assert store.read(document.id).extraction_status == "extracted"
        if outcome == "interrupted":
            await processor.stop(timeout=0)
            assert not results
        else:
            release.set()
            await asyncio.wait_for(processor.queue.join(), timeout=60)
            await processor.stop()
            expected = "completed" if outcome == "success" else "failed"
            assert [result.status.value for result in results] == [expected]
        expected = {
            "success": ("indexed", None),
            "error": ("extracted", "Visual indexing failed: render unavailable"),
            "interrupted": ("queued", None),
        }
        current = store.read(document.id)
        assert (current.extraction_status, current.extraction_error) == expected[outcome]
        assert not store.is_being_processed(document.id)

    @pytest.mark.parametrize(
        ("failure", "attempts"),
        [(RuntimeError("render unavailable"), 1), (SourceChangedError("tagged meanwhile"), 2)],
    )
    async def test_text_is_indexed_without_its_visuals(
        self, store, register, start, failure, attempts
    ):
        """But they are prepared once more if the document has changed meanwhile."""
        document = register("report.pdf")
        visuals = AsyncMock(side_effect=[failure, 1])
        indexer = fake_indexer(store, index_document_visuals=visuals)
        content = ExtractedContent(
            text="text", title=None, page_count=1, word_count=1, extraction_method="text"
        )
        extractor = MagicMock(extract=MagicMock(return_value=content))
        processor, results = await start(indexer=indexer, extractor=extractor)
        await drain(processor, document)
        assert [result.status for result in results] == [ProcessingStatus.COMPLETED]
        assert visuals.await_count == attempts
        current = store.read(document.id)
        assert (current.extraction_status, current.extraction_error) == ("indexed", None)
