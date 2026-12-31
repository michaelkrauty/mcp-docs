"""Document processing queue and processor."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from mcp_docs.extraction import ContentExtractor
from mcp_docs.models import (
    Document,
    DocumentNotFoundError,
    DocumentStatus,
    DocumentType,
    ExtractedContent,
    ExtractionStatus,
    SourceChangedError,
)
from mcp_docs.scanning.scanner import DocumentScanner, ScanResult
from mcp_docs.settings import settings
from mcp_docs.storage.database import DocumentStore, compute_file_hash

if TYPE_CHECKING:
    from mcp_docs.indexing import DocumentIndexer

logger = logging.getLogger(__name__)

# Error messages containing these substrings indicate permanent failures
# that should NOT be retried on server restart.
_PERMANENT_FAILURE_MARKERS = (
    "DRM-protected",
    "Microsoft IRM",
    "DRM license server",
)

# Recovery runs whenever a server starts, which can be many times a day, so it
# retries a failed document only after this long.
_FAILED_RETRY_INTERVAL = timedelta(days=1)

# Older versions recorded a cancellation as FAILED with this exact error
# message (before the dedicated CANCELLED status existed). Recovery migrates
# such rows to CANCELLED so a cancellation is not re-enqueued after an upgrade.
_LEGACY_CANCELLED_ERROR = "Processing cancelled"

# How many versions of a file one attempt reads if it changes all the time, like a log.
# The last one is indexed even if it is out of date by the time that it is embedded.
_MAX_VERSIONS = 3

# Maximum number of documents that can be queued for processing
# Prevents unbounded memory growth if documents are queued faster than processed
DEFAULT_MAX_QUEUE_SIZE = 10000


def _is_permanent_failure(error_msg: str) -> bool:
    """Check if an extraction error indicates a permanent, non-retriable failure."""
    return any(marker in error_msg for marker in _PERMANENT_FAILURE_MARKERS)


def _file_state(path: Path) -> tuple[int, ...] | None:
    """What every change of a file changes, also one that is undone right away."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class ProcessingStatus(str, Enum):
    """Outcome of processing a document."""

    COMPLETED = "completed"
    FAILED = "failed"
    # Another process claimed the document, or it was queued again or deleted meanwhile.
    SKIPPED = "skipped"


@dataclass
class ProcessingTask:
    """A document processing task."""

    document_id: UUID
    attempt: str
    priority: int = 0
    queued_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __lt__(self, other: ProcessingTask) -> bool:
        """Higher priority (lower number) comes first, then earlier queue time."""
        if self.priority != other.priority:
            return self.priority < other.priority
        return self.queued_at < other.queued_at


@dataclass
class ProcessingResult:
    """Result of document processing."""

    document_id: UUID
    status: ProcessingStatus
    error: str | None = None


class DocumentProcessor:
    """
    Background workers that extract and index documents.

    The queue itself is in memory. Documents waiting in it are marked queued in
    the registry, so recover() can take over what an earlier process left behind.

    Usage:
        processor = DocumentProcessor(document_store)
        await processor.start()
        await processor.enqueue(document_id)
        await processor.stop()
    """

    def __init__(
        self,
        document_store: DocumentStore,
        max_workers: int | None = None,
        extractor: ContentExtractor | None = None,
        on_complete: Callable[[ProcessingResult], None] | None = None,
        max_queue_size: int = DEFAULT_MAX_QUEUE_SIZE,
        indexer: DocumentIndexer | None = None,
        *,
        require_indexing: bool = False,
    ):
        """
        Initialize processor.

        Args:
            document_store: DocumentStore for updating document status
            max_workers: Number of concurrent workers (default from settings)
            extractor: ContentExtractor instance (created if not provided)
            on_complete: Optional callback when processing completes
            max_queue_size: Max documents in queue (prevents OOM during bulk imports)
            indexer: Optional DocumentIndexer for automatic indexing after extraction
            require_indexing: Report automatic indexing failures to on_complete
        """
        self.document_store = document_store
        self.max_workers = max_workers or settings.max_workers
        self.extractor = extractor or ContentExtractor()
        self.on_complete = on_complete
        self.max_queue_size = max_queue_size
        self.indexer = indexer
        self.require_indexing = require_indexing

        # enqueue() keeps the bound. A worker that hands a file over to another
        # document must not wait for room, which it may be the only one to make.
        self.queue: asyncio.PriorityQueue[ProcessingTask] = asyncio.PriorityQueue()
        self._room = asyncio.Event()

        # Worker management
        self._workers: list[asyncio.Task] = []
        self._busy: set[asyncio.Task] = set()
        self._running = False

        # Queue inspection and deferred submissions never need extraction threads.
        self._executor: ThreadPoolExecutor | None = None

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self.max_workers, thread_name_prefix="doc-extract-"
            )
        return self._executor

    async def start(self) -> None:
        """Start the background workers."""
        if self._workers:
            return
        self._running = True
        self._workers = [asyncio.create_task(self._worker()) for _ in range(self.max_workers)]
        logger.info(f"Started {self.max_workers} document processing workers")

    async def recover(self) -> None:
        """Take over what earlier processes left behind: queued, interrupted, failed or unindexed.

        Documents that a running process has in its queue or works on are left
        to it. Failed ones are retried after the others, as a fault may have
        been fixed since. Those of deleted files are left out, and CANCELLED
        ones, which a user cancelled.
        """
        taken: set[UUID] = set()
        running = self._running
        for status in (
            ExtractionStatus.QUEUED,
            ExtractionStatus.PROCESSING,
            ExtractionStatus.EXTRACTED,
            ExtractionStatus.FAILED,
        ):
            for doc in self.document_store.iter_all(extraction_status=status):
                await asyncio.sleep(0)  # Requests are answered in between.
                # Workers can finish during this pass. Do not immediately retry
                # our own failed indexing when we reach the extracted rows.
                if running and not self._running:
                    return
                if (
                    doc.id in taken
                    or doc.status == DocumentStatus.DELETED
                    or doc.extraction_status != status
                ):
                    continue
                if status == ExtractionStatus.FAILED:
                    error = doc.extraction_error or ""
                    if error == _LEGACY_CANCELLED_ERROR:
                        self.document_store.update(
                            doc.id,
                            extraction_status=ExtractionStatus.CANCELLED,
                            extraction_error=None,
                        )
                        continue
                    if (
                        _is_permanent_failure(error)
                        or datetime.now(UTC) - doc.indexed_at < _FAILED_RETRY_INTERVAL
                    ):
                        continue
                if self.document_store.is_being_processed(doc.id):
                    continue
                if self._is_full() and (not self._running or not await self._wait_for_room()):
                    return
                # Another server that starts now may have been faster.
                if attempt := self.document_store.mark_queued(doc.id, previous=doc):
                    priority = 2 if status == ExtractionStatus.FAILED else 1
                    self.queue.put_nowait(ProcessingTask(doc.id, attempt, priority))
                    taken.add(doc.id)
        if taken:
            logger.info(f"Queued {len(taken)} documents left by an earlier process")

    async def stop(self, timeout: float = 10.0) -> None:
        """
        Stop the workers. A document whose extraction this cuts short is queued again.

        Args:
            timeout: Seconds that busy workers get to finish their document
        """
        self._running = False
        self._room.set()
        if self._busy:
            await asyncio.wait(set(self._busy), timeout=timeout)
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        # The process can outlive this processor. A replacement must be able to
        # recover submissions which never made it to a worker's finally block.
        while not self.queue.empty():
            task = self.queue.get_nowait()
            try:
                self.document_store.release_attempt(task.document_id, task.attempt)
            finally:
                self.queue.task_done()
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
        logger.info("Document processing workers stopped")

    async def enqueue(self, document_id: UUID, priority: int = 0, timeout: float = 30.0) -> bool:
        """
        Add document to processing queue.

        Args:
            document_id: Document UUID
            priority: Lower number = higher priority (default 0)
            timeout: Max time to wait if queue is full (seconds)

        Returns:
            True if submitted or already taken, False on timeout or shutdown.
            A rejected submission does not change the persisted processing state.

        Raises:
            DocumentNotFoundError: If the document is not registered
        """
        try:
            async with asyncio.timeout(timeout):
                if not await self._wait_for_room():
                    return False
        except TimeoutError:
            logger.warning(f"Queue full ({self.queue.qsize()}), not taking {document_id}")
            return False
        with suppress(SourceChangedError):  # Already taken or finished while waiting.
            self._submit(document_id, priority)
        return True

    async def _wait_for_room(self) -> bool:
        while self._is_full():
            self._room.clear()
            await self._room.wait()
            if not self._running:
                return False
        return True

    def _is_full(self) -> bool:
        return 0 < self.max_queue_size <= self.queue.qsize()

    def _submit(self, document_id: UUID, priority: int = 0) -> None:
        """Queue a document at once, however many there are."""
        attempt = self.document_store.mark_queued(document_id, pending=True)
        if attempt is None:
            if self.document_store.read(document_id) is None:
                raise DocumentNotFoundError(f"Document not found: {document_id}")
            raise SourceChangedError(f"Document no longer pending: {document_id}")
        self.queue.put_nowait(ProcessingTask(document_id, attempt, priority))
        logger.debug(f"Enqueued document {document_id} for processing")

    async def _worker(self) -> None:
        """Process queued documents until the processor stops."""
        worker = asyncio.current_task()
        assert worker is not None
        while self._running:
            task = await self.queue.get()
            self._room.set()
            self._busy.add(worker)
            try:
                result = await self._process(task)
                if self.on_complete:
                    self.on_complete(result)
            except Exception:
                logger.exception(f"Processing {task.document_id} ended unexpectedly")
            finally:
                self._busy.discard(worker)
                self.queue.task_done()

    async def _process(self, task: ProcessingTask) -> ProcessingResult:
        """Extract and index one document, unless another process has claimed it."""
        store, document_id, attempt = self.document_store, task.document_id, task.attempt
        try:
            if not store.claim(document_id, attempt, require_current=True):
                return ProcessingResult(document_id, ProcessingStatus.SKIPPED)
            started = datetime.now(UTC)
            try:
                result = await self._process_claimed(document_id, attempt)
            except asyncio.CancelledError:
                # The document was interrupted, which is no failure of its own.
                store.end_processing_attempt(document_id, attempt, ExtractionStatus.QUEUED)
                raise
            except Exception as e:
                logger.error(f"Processing failed for {document_id}: {e}")
                # A file that keeps changing is still waiting for its turn.
                waiting = isinstance(e, SourceChangedError)
                status = ExtractionStatus.QUEUED if waiting else ExtractionStatus.FAILED
                store.end_processing_attempt(document_id, attempt, status, str(e))
                return ProcessingResult(document_id, ProcessingStatus.FAILED, str(e))
            elapsed = (datetime.now(UTC) - started).total_seconds()
            logger.info(f"Processing {document_id} {result.status.value} in {elapsed:.2f}s")
            return result
        finally:
            store.release_attempt(document_id, attempt)

    async def _process_claimed(self, document_id: UUID, attempt: str) -> ProcessingResult:
        """Process a document's file as it is now, and start over if it changes meanwhile.

        If someone else notices the change first, and queues the document again or
        deletes it, that ends this attempt without a trace.
        """
        for version in range(_MAX_VERSIONS + 1):
            document = self.document_store.read_owned(document_id, attempt)
            if document is None:
                break
            if version == _MAX_VERSIONS:
                raise SourceChangedError(f"File keeps changing while it is read: {document.path}")
            logger.info(f"Processing document {document_id}: {document.path}")
            try:
                current = await self._follow_file(document, attempt)
                content = await self._extract(current)
                is_last = version == _MAX_VERSIONS - 1
                return await self._publish(current, attempt, content, verify_source=not is_last)
            except SourceChangedError as e:
                logger.info(f"Document {document_id} is not up to date: {e}")
        return ProcessingResult(document_id, ProcessingStatus.SKIPPED)

    async def _hash_file(self, path: Path) -> str | None:
        """Hash the present content of a file, if there is one."""
        if path.is_file():
            with suppress(FileNotFoundError):  # It can vanish at any time.
                return await asyncio.get_running_loop().run_in_executor(
                    self._get_executor(), compute_file_hash, path
                )
        return None

    async def _follow_file(self, document: Document, attempt: str) -> Document:
        """Register the present content of a file, which may have changed while it waited."""
        path = Path(document.path)
        content_hash = await self._hash_file(path)
        if content_hash is None or content_hash == document.content_hash:
            return document  # The extractor reports a missing file.
        if self.document_store.get_by_hash(content_hash) is None:
            return self.document_store.follow_content(
                document, attempt, content_hash, path.stat().st_size
            )
        await self._hand_over(document, attempt, content_hash)
        raise SourceChangedError("Its file had the content of another document")

    async def _hand_over(self, document: Document, attempt: str, content_hash: str) -> None:
        """Sort out whose the present content of a file is, as a scan does."""
        store, indexer = self.document_store, self.indexer
        result = ScanResult(root_path=document.document_root or "", scanned_at=datetime.now(UTC))
        async with indexer.collection_operation(write=True) if indexer else nullcontext():
            # Both the lock and hashing can take long. Check ownership last,
            # before reconciliation can retire this document or move another.
            if await self._hash_file(Path(document.path)) != content_hash:
                return
            current = store.read_owned(document.id, attempt)
            if current is None or current.path != document.path:
                return
            pending = await DocumentScanner(store).reconcile(
                Path(current.path),
                content_hash,
                current.document_root,
                result,
                indexer.delete_document_index if indexer else None,
                indexer.relocate_document if indexer else None,
            )
        for error in result.errors:
            logger.warning(error)
        for document_id in pending:
            with suppress(DocumentNotFoundError, SourceChangedError):
                self._submit(document_id)

    async def _extract(self, document: Document) -> ExtractedContent:
        """Read a document's file, whose text has to be that of the registered content.

        Otherwise no later scan could tell that the index holds something else. Nor
        does a failure count that comes from a file which changed or moved meanwhile.
        """
        path = Path(document.path)
        before = _file_state(path)
        try:
            # Run extraction in shared thread pool (blocking I/O)
            content = await asyncio.get_running_loop().run_in_executor(
                self._get_executor(), self.extractor.extract, path
            )
        except Exception as e:
            if await self._is_outdated(document, before):
                raise SourceChangedError("Its file changed or moved while it was read") from e
            raise
        if before is None or await self._is_outdated(document, before):
            raise SourceChangedError("Its file changed or moved while it was read")
        return content

    async def _is_outdated(self, document: Document, state: tuple[int, ...] | None) -> bool:
        """Whether a document's file has moved, or is or was changed after it had this state."""
        path = Path(document.path)
        content_hash = await self._hash_file(path)
        current = self.document_store.read(document.id)
        return (
            _file_state(path) != state
            or content_hash not in (None, document.content_hash)
            or (current is not None and current.path != document.path)
        )

    async def _publish(
        self, document: Document, attempt: str, content: ExtractedContent, *, verify_source: bool
    ) -> ProcessingResult:
        """Record what was extracted and index it."""
        store, indexer = self.document_store, self.indexer
        try:
            extracted = store.complete_extraction(document, attempt, content)
        except (sqlite3.OperationalError, OSError) as e:
            # The file was readable. Retry publication on the next scan even if
            # the source has not changed since this attempt.
            store.end_processing_attempt(document.id, attempt, ExtractionStatus.QUEUED, str(e))
            return ProcessingResult(document.id, ProcessingStatus.FAILED, str(e))
        if indexer is None:
            return ProcessingResult(document.id, ProcessingStatus.COMPLETED)

        required = extracted.requires_visuals(content.extraction_method)
        try:
            points = await indexer.index_document(
                document.id,
                content.text,
                expected_content_hash=document.content_hash,
                verify_source=verify_source,
                mark_indexed=False,
                page_starts=content.page_starts,
                unread_pages=content.unread_pages,
            )
            logger.debug(f"Indexed document {document.id}: {points} points")
            await self._index_visuals(indexer, extracted, content.extraction_method)
        except SourceChangedError:
            raise
        except Exception as e:
            # The extraction succeeded. Keep it eligible for `docs index`.
            store.end_processing_attempt(document.id, attempt, ExtractionStatus.EXTRACTED, str(e))
            if self.require_indexing or required:
                return ProcessingResult(document.id, ProcessingStatus.FAILED, str(e))
            logger.warning(f"Auto-indexing failed for {document.id}: {e}")
        else:
            store.complete_indexing(extracted, attempt)
        return ProcessingResult(document.id, ProcessingStatus.COMPLETED)

    async def _index_visuals(
        self, indexer: DocumentIndexer, document: Document, extraction_method: str
    ) -> None:
        """Embed images of pages. Only documents without searchable text fail if that does."""
        if document.doc_type not in {DocumentType.IMAGE, DocumentType.PDF}:
            return
        try:
            await indexer.index_document_visuals(
                document, force=True, extraction_method=extraction_method
            )
        except SourceChangedError:
            raise
        except Exception as e:
            if document.requires_visuals(extraction_method):
                raise RuntimeError(f"Visual indexing failed: {e}") from e
            logger.warning(f"Visual indexing failed for {document.id}, text kept: {e}")
