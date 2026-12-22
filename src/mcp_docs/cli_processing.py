"""Short-lived queue for one CLI invocation, isolated from server recovery."""

import asyncio
from pathlib import Path
from uuid import UUID

from mcp_docs import singletons
from mcp_docs.cli_format import Printer
from mcp_docs.models import ExtractionStatus
from mcp_docs.processing import DocumentProcessor, ProcessingResult, ProcessingStatus
from mcp_docs.storage.database import DocumentStore


def queued_documents(store: DocumentStore) -> list[dict]:
    """The server's in-memory queue is not visible from a CLI process."""
    states = {ExtractionStatus.QUEUED, ExtractionStatus.PROCESSING}
    return [
        {
            "document_id": str(doc.id),
            "path": doc.path,
            "status": ExtractionStatus(doc.extraction_status).value,
        }
        for doc in store.iter_all(extraction_status=states)
    ]


class CliProcessor(DocumentProcessor):
    """Collect submissions from registration/scan, then drain just those IDs."""

    def __init__(self, out: Printer) -> None:
        super().__init__(
            singletons.get_document_store(), on_complete=self._finished, require_indexing=True
        )
        self.out = out
        self.pending: dict[UUID, Path] = {}
        self.failures: list[str] = []

    async def enqueue(
        self, document_id: UUID, path: Path, priority: int = 0, timeout: float = 30.0
    ) -> bool:
        # A modified file may still be marked indexed. Persist it as queued
        # even for --no-wait, without putting it on an in-memory worker queue.
        self.document_store.update(document_id, extraction_status=ExtractionStatus.QUEUED)
        self.pending[document_id] = path
        return True

    def _finished(self, result: ProcessingResult) -> None:
        path = self.pending.pop(result.document_id)
        if result.status != ProcessingStatus.COMPLETED:
            self.failures.append(f"{path}: {result.error or result.status.value}")
        else:
            self.out.note(f"Processed {path}")

    async def drain(self) -> None:
        if not self.pending:
            return
        self.out.note(f"Processing {len(self.pending)} document(s)")
        self.indexer = await singletons.get_document_indexer()
        await self.start(recover=False)
        try:
            for doc_id, path in list(self.pending.items()):
                if not await super().enqueue(doc_id, path):
                    self.failures.append(f"{path}: processing queue full")
            await self.queue.join()
        finally:
            await self.stop()
        if self.failures:
            raise RuntimeError("\n".join(self.failures))
        if self.pending:
            raise RuntimeError(f"Processing did not finish for {len(self.pending)} document(s)")

    async def wait_for(self, document_id: UUID, timeout: float = 300.0) -> ProcessingResult | None:
        # Server events cannot wake a CLI waiter. Poll the shared registry.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            result = self._terminal_result_from_db(document_id)
            remaining = deadline - loop.time()
            if result is not None or remaining <= 0:
                return result
            await asyncio.sleep(min(0.25, remaining))
