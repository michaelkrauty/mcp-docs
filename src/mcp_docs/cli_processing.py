"""Short-lived queue for one CLI invocation, isolated from server recovery."""

from pathlib import Path
from uuid import UUID

from mcp_docs import singletons
from mcp_docs.cli_format import Printer
from mcp_docs.processing import DocumentProcessor, ProcessingResult, ProcessingStatus


class CliProcessor(DocumentProcessor):
    """Hold what registration or a scan submits, then process just that.

    Until drain() starts the workers, documents are only marked queued, which is
    all that --no-wait needs.
    """

    def __init__(self, out: Printer) -> None:
        super().__init__(
            singletons.get_document_store(),
            on_complete=self._finished,
            max_queue_size=0,  # Unlimited: everything is known before the first one is processed.
            require_indexing=True,
        )
        self.out = out
        self.paths: dict[UUID, Path] = {}
        self.errors: dict[UUID, str | None] = {}

    def _submit(self, document_id: UUID, priority: int = 0) -> None:
        super()._submit(document_id, priority)
        document = self.document_store.read(document_id)
        if document is not None:
            self.paths[document_id] = Path(document.path)
            self.errors[document_id] = "Processing did not finish"

    def _finished(self, result: ProcessingResult) -> None:
        path = self.paths[result.document_id]
        self.errors[result.document_id] = result.error
        if result.status == ProcessingStatus.COMPLETED:
            self.out.note(f"Processed {path}")
        elif result.status == ProcessingStatus.SKIPPED:
            self.out.note(f"Skipped {path}, changed or taken by another process meanwhile")

    async def drain(self) -> dict[str, tuple[Path, str | None]]:
        """Process what was submitted, and return the path and any error of each document."""
        if not self.paths:
            return {}
        self.out.note(f"Processing {len(self.paths)} document(s)")
        self.indexer = await singletons.get_document_indexer()
        await self.start()
        try:
            await self.queue.join()
        finally:
            await self.stop(timeout=0)
        return {str(key): (path, self.errors[key]) for key, path in self.paths.items()}
