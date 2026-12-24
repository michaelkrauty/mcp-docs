"""Injectable service providers and helpers shared by the operations."""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vector_core import parse_uuid_or_none
from vector_core.errors import ErrorCode, error_response

from mcp_docs import singletons

if TYPE_CHECKING:
    from vector_core.facts import SourceIntegrityManager

    from mcp_docs.indexing import DocumentIndexer
    from mcp_docs.models import Document
    from mcp_docs.processing import DocumentProcessor
    from mcp_docs.scanning import DocumentScanner
    from mcp_docs.search import DocumentSearchEngine
    from mcp_docs.storage.database import DocumentStore


@dataclass(frozen=True)
class Deps:
    """Providers for the services an operation needs.

    A provider left as ``None`` resolves to the process-wide singleton at call
    time. The CLI passes its own processor, so that it processes only what it
    submits and never starts the shared background workers.
    """

    get_document_store: Callable[[], DocumentStore] | None = None
    get_document_processor: Callable[[], Awaitable[DocumentProcessor]] | None = None
    get_document_indexer: Callable[[], Awaitable[DocumentIndexer]] | None = None
    get_document_scanner: Callable[[], Awaitable[DocumentScanner]] | None = None
    get_search_engine: Callable[[], Awaitable[DocumentSearchEngine]] | None = None
    get_integrity_manager: Callable[[], SourceIntegrityManager] | None = None

    def store(self) -> DocumentStore:
        return (self.get_document_store or singletons.get_document_store)()

    async def processor(self) -> DocumentProcessor:
        return await (self.get_document_processor or singletons.get_document_processor)()

    async def indexer(self) -> DocumentIndexer:
        return await (self.get_document_indexer or singletons.get_document_indexer)()

    async def scanner(self) -> DocumentScanner:
        return await (self.get_document_scanner or singletons.get_document_scanner)()

    async def search_engine(self) -> DocumentSearchEngine:
        return await (self.get_search_engine or singletons.get_search_engine)()

    def integrity_manager(self) -> SourceIntegrityManager:
        return (self.get_integrity_manager or singletons.get_integrity_manager)()


DEFAULT_DEPS = Deps()

# The message of an error names this many of the failures. Its details have all of them.
SHOWN_FAILURES = 20


def is_error(result: Any) -> bool:
    """Whether an operation result is an ``error_response`` dict."""
    return isinstance(result, dict) and "error_code" in result and "message" in result


def check_complete(result: dict, processing_errors: Sequence[str] = ()) -> dict:
    """The result of a bulk operation, or an error with it as details if a part failed.

    ``processing_errors`` are those of the documents that the operation submitted. The
    result does not have them itself, so they are added to the details.
    """
    if is_error(result):
        return result
    failed: list[str] = []
    for row in result["results"] if isinstance(result.get("results"), list) else [result]:
        if row.get("scan_error"):
            failed.append(row["scan_error"])
        for part in (row, row.get("scan_result"), row.get("visuals")):
            failed += (part or {}).get("errors") or []
    if processing_errors:
        failed += processing_errors
        result = {**result, "processing_errors": list(processing_errors)}
    if not failed:
        return result
    message = "\n".join(failed[:SHOWN_FAILURES])
    if len(failed) > SHOWN_FAILURES:
        message += f"\nand {len(failed) - SHOWN_FAILURES} more"
    return {"error_code": "incomplete", "message": message, "details": result}


def resolve_document(store: DocumentStore, target: str) -> Document | dict:
    """Find a document by its ID or the path of its file, or return an error."""
    uuid = parse_uuid_or_none(target)
    document = store.read(uuid) if uuid else None
    if document is None and target.strip():
        document = store.get_by_path(str(Path(os.path.expanduser(target)).resolve()))
    if document is None:
        return error_response(
            ErrorCode.NOT_FOUND,
            f"Document not found: {target} (pass a document ID or the path of a registered file)",
        )
    return document
