"""Processing queue operations."""

from vector_core import parse_uuid_or_none
from vector_core.errors import ErrorCode, error_response

from mcp_docs.ops._common import DEFAULT_DEPS, Deps


async def get_processing_status(document_id: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Get processing status for a document."""
    uuid = parse_uuid_or_none(document_id)
    if uuid is None:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid document ID: {document_id}")

    processor = await deps.processor()
    return processor.get_status(uuid)


async def list_queued_documents(*, deps: Deps = DEFAULT_DEPS) -> list[dict]:
    """List documents currently in the processing queue."""
    processor = await deps.processor()
    return processor.list_queued()


async def wait_for_document(
    document_id: str,
    timeout: float = 300.0,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Wait for document processing to complete."""
    uuid = parse_uuid_or_none(document_id)
    if uuid is None:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid document ID: {document_id}")

    store = deps.store()
    if store.read(uuid) is None:
        return error_response(ErrorCode.NOT_FOUND, f"Document not found: {document_id}")

    processor = await deps.processor()
    result = await processor.wait_for(uuid, timeout=timeout)

    if result is None:
        return error_response(
            ErrorCode.TIMEOUT,
            f"Timeout waiting for document {document_id} to process",
            details={"document_id": document_id, "timeout_seconds": timeout},
        )

    return result.to_dict()


async def cancel_processing(document_id: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Cancel a queued document's processing."""
    uuid = parse_uuid_or_none(document_id)
    if uuid is None:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid document ID: {document_id}")

    processor = await deps.processor()
    success = processor.cancel(uuid)

    if success:
        return {"success": True, "document_id": document_id}
    else:
        return error_response(
            ErrorCode.CONFLICT,
            "Cannot cancel: document is not queued (it may be processing, "
            "already complete, failed, or cancelled)",
            details={"document_id": document_id},
        )
