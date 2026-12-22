"""Content-hash lookups and reference verification."""

from vector_core.errors import ErrorCode, error_response

from mcp_docs.integration import (
    batch_verify_document_hashes,
    lookup_document_by_hash,
    verify_document_hash,
)
from mcp_docs.ops._common import DEFAULT_DEPS, Deps


async def lookup_hash(content_hash: str, *, deps: Deps = DEFAULT_DEPS) -> dict:
    """Look up a document by its content hash."""
    store = deps.store()
    result = lookup_document_by_hash(store, content_hash)

    if result is None:
        return error_response(
            ErrorCode.NOT_FOUND,
            f"No document found with hash: {content_hash[:16]}...",
        )

    return result


async def verify_document_reference(
    content_hash: str,
    check_file: bool = True,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Verify a document reference by its content hash."""
    store = deps.store()
    result = verify_document_hash(store, content_hash, check_file=check_file)
    return result.to_dict()


async def batch_verify_references(
    content_hashes: list[str],
    check_files: bool = True,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> list[dict]:
    """Verify multiple document references by their content hashes."""
    store = deps.store()
    results = batch_verify_document_hashes(store, content_hashes, check_files=check_files)
    return [r.to_dict() for r in results]
