"""Search operations: hybrid, keyword and similarity."""

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from vector_core import validate_limit
from vector_core.cli_utils import make_list_envelope
from vector_core.errors import (
    CircuitBreakerOpenError,
    EmbeddingServiceError,
    ErrorCode,
    error_response,
)

from mcp_docs.models import DocumentNotFoundError
from mcp_docs.ops._common import DEFAULT_DEPS, Deps, resolve_document
from mcp_docs.ops._validation import validate_doc_type

if TYPE_CHECKING:
    from mcp_docs.search.engine import Modality, SearchResult

MODALITIES: tuple[Literal["text", "visual", "all"], ...] = ("text", "visual", "all")
MAX_QUERY_IMAGE_BYTES = 50 * 1024 * 1024


def _envelope(results: "list[SearchResult]", limit: int) -> dict[str, Any]:
    """The first ``limit`` results, of which one more was requested to tell if there are more."""
    return make_list_envelope(
        [result.to_dict() for result in results[:limit]], truncated=len(results) > limit
    )


async def search_documents(
    query: str = "",
    limit: int = 10,
    doc_type: str | None = None,
    tags: list[str] | None = None,
    include_chunks: bool = True,
    modality: str = "text",
    image_path: str | None = None,
    similar_to: str | None = None,
    include_full_content: bool = False,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Search documents by text, image, or both, or by similarity to another document."""
    if similar_to is not None:
        conflicts = {
            "query": query.strip(),
            "image_path": image_path is not None,
            "doc_type": doc_type,
            "tags": tags,
            "modality": modality != "text",
        }
        if any(conflicts.values()):
            names = ", ".join(name for name, value in conflicts.items() if value)
            return error_response(
                ErrorCode.VALIDATION_FAILED, f"similar_to cannot be combined with: {names}"
            )
        return await find_similar_documents(
            similar_to, limit=limit, include_full_content=include_full_content, deps=deps
        )
    if modality not in MODALITIES:
        return error_response(
            ErrorCode.VALIDATION_FAILED,
            f"Invalid modality: {modality}. Valid values: {', '.join(MODALITIES)}",
        )
    if image_path is None and not query.strip():
        return error_response(ErrorCode.VALIDATION_FAILED, "Search query cannot be blank")
    doc_type_value, doc_type_error = validate_doc_type(doc_type)
    if doc_type_error is not None:
        return doc_type_error

    image = None
    engine = None
    if image_path is not None:
        path = Path(image_path).expanduser()
        if not image_path.strip() or not path.is_file():
            return error_response(
                ErrorCode.VALIDATION_FAILED, f"Query image is not a readable file: {image_path}"
            )
        engine = await deps.search_engine()
        if not await engine.supports_images():
            return error_response(
                ErrorCode.VALIDATION_FAILED,
                "Visual search requires an image-capable embedding profile",
            )
        try:
            if path.stat().st_size > MAX_QUERY_IMAGE_BYTES:
                return error_response(
                    ErrorCode.VALIDATION_FAILED, "Query image exceeds the 50 MiB size limit"
                )
        except OSError as e:
            return error_response(ErrorCode.VALIDATION_FAILED, f"Cannot read query image: {e}")
        from mcp_docs.indexing.visuals import normalize

        try:
            # Query images stay in memory; only indexed images enter the MediaStore.
            image = await asyncio.to_thread(normalize, path)
        except (OSError, ValueError, ImportError) as e:
            return error_response(ErrorCode.VALIDATION_FAILED, f"Cannot read query image: {e}")

    if engine is None:
        engine = await deps.search_engine()
    limit = validate_limit(limit)

    try:
        results = await engine.search(
            query=query,
            limit=limit + 1,
            doc_type=doc_type_value,
            tags=tags,
            include_chunks=include_chunks,
            modality=cast("Modality", modality),
            image=image,
            include_full_content=include_full_content,
        )
    except (EmbeddingServiceError, ValueError) as e:
        from vector_core.embeddings.client import (
            EmbeddingInputRejectedError,
            EmbeddingInputTooLongError,
            EmbeddingRequestTooLargeError,
        )

        refused = (
            EmbeddingInputRejectedError | EmbeddingInputTooLongError | EmbeddingRequestTooLargeError
        )
        fallback = None
        if (
            isinstance(e, EmbeddingServiceError | refused)
            and image is None
            and modality != "visual"
        ):
            fallback = await engine.search_sparse(
                query,
                limit=limit + 1,
                doc_type=doc_type_value,
                tags=tags,
                include_chunks=include_chunks,
                include_full_content=include_full_content,
            )
        if fallback is None:
            if isinstance(e, ValueError):
                return error_response(ErrorCode.VALIDATION_FAILED, str(e))
            raise
        result = _envelope(fallback, limit)
        problem = "Embedding service unavailable"
        if not isinstance(e, CircuitBreakerOpenError):
            problem = f"Embedding the query failed: {str(e).rstrip('.')}"
        result["notes"].append(f"{problem}. Searched text by keyword only.")
        return result

    return _envelope(results, limit)


async def keyword_search(
    keyword: str,
    limit: int = 20,
    doc_type: str | None = None,
    search_filename: bool = True,
    search_content: bool = True,
    include_full_content: bool = False,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Search documents for an exact word or phrase, ignoring case."""
    if not keyword or not keyword.strip():
        return error_response(ErrorCode.VALIDATION_FAILED, "Keyword cannot be empty")

    if not search_filename and not search_content:
        return error_response(
            ErrorCode.VALIDATION_FAILED,
            "At least one of search_filename or search_content must be True",
        )

    doc_type_value, doc_type_error = validate_doc_type(doc_type)
    if doc_type_error is not None:
        return doc_type_error

    limit = validate_limit(limit, default=20, maximum=1000)
    engine = await deps.search_engine()
    results = await engine.keyword_search(
        keyword.strip(),
        limit=limit + 1,
        doc_type=doc_type_value,
        search_filename=search_filename,
        search_content=search_content,
        include_full_content=include_full_content,
    )
    return _envelope(results, limit)


async def find_similar_documents(
    document_id: str,
    limit: int = 10,
    include_full_content: bool = False,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> dict:
    """Find documents similar to a given document."""
    document = resolve_document(deps.store(), document_id)
    if isinstance(document, dict):
        return document

    engine = await deps.search_engine()
    limit = validate_limit(limit)

    try:
        results = await engine.find_similar(
            document_id=document.id, limit=limit + 1, include_full_content=include_full_content
        )
    except DocumentNotFoundError:
        return error_response(ErrorCode.NOT_FOUND, f"Document not found in index: {document_id}")

    return _envelope(results, limit)
