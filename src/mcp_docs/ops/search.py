"""Search operations: hybrid, keyword, similarity, and chunk listing."""

import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchPhrase, MatchValue
from vector_core import parse_uuid_or_none, validate_limit
from vector_core.errors import ErrorCode, error_response

from mcp_docs.models import DocumentNotFoundError
from mcp_docs.ops._common import DEFAULT_DEPS, Deps
from mcp_docs.ops._validation import validate_doc_type

if TYPE_CHECKING:
    from mcp_docs.search.engine import Modality

logger = logging.getLogger(__name__)

MODALITIES: tuple[Literal["text", "visual", "all"], ...] = ("text", "visual", "all")
MAX_QUERY_IMAGE_BYTES = 50 * 1024 * 1024


async def search_documents(
    query: str = "",
    limit: int = 10,
    doc_type: str | None = None,
    tags: list[str] | None = None,
    include_chunks: bool = True,
    modality: str = "text",
    image_path: str | None = None,
    similar_to: str | None = None,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> list[dict] | dict:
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
        return await find_similar_documents(similar_to, limit=limit, deps=deps)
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
            limit=limit,
            doc_type=doc_type_value,
            tags=tags,
            include_chunks=include_chunks,
            modality=cast("Modality", modality),
            image=image,
        )
    except ValueError as e:
        return error_response(ErrorCode.VALIDATION_FAILED, str(e))

    return [r.to_dict() for r in results]


async def keyword_search(
    keyword: str,
    limit: int = 100,
    doc_type: str | None = None,
    search_filename: bool = True,
    search_content: bool = True,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> list[dict] | dict:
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

    keyword = keyword.strip()
    limit = min(max(1, limit), 1000)

    engine = await deps.search_engine()
    async with engine.collection_operation(write=False):
        collection_name = engine.collection_name
        await engine.ensure_keyword_indexes(collection_name)
    assert engine.storage is not None
    client = await engine.storage.get_client()

    # Build filter conditions for keyword matching. A phrase condition on the
    # full-text index matches the keyword's words, in order, ignoring case.
    should_conditions = []
    if search_content:
        should_conditions.append(FieldCondition(key="content", match=MatchPhrase(phrase=keyword)))
    if search_filename:
        should_conditions.append(FieldCondition(key="filename", match=MatchPhrase(phrase=keyword)))

    # Build must conditions for additional filters
    must_conditions = [FieldCondition(key="type", match=MatchAny(any=["document", "doc_chunk"]))]
    if doc_type_value:
        must_conditions.append(
            FieldCondition(key="doc_type", match=MatchValue(value=doc_type_value))
        )

    # Scroll through matching points, paginating until we have `limit` distinct
    # documents or the matches are exhausted. keyword_search matches points (one
    # summary point plus one per chunk per document), so a single over-fetched
    # page can be filled by a few content-heavy documents whose chunks all match,
    # leaving other matching documents undiscovered. Following the scroll offset
    # avoids silently dropping them. Pages bound memory without limiting coverage.
    scroll_filter = Filter(should=[*should_conditions], must=[*must_conditions])
    page_size = min(max(limit * 2, 64), 512)
    # Return only the metadata fields the result uses. Fetching every scanned
    # chunk point's full `content` body while paginating would transfer large
    # text the result never reads, which is costly on the content-heavy matches
    # this pagination exists to handle. The filter still matches on content
    # server-side; this only limits what is returned.
    payload_fields = ["document_id", "filename", "path", "doc_type", "title", "tags"]

    # Deduplicate by document_id and build results
    seen_docs: set[str] = set()
    results: list[dict] = []
    offset = None
    while len(results) < limit:
        points, offset = await client.scroll(
            collection_name,
            scroll_filter=scroll_filter,
            limit=page_size,
            offset=offset,
            with_payload=payload_fields,
        )
        if not points:
            break

        for point in points:
            payload = point.payload or {}
            doc_id = payload.get("document_id", "")

            if doc_id in seen_docs:
                continue
            seen_docs.add(doc_id)

            results.append(
                {
                    "document_id": doc_id,
                    "filename": payload.get("filename", ""),
                    "path": payload.get("path", ""),
                    "doc_type": payload.get("doc_type", ""),
                    "title": payload.get("title"),
                    "tags": payload.get("tags", []),
                }
            )

            if len(results) >= limit:
                break

        if offset is None:
            break

    return results


async def find_similar_documents(
    document_id: str,
    limit: int = 10,
    *,
    deps: Deps = DEFAULT_DEPS,
) -> list[dict] | dict:
    """Find documents similar to a given document."""
    uuid = parse_uuid_or_none(document_id)
    if uuid is None:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid document ID: {document_id}")

    engine = await deps.search_engine()
    limit = validate_limit(limit)

    try:
        results = await engine.find_similar(
            document_id=uuid,
            limit=limit,
        )
    except DocumentNotFoundError:
        return error_response(ErrorCode.NOT_FOUND, f"Document not found in index: {document_id}")

    return [r.to_dict() for r in results]


async def get_document_chunks(document_id: str, *, deps: Deps = DEFAULT_DEPS) -> list[dict] | dict:
    """Get all indexed chunks for a document."""
    uuid = parse_uuid_or_none(document_id)
    if uuid is None:
        return error_response(ErrorCode.INVALID_UUID, f"Invalid document ID: {document_id}")

    engine = await deps.search_engine()
    chunks = await engine.get_document_chunks(uuid)

    return [c.to_dict() for c in chunks]
