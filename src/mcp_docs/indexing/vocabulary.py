"""Recover the docs contribution from canonical text points, not registry state."""

from collections import Counter
from collections.abc import AsyncIterator
from itertools import batched

from vector_core import GlobalVocabulary, QdrantStorage
from vector_core.storage import sparse_indices
from vector_core.storage.embedding_fragments import FRAGMENT_KEY, is_derived_fragment
from vector_core.storage.models import FieldCondition, Filter, MatchAny, MatchValue, Record

DOCS_CODEBASE_ID = "docs"
TEXT_POINT_TYPES = ["document", "doc_chunk"]


async def _text_points(
    storage: QdrantStorage,
    collection: str,
    document_ids: list[str] | None = None,
) -> AsyncIterator[tuple[str, Record]]:
    """Discover owners by metadata alone, then fetch text and sparse vectors in batches."""
    conditions = [FieldCondition(key="type", match=MatchAny(any=TEXT_POINT_TYPES))]
    fields = ["document_id", FRAGMENT_KEY]
    if document_ids is not None:
        conditions.append(FieldCondition(key="document_id", match=MatchAny(any=document_ids)))
        fields.extend(["type", "content"])
    async for record in storage.scroll_records(
        collection,
        conditions,
        payload_fields=fields,
        with_vectors=["sparse"] if document_ids is not None else False,
        limit=128 if document_ids is not None else 1000,
    ):
        payload = record.payload or {}
        if is_derived_fragment(payload):
            continue
        owner = payload.get("document_id")
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError(f"Text point {record.id} has no document ID")
        yield owner, record


async def stored_tokens(
    storage: QdrantStorage, collection: str, vocab: GlobalVocabulary, document_ids: list[str]
) -> AsyncIterator[tuple[str, str, set[str]]]:
    """Use the same split on recount and retirement, including pre-upgrade vectors."""
    async for owner, record in _text_points(storage, collection, document_ids):
        payload = record.payload or {}
        content = payload.get("content")
        indices = sparse_indices(record)
        if isinstance(content, str):
            tokens = vocab.registered_tokens(content, indices)
        else:
            # Do not guess an empty token set if neither representation is readable.
            recovered = vocab.vector_tokens("", indices)
            if recovered is None:
                raise ValueError(f"Text point {record.id} has no recoverable terms")
            tokens = recovered
        yield owner, payload["type"], tokens


async def without_chunks(
    storage: QdrantStorage, collection: str, document_ids: list[str]
) -> set[str]:
    """Which of these documents have no body text in the index."""
    if not document_ids:
        return set()
    client = await storage.get_client()
    # Much faster than reading the chunks, or than a filter for that many IDs.
    present = await client.facet(
        collection,
        key="document_id",
        facet_filter=Filter(must=[FieldCondition(key="type", match=MatchValue(value="doc_chunk"))]),
        limit=1_000_000,
        exact=True,
    )
    return set(document_ids) - {str(hit.value) for hit in present.hits}


async def recount_vocabulary(
    storage: QdrantStorage, collection: str, vocab: GlobalVocabulary | None
) -> dict:
    """Count under the caller's collection lock. Only replace the contribution with a full scan."""
    remaining: Counter[str] = Counter()
    async for owner, _ in _text_points(storage, collection):
        remaining[owner] += 1
    result = {
        "dry_run": vocab is None,
        "collection": collection,
        "documents": len(remaining),
        "text_points": remaining.total(),
    }
    if vocab is not None:
        # Scroll order scatters each document across pages. Bound the number of token sets
        # in memory without making a separate Qdrant request for every document.
        frequencies: Counter[str] = Counter()
        for batch in batched(remaining, 64):
            documents: dict[str, set[str]] = {owner: set() for owner in batch}
            async for owner, _, tokens in stored_tokens(storage, collection, vocab, list(batch)):
                documents[owner].update(tokens)
                remaining[owner] -= 1
            for terms in documents.values():
                frequencies.update(terms)
        if any(remaining.values()):
            raise RuntimeError("Document point counts changed during vocabulary repair")
        vocab.register_codebase_frequencies(DOCS_CODEBASE_ID, frequencies, len(remaining))
        result["terms"] = len(frequencies)
    return result
