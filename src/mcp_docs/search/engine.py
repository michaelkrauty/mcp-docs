"""Hybrid document search engine using Qdrant."""

import asyncio
import logging
import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Literal, cast
from uuid import UUID

from vector_core import (
    EmbeddingClient,
    HybridSearcher,
    QdrantStorage,
    parse_uuid_or_none,
)
from vector_core.embeddings.global_vocab import GlobalVocabulary
from vector_core.embeddings.media import ImagePart, MultimodalInput, NormalizedImage, TextPart
from vector_core.embeddings.sparse import SparseVector
from vector_core.embeddings.tokenization import DEFAULT_STOP_TOKENS
from vector_core.search.rank_fusion import reciprocal_rank_fusion
from vector_core.storage.embedding_fragments import (
    FRAGMENT_KEY,
    fragment_marker,
    is_derived_fragment,
)
from vector_core.storage.embedding_migration import active_embedding_collection
from vector_core.storage.models import (
    FieldCondition,
    Filter,
    MatchAny,
    MatchPhrase,
    MatchValue,
)

from mcp_docs.embedding import EmbeddingCollection, embedding_operation
from mcp_docs.models import DocumentNotFoundError
from mcp_docs.payload_indexes import KEYWORD_SEARCH_INDEXES
from mcp_docs.settings import settings

logger = logging.getLogger(__name__)

Modality = Literal["text", "visual", "all"]
TEXT_TYPES = FieldCondition(key="type", match=MatchAny(any=["document", "doc_chunk"]))
VISUAL_MODALITY = FieldCondition(key="modality", match=MatchValue(value="visual"))
VISUAL_FILTERS = [
    FieldCondition(key="type", match=MatchAny(any=["doc_image", "doc_page"])),
    VISUAL_MODALITY,
]
# Exclude visuals rather than requiring modality=text: legacy text points omit it.
TEXT_FILTERS: list[FieldCondition | Filter] = [TEXT_TYPES, Filter(must_not=[VISUAL_MODALITY])]
NO_SPARSE = SparseVector(indices=[], values=[])

# A passage can hold tens of thousands of characters, so results show an excerpt.
EXCERPT_CHARS = 800
# How much of a document is read at once
READ_CHARS = 8000
# How much of an excerpt comes before the match it shows
LEAD_CHARS = 200
# Points fetched at once with their complete text
RETRIEVE_BATCH = 64
# Short filenames and titles easily outrank the passages that answer a question.
SUMMARY_WEIGHT = 0.8


def _plain_id(point_id: Any) -> int | str:
    """A point ID as stored, also if the client returned it as a UUID object."""
    return str(point_id) if isinstance(point_id, UUID) else cast(int | str, point_id)


def _caption(payload: dict) -> str:
    """The text part a visual point was embedded with."""
    source = payload.get("embedding_source")
    parts = source.get("parts") if isinstance(source, dict) else None
    for part in parts if isinstance(parts, list) else []:
        if isinstance(part, dict) and part.get("type") == "text":
            return str(part.get("text", ""))
    return ""


def _words(query: str) -> list[str]:
    return re.findall(r"[^\W_]+", query.lower())


def _find_words(pattern: str, text: str) -> Iterator[re.Match[str]]:
    """Whole words of a text, split and compared as by the full-text index."""
    return re.finditer(rf"(?<![^\W_])(?:{pattern})(?![^\W_])", text, re.IGNORECASE)


def _find_phrase(query: str, text: str) -> re.Match[str] | None:
    words = _words(query)
    pattern = r"[\W_]+".join(map(re.escape, words))
    return next(_find_words(pattern, text), None) if words else None


def _match_start(text: str, query: str) -> int | None:
    """Where a text matches a query best: at its phrase, or where most of its words are."""
    words = _words(query)
    if not words:
        return None
    if phrase := _find_phrase(query, text):
        return phrase.start()
    terms = {word for word in words if len(word) > 1} - DEFAULT_STOP_TOKENS or set(words)
    found = list(_find_words("|".join(map(re.escape, terms)), text))
    if not found:
        return None
    starts = [match.start() for match in found]

    def distinct(index: int) -> int:
        end = bisect_left(starts, starts[index] + EXCERPT_CHARS - LEAD_CHARS)
        return len({match.group().lower() for match in found[index:end]})

    return starts[max(range(len(found)), key=distinct)]


def _cut(text: str, end: int) -> int:
    """Where to cut a text, at the last line or word before ``end`` if one ends near it."""
    if end < len(text):
        for separator in "\n ":
            position = text.rfind(separator, end - LEAD_CHARS, end + 1)
            if position >= 0:
                return position
    return end


def _excerpt(text: str, match: int | None = None) -> tuple[int, int]:
    """Bounds of the excerpt around a match, or at the beginning, cut at a line or word."""
    if len(text) <= EXCERPT_CHARS:
        return 0, len(text)
    start, end = 0, EXCERPT_CHARS
    if match is not None and match > LEAD_CHARS:
        start = min(match - LEAD_CHARS, len(text) - EXCERPT_CHARS)
        end = start + EXCERPT_CHARS
        for separator in (r"\n\s*", r"\s+"):
            if cut := re.compile(separator).search(text, start - 1, match):
                start = cut.end()
                break
    end = _cut(text, end)
    return start, start + len(text[start:end].rstrip())


def _page_number(page_starts: list[int] | None, start: int, text: str) -> int | None:
    """The page of the first word of a text that starts at this offset in a document."""
    if not page_starts:
        return None
    word = re.search(r"[^\W_]", text)
    return bisect_right(page_starts, start + (word.start() if word else 0)) or 1


def _content_fields(payload: dict, query: str | None = None, full: bool = False) -> dict:
    """What a result shows of a point's passage, and where that lies in the document.

    The passage is the whole text the point retains, which ``full`` returns.
    """
    passage = payload.get("content") or _caption(payload)
    match = _match_start(passage, query) if query else None
    start, end = _excerpt(passage, match)
    fields: dict[str, Any] = {"page_number": payload.get("page_number")}
    marker = fragment_marker(payload)
    if marker and marker["count"] > 1:
        # A canonical sparse vector describes the complete retained source, whereas
        # its dense vector describes only the first span. Tell which one the
        # evidence is from, relative to that source.
        offset = marker["start"]
        span = {"start": offset, "end": marker["end"]}
        fields["embedding_span"] = fields["evidence_span"] = span
        fields["evidence_kind"] = "embedding_span"
        if match is not None:
            fields["evidence_span"] = {"start": offset + start, "end": offset + end}
            fields["evidence_kind"] = "keyword_excerpt"
        elif not is_derived_fragment(payload):
            end = min(end, marker["end"])
    if full:
        start, end = 0, len(passage)
    if isinstance(payload.get("char_start"), int):
        fields["char_start"] = payload["char_start"] + start
        fields["char_end"] = payload["char_start"] + end
        shown = start if match is None else match
        fields["page_number"] = _page_number(
            payload.get("page_starts"), payload["char_start"] + shown, passage[shown:]
        )
    fields["content_chars"] = len(passage)
    fields["truncated"] = end - start < len(passage)
    fields["content"] = passage[start:end]
    return fields


def _normalize_tag_filters(tags: list[str]) -> list[str]:
    """Normalize tag filters to match how tags are stored.

    DocumentStore lowercases and strips every tag on write, so a filter
    must do the same or a wrong-case tag (e.g. "Finance") silently
    matches nothing. Blank entries are dropped rather than matched.
    """
    normalized = (tag.lower().strip() for tag in tags)
    return [tag for tag in normalized if tag]


def _filters(doc_type: str | None, tags: list[str] | None) -> list[FieldCondition]:
    conditions = []
    if doc_type:
        conditions.append(FieldCondition(key="doc_type", match=MatchValue(value=doc_type)))
    for tag in _normalize_tag_filters(tags or []):
        conditions.append(FieldCondition(key="tags", match=MatchValue(value=tag)))
    return conditions


@dataclass
class SearchResult:
    """A single search result."""

    document_id: UUID
    point_type: str  # document, doc_chunk, doc_image or doc_page
    filename: str
    path: str
    title: str | None
    doc_type: str
    tags: list[str]
    content: str  # The passage, or an excerpt of it
    content_chars: int  # Length of the whole passage
    truncated: bool
    score: float | None = None  # Keyword matches are not ranked
    chunk_index: int | None = None
    section_title: str | None = None
    char_start: int | None = None
    char_end: int | None = None
    embedding_span: dict[str, int] | None = None
    evidence_span: dict[str, int] | None = None
    evidence_kind: str | None = None
    modality: str | None = None
    page_number: int | None = None
    media_sha256: str | None = None

    @classmethod
    def from_payload(
        cls, payload: dict, score: float | None = None, query: str | None = None, full: bool = False
    ) -> "SearchResult":
        """Build a result from a point. Raises ValueError if it names no valid document."""
        return cls(
            document_id=UUID(str(payload.get("document_id"))),
            point_type=payload.get("type", "unknown"),
            filename=payload.get("filename", ""),
            path=payload.get("path", ""),
            title=payload.get("title"),
            doc_type=payload.get("doc_type", ""),
            tags=payload.get("tags", []),
            score=score,
            chunk_index=payload.get("chunk_index"),
            section_title=payload.get("section_title"),
            modality=payload.get("modality"),
            media_sha256=payload.get("media_sha256"),
            **_content_fields(payload, query, full),
        )

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        result: dict[str, Any] = {"id": str(self.document_id)}
        if self.score is not None:
            result["score"] = round(self.score, 6)
        result |= {
            "path": self.path,
            "filename": self.filename,
            "title": self.title,
            "doc_type": self.doc_type,
            "tags": self.tags,
            "point_type": self.point_type,
        }
        optional = (
            "chunk_index section_title char_start char_end embedding_span evidence_span "
            "evidence_kind modality page_number media_sha256"
        )
        for name in optional.split():
            if (value := getattr(self, name)) not in (None, ""):
                result[name] = value
        return result | {
            "content_chars": self.content_chars,
            "truncated": self.truncated,
            "content": self.content,
        }


class DocumentSearchEngine(EmbeddingCollection):
    """
    Hybrid search engine for documents.

    Uses dense+sparse vectors for semantic search with keyword boosting.
    """

    def __init__(
        self,
        storage: QdrantStorage | None = None,
        embedder: EmbeddingClient | None = None,
        global_vocab: GlobalVocabulary | None = None,
        collection_name: str | None = None,
    ):
        """
        Initialize search engine.

        Args:
            storage: QdrantStorage instance (created if not provided)
            embedder: EmbeddingClient instance (created if not provided)
            global_vocab: GlobalVocabulary instance (created if not provided)
            collection_name: Qdrant collection name (from settings if not provided)
        """
        super().__init__()
        self.storage = storage
        self.embedder = embedder
        self._global_vocab = global_vocab
        self._collection_name = collection_name
        self._searcher: HybridSearcher | None = None
        self._keyword_indexed: set[str] = set()

    @property
    def global_vocab(self) -> GlobalVocabulary:
        """Get GlobalVocabulary instance.

        Raises:
            RuntimeError: If accessed before async initialization.
        """
        if self._global_vocab is None:
            raise RuntimeError(
                "GlobalVocabulary not initialized. Call await _ensure_components() first."
            )
        return self._global_vocab

    async def _ensure_components(self) -> None:
        """Ensure async components are initialized."""
        if self.storage is None:
            self.storage = QdrantStorage(embedding_dim=settings.embedding_dim)
        if self.embedder is None:
            self.embedder = EmbeddingClient.from_settings(settings)
        if self._global_vocab is None:
            self._global_vocab = GlobalVocabulary.get_instance()
        if self._searcher is None:
            self._searcher = HybridSearcher(storage=self.storage)

    async def supports_images(self) -> bool:
        """Whether the active embedding profile embeds images."""
        await self._ensure_components()
        assert self.embedder is not None
        return self.embedder.supports_modality("image")

    @property
    def collection_name(self) -> str:
        """Get collection name."""
        if active := self.active_collection_name():
            return active
        if self._collection_name is None:
            self._collection_name = settings.collection_name
        return self._collection_name

    async def ensure_keyword_indexes(self, collection: str) -> None:
        """Build the full-text indexes keyword search matches against.

        Indexing builds them as well, but a process that only searches, or a
        collection that predates them, may not have them yet. Without them
        keyword conditions silently fall back to case-sensitive substring
        matching, so a failure to build them is raised, not ignored. Checked
        once per physical collection: a migration publishes a new one.
        """
        if collection in self._keyword_indexed:
            return
        await self._ensure_components()
        assert self.storage is not None  # set by _ensure_components
        await self.storage.ensure_payload_indexes(collection, KEYWORD_SEARCH_INDEXES)
        self._keyword_indexed.add(collection)

    @embedding_operation()
    async def search(
        self,
        query: str,
        limit: int = 10,
        doc_type: str | None = None,
        tags: list[str] | None = None,
        include_chunks: bool = True,
        modality: Modality = "text",
        image: NormalizedImage | None = None,
        include_full_content: bool = False,
    ) -> list[SearchResult]:
        """
        Search documents with hybrid search.

        Args:
            query: Natural language search query (may be blank with ``image``)
            limit: Maximum results to return
            doc_type: Filter by document type
            tags: Filter by tags (document must have ALL tags)
            include_chunks: If True, return matching passages and auxiliary metadata.
                If False, group content matches into one result per document.
            modality: "text" searches text points, "visual" page images and
                standalone images, "all" both, fused by rank. With ``image``,
                "text" means visual.
            image: A normalized query image, embedded with ``query`` as its caption.
            include_full_content: Return whole passages instead of excerpts

        Returns:
            List of SearchResult ordered by relevance

        Raises:
            ValueError: For a blank text query, or visual search under a text-only profile
        """
        await self._ensure_components()
        assert self.embedder is not None

        if image is None and not query.strip():
            raise ValueError("Search query cannot be blank")
        images = (image is not None or modality != "text") and self.embedder.supports_modality(
            "image"
        )
        if (image is not None or modality == "visual") and not images:
            raise ValueError("Visual search requires an image-capable embedding profile")

        filter_conditions = _filters(doc_type, tags)

        if image is not None:
            parts: list[TextPart | ImagePart] = [TextPart(query)] if query.strip() else []
            parts.append(ImagePart(image.sha256, image.mime, image.width, image.height))
            dense = await self.embedder.embed_multimodal_single(
                MultimodalInput(tuple(parts)),
                is_query=True,
                inline_bytes={image.sha256: image.data},
            )
            lists = [
                await self._query(
                    dense,
                    NO_SPARSE,
                    [*VISUAL_FILTERS, *filter_conditions],
                    limit,
                    include_chunks,
                    query,
                    include_full_content,
                    sparse_weight=0.0,
                )
            ]
            if modality == "all":
                lists.append(
                    await self._query(
                        dense,
                        NO_SPARSE,
                        [*TEXT_FILTERS, *filter_conditions],
                        limit,
                        include_chunks,
                        query,
                        include_full_content,
                        sparse_weight=0.0,
                    )
                )
            return self._fuse(lists, limit, include_chunks)

        sparse = self.global_vocab.vectorize_query(query)
        lists = []
        if modality in ("text", "all"):
            dense = await self.embedder.embed_single_cached(query, role="query")
            lists.append(
                await self._query(
                    dense,
                    sparse,
                    [*TEXT_FILTERS, *filter_conditions],
                    limit,
                    include_chunks,
                    query,
                    include_full_content,
                )
            )
        if modality in ("visual", "all") and images:
            dense = await self.embedder.embed_single_cached(
                query, role="query", instruction=settings.embedding_visual_query_instruction or None
            )
            lists.append(
                await self._query(
                    dense,
                    sparse,
                    [*VISUAL_FILTERS, *filter_conditions],
                    limit,
                    include_chunks,
                    query,
                    include_full_content,
                )
            )
        return self._fuse(lists, limit, include_chunks)

    @staticmethod
    def _fuse(
        lists: list[list[SearchResult]], limit: int, include_chunks: bool
    ) -> list[SearchResult]:
        """Fuse per-modality rankings by rank, since their scores are not comparable."""
        if len(lists) == 1:
            return lists[0]

        def key(result: SearchResult) -> tuple:
            if not include_chunks:
                return (str(result.document_id),)
            return (
                str(result.document_id),
                result.point_type,
                result.chunk_index,
                result.page_number,
                result.char_start,
            )

        fused = reciprocal_rank_fusion(lists, key=key, limit=limit)
        results = []
        for entry in fused:
            entry.item.score = entry.score
            results.append(entry.item)
        return results

    async def search_sparse(
        self,
        query: str,
        *,
        limit: int,
        doc_type: str | None,
        tags: list[str] | None,
        include_chunks: bool,
        include_full_content: bool,
    ) -> list[SearchResult] | None:
        """Search stored keywords after an outage, or return None if no fallback is possible."""
        await self._ensure_components()
        assert self.storage is not None and self._searcher is not None
        if not self._searcher.sparse_weight:
            return None
        # Resolving the dense dimension may itself have failed. Read only the
        # published target; never start or resume a migration to search it.
        collection = await active_embedding_collection(self.storage, self.collection_name)
        if collection is None:
            return None
        sparse = self.global_vocab.vectorize_query(query)
        if not sparse.indices:
            return []  # No document has any of these words.
        return await self._query(
            None,
            sparse,
            [*TEXT_FILTERS, *_filters(doc_type, tags)],
            limit,
            include_chunks,
            query,
            include_full_content,
            collection=collection,
        )

    async def _query(
        self,
        dense_vector: list[float] | None,
        sparse_vector: SparseVector,
        filter_conditions: list[FieldCondition | Filter],
        limit: int,
        include_chunks: bool,
        query: str,
        full: bool,
        sparse_weight: float | None = None,
        collection: str | None = None,
    ) -> list[SearchResult]:
        """Run one ranked search over the active collection."""
        if self._searcher is None:
            raise RuntimeError("Search engine not initialized. Call _ensure_components() first.")
        # A matching passage already carries its document's title, filename and tags.
        # Allow one redundant summary per passage without losing the last result.
        passages = include_chunks and TEXT_TYPES in filter_conditions
        results = await self._searcher.search(
            collection=collection or self.collection_name,
            dense_query=dense_vector or [],
            dense_weight=0.0 if dense_vector is None else None,
            sparse_query=sparse_vector,
            # These go straight to Filter.must, which accepts nested filters as
            # well as the annotated field conditions.
            filter_conditions=cast(list[FieldCondition], filter_conditions),
            limit=2 * limit if passages else limit,
            sparse_weight=sparse_weight,
            group_by=None if include_chunks else "document_id",
        )

        search_results = []
        terms = set(_words(query))
        for result in results:
            score = result.score
            if (
                passages
                and result.payload.get("type") == "document"
                and not terms.issubset(_words(result.payload.get("content") or ""))
            ):
                score *= SUMMARY_WEIGHT
            try:
                search_results.append(SearchResult.from_payload(result.payload, score, query, full))
            except ValueError as e:
                logger.warning(f"Skipping an unreadable search result {result.id}: {e}")
        if passages:
            search_results.sort(key=lambda hit: hit.score or 0.0, reverse=True)
            # Give the best passage the better of its own and its summary's rank.
            # Keep metadata-only hits and every other matching passage.
            first: dict[UUID, int] = {}
            hits: list[SearchResult] = []
            for hit in search_results:
                index = first.setdefault(hit.document_id, len(hits))
                if index < len(hits):
                    previous = hits[index]
                    if previous.point_type != hit.point_type and (
                        previous.filename,
                        previous.title,
                        previous.tags,
                    ) == (hit.filename, hit.title, hit.tags):
                        if previous.point_type == "document":
                            hit.score = previous.score
                            hits[index] = hit
                        continue
                hits.append(hit)
            return hits[:limit]
        return search_results

    async def _payloads(self, point_ids: Iterable[int | str]) -> dict[int | str, dict]:
        """Payloads of the given points, a bounded number of possibly large ones at a time."""
        assert self.storage is not None
        client = await self.storage.get_client()
        ids = list(point_ids)
        payloads: dict[int | str, dict] = {}
        for start in range(0, len(ids), RETRIEVE_BATCH):
            for point in await client.retrieve(
                self.collection_name,
                ids=ids[start : start + RETRIEVE_BATCH],
                with_payload=True,
                with_vectors=False,
            ):
                payloads[_plain_id(point.id)] = point.payload or {}
        return payloads

    @embedding_operation(embeds=False)
    async def keyword_search(
        self,
        keyword: str,
        limit: int = 20,
        doc_type: str | None = None,
        search_filename: bool = True,
        search_content: bool = True,
        include_full_content: bool = False,
    ) -> list[SearchResult]:
        """
        Find documents with an exact word or phrase, ignoring case.

        Args:
            keyword: Word or phrase
            limit: Maximum documents to return
            doc_type: Filter by document type
            search_filename: Match filenames
            search_content: Match passages, titles and tags
            include_full_content: Return whole passages instead of excerpts

        Returns:
            One result per document. Those matching by name, title or tags come
            first, with that summary as content, then those with a matching passage.
        """
        collection = self.collection_name
        await self.ensure_keyword_indexes(collection)
        assert self.storage is not None

        # Every document has one summary point with its filename, title and tags.
        wanted = (("filename", search_filename), ("content", search_content))
        passes = [("document", [field for field, enabled in wanted if enabled])]
        if search_content:
            passes.append(("doc_chunk", ["content"]))
        # A phrase condition on the full-text index matches the keyword's words,
        # in order, ignoring case.
        phrase = MatchPhrase(phrase=keyword)

        def is_named(payload: dict) -> bool:
            """Whether a summary has the phrase where it is wanted. Its content holds it all."""
            names = [payload.get("filename")] if search_filename else []
            if search_content:
                names += [payload.get("title"), *(payload.get("tags") or [])]
            return any(name and _find_phrase(keyword, name) for name in names)

        found: dict[str, int | str] = {}
        for point_type, fields in passes:
            if len(found) >= limit:
                break
            conditions: list[FieldCondition | Filter] = [
                FieldCondition(key="type", match=MatchValue(value=point_type)),
                Filter(should=[FieldCondition(key=field, match=phrase) for field in fields]),
            ]
            if doc_type:
                conditions.append(FieldCondition(key="doc_type", match=MatchValue(value=doc_type)))
            # Many chunks of one document can match, so this reads on until it has
            # enough documents, and fetches no text before it knows which.
            async for record in self.storage.scroll_records(
                collection,
                conditions,
                payload_fields=["document_id", "filename", "title", "tags"],
                limit=256,
            ):
                payload = record.payload or {}
                document_id = str(payload.get("document_id"))
                if parse_uuid_or_none(document_id) and (
                    point_type != "document" or is_named(payload)
                ):
                    found.setdefault(document_id, _plain_id(record.id))
                if len(found) >= limit:
                    break

        payloads = await self._payloads(found.values())
        return [
            SearchResult.from_payload(payloads[point_id], query=keyword, full=include_full_content)
            for point_id in found.values()
            if point_id in payloads
        ]

    @embedding_operation(embeds=False)
    async def find_similar(
        self,
        document_id: UUID,
        limit: int = 5,
        exclude_same_document: bool = True,
        include_full_content: bool = False,
    ) -> list[SearchResult]:
        """
        Find documents similar to a given document.

        Args:
            document_id: Document to find similar content for
            limit: Maximum results to return
            exclude_same_document: If True, exclude chunks from same document
            include_full_content: Return whole passages instead of excerpts

        Returns:
            List of similar SearchResults. An empty list means the document is
            indexed but has no similar neighbors (for example a single-document
            collection); it does not mean the document is missing.

        Raises:
            DocumentNotFoundError: If the source document is not in the index.
        """
        await self._ensure_components()
        if self.storage is None:
            raise RuntimeError("Storage not initialized. Call _ensure_components() first.")

        client = await self.storage.get_client()
        document_filter = FieldCondition(
            key="document_id", match=MatchValue(value=str(document_id))
        )
        chunk_filter = FieldCondition(key="type", match=MatchValue(value="doc_chunk"))
        target_filter = Filter(
            must=[chunk_filter],
            must_not=[document_filter] if exclude_same_document else None,
        )
        best: dict[UUID, tuple[float, int | str]] = {}
        offset = None
        found_source = False
        while True:
            points, offset = await client.scroll(
                self.collection_name,
                scroll_filter=Filter(must=[chunk_filter, document_filter]),
                limit=128,
                offset=offset,
                with_vectors=["dense"],
                with_payload=False,
            )
            dense_vectors = []
            for source_point in points:
                found_source = True
                vectors = source_point.vector
                dense = vectors.get("dense") if isinstance(vectors, dict) else vectors
                if not isinstance(dense, list) or not dense:
                    raise RuntimeError(f"Source passage {source_point.id} has no dense vector")
                dense_vectors.append(dense)
            # Query every vector in page-local batches, never averaging or capping sources.
            # Self exclusion happens before document grouping and each query's limit.
            # Resolve the operation's physical collection before creating child tasks.
            for start in range(0, len(dense_vectors), 8):
                tasks = [
                    asyncio.create_task(
                        client.query_points_groups(
                            self.collection_name,
                            query=dense,
                            using="dense",
                            group_by="document_id",
                            group_size=1,
                            limit=limit,
                            query_filter=target_filter,
                            with_payload=False,
                        )
                    )
                    for dense in dense_vectors[start : start + 8]
                ]
                try:
                    grouped_results = await asyncio.gather(*tasks)
                except BaseException:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise
                # A document's final score is its strongest passage-pair match.
                for grouped in grouped_results:
                    for group in grouped.groups:
                        try:
                            doc_uuid = UUID(str(group.id))
                        except (ValueError, TypeError):
                            continue
                        for point in group.hits:
                            score = point.score or 0.0
                            if doc_uuid in best and best[doc_uuid][0] >= score:
                                continue
                            best[doc_uuid] = (score, _plain_id(point.id))
                # Only the best requested documents need retaining between batches.
                best = dict(sorted(best.items(), key=lambda item: item[1][0], reverse=True)[:limit])
            if offset is None:
                break
        if not found_source:
            existing, _ = await client.scroll(
                self.collection_name,
                scroll_filter=Filter(
                    must=[
                        document_filter,
                        FieldCondition(key="type", match=MatchAny(any=["document", "doc_chunk"])),
                    ]
                ),
                limit=1,
                with_payload=False,
                with_vectors=False,
            )
            if not existing:
                raise DocumentNotFoundError(f"Document not found in index: {document_id}")
        if not best:
            return []
        # A canonical target may retain a very large body. Hydrate winners once,
        # rather than transferring the same body for every source-vector query.
        payloads = await self._payloads(point_id for _, point_id in best.values())
        results = []
        for score, point_id in best.values():
            if point_id not in payloads:
                raise RuntimeError("Similarity result changed during retrieval; retry the search")
            results.append(
                SearchResult.from_payload(payloads[point_id], score, full=include_full_content)
            )
        return results

    async def _chunk_places(self, document_id: UUID) -> list[tuple[int | str, dict]]:
        """IDs of a document's chunks, in order, and where they are, without their text."""
        await self._ensure_components()
        assert self.storage is not None
        places: list[tuple[int | str, dict]] = []
        async for record in self.storage.scroll_records(
            self.collection_name,
            [
                FieldCondition(key="type", match=MatchValue(value="doc_chunk")),
                FieldCondition(key="document_id", match=MatchValue(value=str(document_id))),
            ],
            payload_fields=["chunk_index", "char_start", "char_end", "page_starts", FRAGMENT_KEY],
        ):
            payload = record.payload or {}
            if not is_derived_fragment(payload):
                places.append((_plain_id(record.id), payload))
        return sorted(places, key=lambda place: place[1].get("chunk_index") or 0)

    @embedding_operation(embeds=False)
    async def read_text(self, document_id: UUID, start: int) -> tuple[int, str, int, int | None]:
        """
        Read a document's indexed text from a character on.

        Args:
            document_id: Document ID
            start: Offset in the document, as in the ``char_start`` of a search result

        Returns:
            Where the text begins, up to READ_CHARS characters of it, how many the
            document has, and the page if it is a PDF
        """
        places = await self._chunk_places(document_id)
        payloads: dict[int | str, dict] = {}
        spans: list[tuple[int, int, int | str]] = []
        if all(isinstance(p.get(k), int) for _, p in places for k in ("char_start", "char_end")):
            spans = [(p["char_start"], p["char_end"], point_id) for point_id, p in places]
        else:
            # Chunks of an older release have no offsets, so put them one after another.
            payloads = await self._payloads(point_id for point_id, _ in places)
            total = 0
            for point_id, _ in places:
                length = len(payloads.get(point_id, {}).get("content") or "")
                spans.append((total, total + length, point_id))
                total += length
        total = max((end for _, end, _ in spans), default=0)
        # One character more, to see whether a word ends there
        wanted = [span for span in spans if span[1] > start and span[0] <= start + READ_CHARS]
        if wanted and wanted[0][0] > start:
            # Whitespace between chunks is not indexed; anything else is missing.
            following = spans.index(wanted[0])
            expected = (places[following - 1][1]["chunk_index"] + 1) if following else 0
            if places[following][1]["chunk_index"] == expected:
                start = wanted[0][0]
        payloads = payloads or await self._payloads(point_id for *_, point_id in wanted)
        text = ""
        for first, _, point_id in wanted:
            position = start + len(text)
            if first > position:
                break
            content = payloads.get(point_id, {}).get("content") or ""
            text += content[position - first :]  # Chunks overlap.
        page = _page_number(places[0][1].get("page_starts"), start, text) if text else None
        return start, text[: _cut(text, READ_CHARS)], total, page

    @embedding_operation(embeds=False)
    async def get_document_chunks(
        self,
        document_id: UUID,
        offset: int = 0,
        limit: int = 10,
        include_full_content: bool = False,
    ) -> tuple[list[dict], int]:
        """
        Read some of a document's indexed chunks, in order.

        Args:
            document_id: Document ID
            offset: Number of chunks to skip
            limit: Maximum chunks to return
            include_full_content: Return whole chunks instead of their beginnings

        Returns:
            The chunks as dictionaries, and how many the document has
        """
        places = await self._chunk_places(document_id)
        page = [point_id for point_id, _ in places[offset : offset + limit]]
        payloads = await self._payloads(page)
        shown = (
            "chunk_index section_title char_start char_end page_number content_chars "
            "truncated content"
        )
        chunks = []
        for payload in (payloads[point_id] for point_id in page if point_id in payloads):
            chunk = {**payload, **_content_fields(payload, full=include_full_content)}
            chunks.append({key: chunk[key] for key in shown.split() if chunk.get(key) is not None})
        return chunks, len(places)

    async def close(self) -> None:
        """Close async resources."""
        if self.storage is not None:
            await self.storage.close()
        if self.embedder is not None:
            await self.embedder.close()
