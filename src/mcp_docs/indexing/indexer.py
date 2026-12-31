"""Document indexer for Qdrant with hybrid search support."""

import asyncio
import hashlib
import logging
from collections.abc import Awaitable, Callable, Iterable, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID

import anyio
from vector_core import (
    EmbeddingClient,
    GlobalVocabulary,
    QdrantStorage,
    create_hybrid_point_with_key,
)
from vector_core.embeddings.media import (
    ImagePart,
    MultimodalInput,
    TextPart,
    build_embedding_source,
)
from vector_core.embeddings.sparse import SparseVector
from vector_core.errors import CircuitBreakerOpenError
from vector_core.indexing.points import sparse_to_qdrant
from vector_core.storage.embedding_fragments import (
    FRAGMENT_KEY,
    fragment_marker,
    fragment_point,
    is_derived_fragment,
    upsert_fragment_group,
)
from vector_core.storage.models import (
    FieldCondition,
    Filter,
    HasIdCondition,
    MatchAny,
    MatchValue,
    PointIdsList,
    PointStruct,
    PointVectors,
    WriteOrdering,
)
from vector_core.utils.hashing import compute_file_hash

from mcp_docs.embedding import EmbeddingCollection, embedding_operation
from mcp_docs.errors import error_message
from mcp_docs.extraction.extractor import extract_content
from mcp_docs.extraction.ocr import IncompleteOCRError, without_page_headers
from mcp_docs.extraction.pdf import TEXT_VERSION, cut_pages, stored_page_starts, update_text
from mcp_docs.extraction.readings import compare
from mcp_docs.indexing.chunker import chunk_document
from mcp_docs.indexing.visuals import media_store, render_visuals, visual_pages
from mcp_docs.indexing.vocabulary import (
    DOCS_CODEBASE_ID,
    TEXT_POINT_TYPES,
    recount_vocabulary,
    stored_tokens,
    without_chunks,
)
from mcp_docs.models import (
    Document,
    DocumentChunk,
    DocumentStatus,
    DocumentType,
    ExtractedContent,
    ExtractionError,
    ExtractionStatus,
    IndexDeletionError,
    SourceChangedError,
    table_coverage,
)
from mcp_docs.payload_indexes import DOCUMENT_PAYLOAD_INDEXES
from mcp_docs.settings import settings
from mcp_docs.storage.database import DocumentStore, DocumentVisual

logger = logging.getLogger(__name__)

SOURCE_LAYOUT_VERSION = 2
WORD_LAYOUT_VERSION = 3  # Includes headers, footers and comments.
# Someone may be waiting for a single document, or for the collection lock while
# its summary is refreshed, so writing one gives up on an unavailable embedding
# service after this many seconds. index_all() keeps the longer default, to
# outlast a backend restart.
SINGLE_WRITE_RETRY_TIMEOUT = 30.0
NO_SPARSE = SparseVector(indices=[], values=[])
VISUAL_FILTER = FieldCondition(key="modality", match=MatchValue(value="visual"))


def _source_layout(document: Document) -> int:
    return WORD_LAYOUT_VERSION if document.doc_type == DocumentType.DOCX else SOURCE_LAYOUT_VERSION


def _unavailable(document: Document) -> dict[str, str]:
    return {
        "document_id": str(document.id),
        "path": document.path,
        "reason": "Source unavailable; retained index left unchanged",
    }


def _is_complete(payload: dict[str, Any]) -> bool:
    """Whether a point of a PDF is from this release, or was checked by it."""
    return payload.get("pdf_text_version") == TEXT_VERSION


def _passages(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A document's passages in order, without the fragments of long ones."""
    passages = [p for p in payloads if p["type"] == "doc_chunk" and not is_derived_fragment(p)]
    return sorted(passages, key=lambda p: p.get("chunk_index") or 0)


def _join_passages(payloads: list[dict[str, Any]]) -> str | None:
    """The text that a document's passages are from, or None if a part of it is missing.

    That is so for all passages without offsets, as their release left out some text.
    """
    text = ""
    for number, payload in enumerate(_passages(payloads)):
        start = payload.get("char_start")
        if start is None or start > len(text) or payload.get("chunk_index") != number:
            return None
        text += (payload.get("content") or "")[len(text) - start :]
    return text


def _loses_words(
    text: str, page_starts: list[int], former: list[dict[str, Any]], unread: Sequence[int]
) -> bool:
    """Whether a scan lacks words of its former passages on pages that OCR has not read now."""
    before = _join_passages(former)
    starts: list[int] = []
    if before is not None:
        starts = former[0].get("page_starts") or stored_page_starts(before, len(page_starts))
    if page_starts and len(starts) == len(page_starts):
        pages, before_pages = cut_pages(text, page_starts), cut_pages(before or "", starts)
        pairs = [(pages[number - 1], before_pages[number - 1]) for number in unread]
    elif before is None:  # Passages can overlap, so each of them is looked for on its own.
        pairs = [(text, payload.get("content") or "") for payload in _passages(former)]
    else:
        # Without page boundaries, any missing word could be on an unread page.
        pairs = [(text, before)]
    return any(compare(*map(without_page_headers, pair))[1] for pair in pairs)


def _same_metadata(first: Document, second: Document) -> bool:
    """Whether the points of two states of a document would carry the same metadata."""
    return all(
        getattr(first, name) == getattr(second, name)
        for name in ("path", "filename", "title", "tags")
    )


class DocumentIndexer(EmbeddingCollection):
    """
    Indexes documents into Qdrant for hybrid search.

    Uses vector-core components:
    - EmbeddingClient for dense vectors
    - GlobalVocabulary for cross-codebase sparse vectors
    - QdrantStorage for vector storage

    Documents are indexed as:
    - type="document" for document-level summary
    - type="doc_chunk" for individual chunks
    - type="doc_image" / "doc_page" (modality="visual") for a standalone image
      or a PDF page image, under an image-capable embedding profile
    """

    def __init__(
        self,
        document_store: DocumentStore,
        storage: QdrantStorage | None = None,
        embedder: EmbeddingClient | None = None,
        global_vocab: GlobalVocabulary | None = None,
        collection_name: str | None = None,
    ):
        """
        Initialize indexer.

        Args:
            document_store: DocumentStore for accessing documents
            storage: QdrantStorage instance (created if not provided)
            embedder: EmbeddingClient instance (created if not provided)
            global_vocab: GlobalVocabulary instance (created if not provided)
            collection_name: Qdrant collection name (from settings if not provided)
        """
        super().__init__()
        self.document_store = document_store
        self.storage = storage
        self.embedder = embedder
        self.global_vocab = global_vocab
        self._collection_name = collection_name

    async def _ensure_components(self) -> None:
        """Ensure async components are initialized."""
        if self.storage is None:
            self.storage = QdrantStorage(embedding_dim=settings.embedding_dim)
        if self.embedder is None:
            self.embedder = EmbeddingClient.from_settings(settings)
        if self.global_vocab is None:
            self.global_vocab = GlobalVocabulary.get_instance()

    @property
    def collection_name(self) -> str:
        """Get collection name."""
        if active := self.active_collection_name():
            return active
        if self._collection_name is None:
            self._collection_name = settings.collection_name
        return self._collection_name

    @embedding_operation(write=True)
    async def ensure_collection(self) -> None:
        """Ensure Qdrant collection exists with required indexes."""
        await self._ensure_components()

        # Ensure payload indexes for filtering and keyword search (idempotent)
        assert self.storage is not None
        await self.storage.ensure_payload_indexes(self.collection_name, DOCUMENT_PAYLOAD_INDEXES)

    # ------------------------------------------------------------------
    # Sparse vocabulary accounting
    #
    # The docs corpus contributes to a GlobalVocabulary shared with every other
    # indexed codebase. Two invariants keep sparse retrieval and ranking honest:
    #
    # 1. Every term in an indexed document is in the vocabulary before that
    #    document is vectorized. ``vectorize_document`` silently drops unknown
    #    tokens, so a term registered late never appears in the sparse vector of
    #    the document that introduced it.
    # 2. The contribution describes exactly the currently indexed corpus. Its
    #    document count and document frequencies feed the IDF weights used to
    #    rank results for *every* codebase sharing the database, so a document
    #    counted twice, or never retired, skews ranking well beyond mcp-docs.
    #
    # So a document is counted right before its points are written, when their
    # dense vectors are ready. Embedding may take minutes, and it may fail or
    # the process may end meanwhile.
    #
    # A document's token set is derived from the text of its points (summary
    # plus chunks) rather than from the raw extracted content. The removal side
    # reads the tokens back from the sparse vectors of those points, because the
    # release that indexed a document may have split its text differently, and
    # symmetry is what keeps repeated edits from leaking document frequency. A
    # tag or filename change rewrites only the summary point, so its delta is
    # that same union with the new summary in place of the stored one, and the
    # document count stays put.
    # ------------------------------------------------------------------

    def _token_set(self, texts: Iterable[str]) -> set[str]:
        """Vocabulary token set for one document, given its point texts."""
        tokens: set[str] = set()
        for text in texts:
            assert self.global_vocab is not None
            tokens.update(self.global_vocab.tokenize(text))
        return tokens

    async def _stored_tokens(self, document_id: UUID) -> dict[str, set[str]]:
        """Tokens a document was registered with, by the type of the points that hold them.

        An unindexed document has no points and gives an empty dict, which is
        distinct from an indexed one whose points happen to hold no usable tokens.
        """
        assert self.storage is not None  # set by _ensure_components
        assert self.global_vocab is not None
        stored: dict[str, set[str]] = {}
        async for _, point_type, tokens in stored_tokens(
            self.storage, self.collection_name, self.global_vocab, [str(document_id)]
        ):
            stored.setdefault(point_type, set()).update(tokens)
        return stored

    async def _indexed_token_set(self, document_id: UUID) -> tuple[bool, set[str]]:
        """Whether a document is indexed, and all tokens it was registered with."""
        stored = await self._stored_tokens(document_id)
        return bool(stored), set().union(*stored.values())

    def _update_vocabulary(
        self,
        added_tokens: list[set[str]],
        removed_tokens: list[set[str]],
        net_doc_change: int,
    ) -> bool:
        """Apply a vocabulary delta, logging rather than raising on failure.

        Returns whether the delta reached the database. Callers must not
        compensate for a delta that was never applied: inverting one that
        failed would subtract tokens and a document that were never added.

        ``docs repair-vocabulary --apply`` can repair count drift, but not
        missing dimensions. The writer must check for those on failure.
        """
        if not added_tokens and not removed_tokens and not net_doc_change:
            return True
        try:
            assert self.global_vocab is not None
            self.global_vocab.update_codebase_incremental(
                DOCS_CODEBASE_ID,
                added_tokens=added_tokens,
                removed_tokens=removed_tokens,
                net_doc_change=net_doc_change,
            )
        except Exception as e:
            logger.warning(f"Failed to update the docs vocabulary contribution: {e}")
            return False
        return True

    async def _write_counted(
        self,
        document_id: UUID,
        points: list[PointStruct],
        tokens: set[str],
        previous: set[str] | None,
        write: Callable[[], Awaitable[None]],
    ) -> None:
        """Count a document with ``tokens``, then write points with their sparse vectors.

        ``previous`` are the tokens it is counted with so far, or None if it is not.
        """
        assert self.global_vocab is not None
        changed = tokens != previous
        applied = changed and self._update_vocabulary(
            added_tokens=[tokens],
            removed_tokens=[] if previous is None else [previous],
            net_doc_change=int(previous is None),
        )
        try:
            for point in points:
                assert isinstance(point.vector, dict) and point.payload is not None
                text = point.payload["content"]
                sparse = self.global_vocab.vectorize_document(text)
                # A failed count update is tolerable only if every distinct
                # term already has a dimension. Check before replacing any point.
                if (
                    changed
                    and not applied
                    and len(sparse.indices) != len(set(self.global_vocab.tokenize(text)))
                ):
                    raise RuntimeError("Vocabulary update failed; retry indexing for all terms")
                point.vector["sparse"] = sparse_to_qdrant(sparse)
            await write()
        except BaseException:  # A cancelled write needs the repair as much as a failed one.
            if applied:
                await self._revert_vocabulary_update(document_id, tokens)
            raise

    async def _revert_vocabulary_update(self, document_id: UUID, registered: set[str]) -> None:
        """Restore the contribution for a document that was counted but not written.

        Which half of the replace failed decides what is actually stored: a
        failed first upsert leaves the previous points intact, while a later
        failure leaves some of both. Rather than guess, read the points back
        and make the contribution describe them.

        Best-effort: a failure here is logged so the original indexing error is
        the one that propagates.
        """
        try:
            # In a cancelled MCP request, every further await would be interrupted as well.
            with anyio.CancelScope(shield=True):
                still_indexed, stored = await self._indexed_token_set(document_id)
        except Exception as e:
            logger.warning(
                f"Could not read back document {document_id} to repair its vocabulary "
                f"contribution, which 'docs repair-vocabulary --apply' rebuilds: {e}"
            )
            return
        self._update_vocabulary(
            added_tokens=[stored] if still_indexed else [],
            removed_tokens=[registered],
            net_doc_change=int(still_indexed) - 1,
        )

    async def _recount_vocabulary(self) -> None:
        """Make the contribution describe the stored points, whatever was counted before.

        Unlike a missed delta, a failure is raised, as this is what repairs those.
        """
        assert self.storage is not None and self.global_vocab is not None
        await recount_vocabulary(self.storage, self.collection_name, self.global_vocab)

    async def index_document(
        self,
        document_id: UUID,
        content: str,
        expected_content_hash: str | None = None,
        *,
        verify_source: bool = False,
        mark_indexed: bool = True,
        profiled_tables: int | None = None,
        word_count: int | None = None,
        page_count: int | None = None,
        page_starts: list[int] | None = None,
        unread_pages: Sequence[int] = (),
        indexed_at: datetime | None = None,
    ) -> int:
        """
        Index a single document.

        The collection lock is only held to write the points, as embedding them
        can take long and others may be waiting for it.

        Args:
            document_id: Document UUID
            content: Extracted document content
            expected_content_hash: Registered hash of the source ``content`` was
                extracted from, if known. The registration must still have it,
                checked under the write lock.
            verify_source: Whether the file on disk must match it, too
            mark_indexed: Leave false when publishing required visuals next.
            profiled_tables: Number of tables indexed by profile rather than in full
            word_count: Word count from extraction, if known
            page_count: Physical page count from extraction, if known
            page_starts: Where each page begins in ``content``, if it has pages
            unread_pages: Pages of a scan that OCR could not read for ``content``
            indexed_at: When the registration last changed, if ``content`` depends on that

        Returns:
            Number of points indexed

        Raises:
            SourceChangedError: If the document was deleted, or it or its
                source changed, since ``content`` was extracted
        """
        document = self._read_version(document_id, expected_content_hash)
        if document is None:
            logger.error(f"Document not found: {document_id}")
            return 0
        if document.doc_type == DocumentType.IMAGE and not await self.supports_images():
            error = "Image documents require an image-capable embedding profile"
            self.document_store.revert_to_extracted(document, error)
            raise ValueError(error)

        async def embed(document: Document) -> list[PointStruct]:
            summary, chunks = self._split_document(document, content)
            return await self._build_points(
                document, summary, chunks, retry_timeout=SINGLE_WRITE_RETRY_TIMEOUT
            )

        async with self.collection_operation(write=False):
            points = await embed(document)
        async with self.collection_operation(write=True):
            await self.ensure_collection()
            current = self._read_version(document_id, document.content_hash)
            assert current is not None
            if indexed_at not in (None, current.indexed_at):
                raise SourceChangedError("Document was indexed meanwhile")
            if verify_source:
                await self._verify_registered_source(current)
            if not _same_metadata(current, document):
                # Renamed or tagged meanwhile. Its chunks are in the embedding cache now.
                points = await embed(current)
            await self._publish_document(current, points, page_starts, unread_pages=unread_pages)
            if mark_indexed:
                if profiled_tables is not None:
                    current.profiled_tables = profiled_tables
                if word_count is not None:
                    current.word_count = word_count
                elif profiled_tables is not None:
                    current.word_count = len(content.split())
                if page_count is not None:
                    current.page_count = page_count
                self.document_store.mark_indexed(current)
        logger.info(f"Indexed document {document_id}: {len(points)} points")

        return len(points)

    def _read_version(self, document_id: UUID, content_hash: str | None) -> Document | None:
        """Read a document to index, which must still be in the given version, if any."""
        document = self.document_store.read(document_id)
        if document is None and content_hash is None:
            return None
        if document is None or document.status == DocumentStatus.DELETED:
            raise SourceChangedError("Document was deleted during extraction, or its file was")
        if content_hash not in (None, document.content_hash):
            raise SourceChangedError(
                "Document registration changed during extraction; "
                "index it again to use the current source"
            )
        return document

    async def _publish_document(
        self,
        document: Document,
        points: list[PointStruct],
        page_starts: list[int] | None = None,
        *,
        unread_pages: Sequence[int] = (),
    ) -> None:
        """Replace a document's text points with new ones that lack only their sparse vectors.

        Raises:
            ExtractionError: If a scan would lose what OCR has read from the same file
        """
        canonical = [
            payload for point in points if not is_derived_fragment(payload := point.payload or {})
        ]
        if unread_pages:
            stored = await self._text_payloads(document.id)
            former = [p for p in stored if p.get("content_hash") == document.content_hash]
            text = _join_passages(canonical) or ""
            if former and _loses_words(text, page_starts or [], former, unread_pages):
                raise ExtractionError("OCR could not read every page, so the former text is kept")
        tokens = self._token_set(payload["content"] for payload in canonical)
        was_indexed, previous = await self._indexed_token_set(document.id)
        await self._write_counted(
            document.id,
            points,
            tokens,
            previous if was_indexed else None,
            partial(self._replace_document_points, document.id, points),
        )
        if page_starts is not None:
            await self._store_page_starts(document.id, page_starts, complete=True)

    async def _store_page_starts(
        self, document_id: UUID, page_starts: list[int], *, complete: bool
    ) -> None:
        """Tell all text points of a PDF, fragments too, where its pages begin.

        If its text is complete, too, _upgrade_pdfs() does not look at it any more.
        """
        assert self.storage is not None
        payload: dict[str, Any] = {"page_starts": page_starts}
        if complete:
            payload["pdf_text_version"] = TEXT_VERSION
        await self.storage.update_payload(
            self.collection_name,
            [
                FieldCondition(key="document_id", match=MatchValue(value=str(document_id))),
                FieldCondition(key="type", match=MatchAny(any=TEXT_POINT_TYPES)),
            ],
            payload,
        )

    async def _text_payloads(self, document_id: UUID) -> list[dict[str, Any]]:
        """The payloads of a document's passages and their fragments, or of its summary alone."""
        assert self.storage is not None
        found: dict[str, list[dict[str, Any]]] = {}
        async for record in self.storage.scroll_records(
            self.collection_name,
            [
                FieldCondition(key="document_id", match=MatchValue(value=str(document_id))),
                FieldCondition(key="type", match=MatchAny(any=TEXT_POINT_TYPES)),
            ],
            payload_fields=[
                "type",
                "content",
                "content_hash",
                "chunk_index",
                "char_start",
                "page_starts",
                "pdf_text_version",
                FRAGMENT_KEY,
            ],
            limit=64,
        ):
            payload = record.payload or {}
            found.setdefault(payload["type"], []).append(payload)
        return found.get("doc_chunk") or found.get("document") or []

    async def _upgrade_pdfs(self) -> dict[str, Any]:
        """Complete the PDFs that an older release indexed, and tell where their pages begin.

        Their files are read again, but only a text that has become another one is embedded.

        Returns:
            How many have got page numbers, what has failed, and which files were unavailable
        """
        complete: dict[str, dict[str, bool]] = {point_type: {} for point_type in TEXT_POINT_TYPES}
        async with self.collection_operation(write=False, embeds=False):
            assert self.storage is not None
            async for record in self.storage.scroll_records(
                self.collection_name,
                [
                    FieldCondition(key="type", match=MatchAny(any=TEXT_POINT_TYPES)),
                    FieldCondition(key="doc_type", match=MatchValue(value="pdf")),
                ],
                payload_fields=["document_id", "type", "pdf_text_version"],
            ):
                payload = record.payload or {}
                owner, found = str(payload.get("document_id")), complete[payload["type"]]
                found[owner] = found.get(owner, True) and _is_complete(payload)
        # A change of tags replaces the summary, which therefore only counts without passages.
        owners = complete["document"] | complete["doc_chunk"]
        report: dict[str, Any] = {"numbered": 0, "errors": [], "unavailable": []}
        if all(owners.values()):
            return report
        for document in self.document_store.iter_all(extraction_status=ExtractionStatus.INDEXED):
            if owners.get(str(document.id), True) or document.status == DocumentStatus.DELETED:
                continue
            try:
                done = await self._upgrade_pdf(document)
            except Exception as e:
                logger.warning(f"Cannot complete {document.filename}: {e}")
                report["errors"].append(f"{document.filename}: {error_message(e)}")
                if isinstance(e, CircuitBreakerOpenError):
                    break  # Every other document would wait out the same outage in turn.
            else:
                report["numbered"] += done == "numbered"
                if done == "unavailable":
                    report["unavailable"].append(document)
        return report

    async def _upgrade_pdf(self, document: Document) -> str:
        """Do that for one PDF, once more if others have changed it meanwhile."""
        for _ in range(3):
            try:
                return await self._upgrade_unchanged_pdf(document)
            except SourceChangedError as e:
                changed = e
            current = self.document_store.read(document.id)
            if (
                current is None
                or current.status == DocumentStatus.DELETED
                or current.extraction_status != ExtractionStatus.INDEXED
                or current.content_hash != document.content_hash
            ):
                return ""  # Whoever has done that indexes it.
            document = current
        raise changed

    async def _upgrade_unchanged_pdf(self, document: Document) -> str:
        """Returns "numbered" if its pages are known by now, or "unavailable" for its file."""
        async with self.collection_operation(write=False, embeds=False):
            stored = await self._text_payloads(document.id)
        if all(map(_is_complete, stored)):
            return ""  # Others have done it.
        numbered = all("page_starts" in payload for payload in stored)
        # Those without a version were found while the file was not there.
        page_starts = next((p["page_starts"] for p in stored if "pdf_text_version" in p), None)
        text = _join_passages(stored)
        path, page_count = Path(document.path), document.page_count or 0
        try:
            available = await asyncio.to_thread(compute_file_hash, path) == document.content_hash
        except OSError:
            available = False
        updated = None
        if available and text is not None:
            updated = await asyncio.to_thread(update_text, path, text, page_count, page_starts)
        elif not available:
            if numbered or text is None:
                return "unavailable"
            updated = text, stored_page_starts(text, page_count)  # That needs no file.
        if updated is None:
            if not self.document_store.revert_to_extracted(document, "Its text is outdated"):
                raise SourceChangedError("Document was changed meanwhile")
            return ""
        new_text, page_starts = updated
        if new_text != text:
            await self.index_document(
                document.id,
                new_text,
                document.content_hash,
                verify_source=True,
                page_starts=page_starts,
                indexed_at=document.indexed_at,
            )
        else:
            async with self.collection_operation(write=True, embeds=False):
                current = self.document_store.read(document.id)
                if current is None or current.indexed_at != document.indexed_at:
                    raise SourceChangedError("Document was changed meanwhile")
                await self._store_page_starts(document.id, page_starts, complete=available)
        if not available:
            return "unavailable"
        return "numbered" if page_starts and not numbered else ""

    async def index_all(self, force: bool = False, *, include_visuals: bool = False) -> dict:
        """Index text, then publish required visuals outside the text write lock."""
        pending: list[tuple[Document, str]] = []
        try:
            upgrade = {} if force else await self._upgrade_pdfs()
            result = await self._index_all_text(force, pending)
            if upgrade.get("numbered"):
                result["page_numbers_added"] = upgrade["numbered"]
            if upgrade.get("errors"):
                result["errors"] = [*upgrade["errors"], *(result.get("errors") or [])]
            if upgrade.get("unavailable"):
                result["unavailable_sources"] = [
                    *map(_unavailable, upgrade["unavailable"]),
                    *(result.get("unavailable_sources") or []),
                ]
            outage: CircuitBreakerOpenError | None = result.pop("outage", None)
            # Backfill only already-indexed documents. Required jobs are still
            # EXTRACTED, so --force cannot render them twice.
            if include_visuals and outage is None and await self.supports_images():
                result["visuals"], outage = await self._index_all_visuals(force)
            if pending:
                visuals = result.setdefault("visuals", {"documents": 0, "pages": 0, "errors": None})
            for document, attempt in pending:
                try:
                    if outage is not None:
                        raise outage  # Every document would wait out the same outage in turn.
                    written = await self.index_document_visuals(document, force=True, bulk=True)
                    self.document_store.complete_indexing(document, attempt)
                except Exception as e:
                    if isinstance(e, CircuitBreakerOpenError):
                        outage = e
                    self.document_store.end_processing_attempt(
                        document.id, attempt, ExtractionStatus.EXTRACTED, str(e)
                    )
                    visuals["errors"] = [*(visuals["errors"] or []), f"{document.filename}: {e}"]
                else:
                    result["indexed"] += 1
                    visuals["documents"] += 1
                    visuals["pages"] += written
        finally:
            for document, attempt in pending:
                self.document_store.release_attempt(document.id, attempt)
        return result

    async def _index_all_text(self, force: bool, pending: list[tuple[Document, str]]) -> dict:
        """
        Index the text of all extracted documents, and of indexed ones that are out of date.

        That can take days, so others can write between two documents.

        Args:
            force: Index every document again, and count the vocabulary anew
            pending: Receives the documents whose visuals are still to be published

        Returns:
            Status dict with indexed count, points, errors, and the error of an
            embedding outage that ended the run early
        """
        docs_to_index = await self._select_outdated(force)
        if docs_to_index is None:
            logger.info("No documents to index")
            return {"indexed": 0, "total": self.document_store.count()}
        if not docs_to_index:
            logger.info("All documents already indexed")
            return {"indexed": 0, "total": self.document_store.count(), "skipped": True}

        logger.info(f"Indexing {len(docs_to_index)} documents")
        total_points = 0
        indexed_count = 0
        profiles = 0
        errors: list[str] = []
        unavailable_sources: list[dict[str, str]] = []
        outage: CircuitBreakerOpenError | None = None

        for position, selected in enumerate(docs_to_index):
            doc = self.document_store.read(selected.id)
            if doc is None or doc.status == DocumentStatus.DELETED or self._is_taken(selected, doc):
                continue
            known = doc.model_copy()
            try:
                if not Path(doc.path).exists():
                    logger.warning(f"Document file not found: {doc.path}")
                    errors.append(f"{doc.filename}: file not found")
                    unavailable_sources.append(_unavailable(doc))
                    continue
                # Content is not stored in the database, so extract it again.
                extracted = await self._extract_again(doc)
                summary, chunks = self._split_document(doc, extracted.text)
            except Exception as e:
                logger.warning(f"Failed to extract {doc.filename}: {e}")
                if isinstance(e, IncompleteOCRError):  # Scans retry it then.
                    self.document_store.revert_to_extracted(doc, str(e))
                errors.append(f"{doc.filename}: {e}")
                continue

            try:
                async with self.collection_operation(write=False):
                    points = await self._build_points(doc, summary, chunks)
                async with self.collection_operation(write=True):
                    current = self._read_version(doc.id, doc.content_hash)
                    assert current is not None
                    if self._is_taken(known, current):
                        continue
                    if not _same_metadata(current, known):
                        raise SourceChangedError("It was moved or tagged meanwhile; index it again")
                    await self._verify_registered_source(doc)
                    await self._publish_document(
                        doc, points, extracted.page_starts, unread_pages=extracted.unread_pages
                    )
                    total_points += len(points)
                    logger.debug(f"Indexed {doc.filename}: {len(points)} points")
                    if doc.requires_visuals():
                        pending.append((doc, self.document_store.start_indexing(doc)))
                        continue
                    self.document_store.mark_indexed(doc)
                profiles += doc.profiled_tables
                indexed_count += 1
            except CircuitBreakerOpenError as e:
                # Every other document would wait out the same outage in turn.
                outage = e
                self.document_store.revert_to_extracted(doc, str(e))
                left = len(docs_to_index) - position
                logger.error(f"Embedding unavailable, leaving out {left} documents: {e}")
                errors.append(f"{left} document(s) not indexed: {e}")
                break
            except Exception as e:
                logger.error(f"Failed to index document {doc.id}: {e}")
                errors.append(f"{doc.filename}: indexing failed - {e}")

        logger.info(f"Indexed {indexed_count} documents with {total_points} points")

        return {
            **table_coverage(profiles),
            "indexed": indexed_count,
            "points": total_points,
            "total": self.document_store.count(),
            "errors": errors or None,
            "unavailable_sources": unavailable_sources,
            "outage": outage,
        }

    def _is_taken(self, before: Document, now: Document) -> bool:
        """Whether others have indexed a document since it was read before, or are about to."""
        return now.indexed_at != before.indexed_at and (
            now.extraction_status == ExtractionStatus.INDEXED
            or self.document_store.is_being_processed(now.id)
        )

    @embedding_operation(write=True)
    async def _select_outdated(self, force: bool) -> list[Document] | None:
        """The documents to index, or None if there are none at all."""
        await self._ensure_components()
        await self.ensure_collection()
        if force:
            await self._recount_vocabulary()

        # Index the entire corpus. iter_all() streams every matching document;
        # query()/list_summaries() default to a 50-row limit and would silently
        # truncate a larger backlog.
        #
        # Include indexed sources so a changed source-layout policy invalidates
        # old representations. Matching current hashes avoid re-extraction.
        # Documents of deleted files have left the index, and a running process
        # indexes what it has extracted.
        selection = {ExtractionStatus.EXTRACTED, ExtractionStatus.INDEXED}
        docs_to_index = [
            doc
            for doc in self.document_store.iter_all(extraction_status=selection)
            if doc.status != DocumentStatus.DELETED
            and (
                doc.extraction_status == ExtractionStatus.INDEXED
                or not self.document_store.is_being_processed(doc.id)
            )
        ]

        if not docs_to_index:
            return None

        # Filter for incremental updates
        if not force:
            indexed_hashes = await self._get_indexed_hashes()
            registered = self.document_store.list_indexed()
            with_text = [document_id for document_id, has_text in registered.items() if has_text]
            assert self.storage is not None
            gaps = await without_chunks(self.storage, self.collection_name, with_text)
            docs_to_index = [
                doc
                for doc in docs_to_index
                if doc.extraction_status == ExtractionStatus.EXTRACTED
                or self._doc_hash(doc) not in indexed_hashes
                or str(doc.id) in gaps
            ]
        return docs_to_index

    async def _extract_again(self, doc: Document) -> ExtractedContent:
        """Extract a registered document's content, and update its metadata in place."""
        if doc.doc_type == DocumentType.IMAGE and not await self.supports_images():
            error = "Image documents require an image-capable embedding profile"
            self.document_store.revert_to_extracted(doc, error)
            raise ExtractionError(error)
        await self._verify_registered_source(doc)
        # Extraction is synchronous and can run for minutes (OCR), so
        # keep it off the event loop that serves MCP requests.
        extracted = await asyncio.to_thread(
            extract_content, Path(doc.path), DocumentType(doc.doc_type)
        )
        await self._verify_registered_source(doc)
        if doc.doc_type == DocumentType.PDF:
            doc.word_count = extracted.word_count
            doc.page_count = extracted.page_count
            if doc.requires_visuals(extracted.extraction_method) and not (
                await self.supports_images()
            ):
                error = "PDF requires an image-capable embedding profile"
                self.document_store.revert_to_extracted(doc, error)
                raise ExtractionError(error)
        elif doc.doc_type in {DocumentType.CSV, DocumentType.XLSX}:
            doc.word_count = extracted.word_count
            doc.profiled_tables = extracted.profiled_tables
        elif doc.doc_type in {DocumentType.TXT, DocumentType.MD, DocumentType.DOCX}:
            doc.word_count = extracted.word_count
            if doc.doc_type == DocumentType.MD and not doc.title:
                doc.title = extracted.title
        return extracted

    @staticmethod
    async def _verify_registered_source(document: Document) -> None:
        """Repair only the registered file identity, including after extraction."""
        try:
            current_hash = await asyncio.to_thread(compute_file_hash, Path(document.path))
        except OSError as error:
            raise SourceChangedError(
                "Source became unavailable during repair; rescan the document before retrying"
            ) from error
        if current_hash != document.content_hash:
            raise SourceChangedError(
                "Source hash differs from registration; "
                "rescan the document before repairing its index"
            )

    @embedding_operation(write=True, embeds=False)
    async def delete_document_index(self, document_id: UUID) -> None:
        """
        Remove a document from the index.

        The vocabulary contribution is retired only once the points are
        confirmed gone. Subtracting after a failed delete would leave the
        document searchable while its terms had been written off, which
        understates the document frequency of everything still in it. Nor can
        the terms be retired afterwards if they are not read before.

        Args:
            document_id: Document UUID to remove

        Raises:
            IndexDeletionError: If the document is, or may be, still in the index.
                Whoever forgets it nevertheless leaves it there for good.
        """
        await self._ensure_components()
        # A cancelled request must not get between the points and their words.
        with anyio.CancelScope(shield=True):
            try:
                was_indexed, tokens = await self._indexed_token_set(document_id)
            except Exception as e:
                raise IndexDeletionError(error_message(e)) from e
            self.document_store.mark_unindexed(document_id)
            await self._delete_document_points(document_id)
            self.document_store.delete_visuals(document_id)
            if was_indexed:
                self._update_vocabulary(
                    added_tokens=[],
                    removed_tokens=[tokens],
                    net_doc_change=-1,
                )

    def _split_document(
        self,
        document: Document,
        content: str,
    ) -> tuple[str, list[DocumentChunk]]:
        """Split a document into the units that become points.

        Returns the summary text and the chunks that will be stored. A
        standalone image has no body text, only its summary.
        """
        if document.doc_type == DocumentType.IMAGE:
            return self._generate_doc_summary(document), []
        return self._generate_doc_summary(document), chunk_document(document.id, content)

    async def _build_points(
        self,
        document: Document,
        summary: str,
        chunks: list[DocumentChunk],
        *,
        retry_timeout: float | None = None,
    ) -> list[PointStruct]:
        """Embed a document's summary and chunks as points, still without sparse vectors."""
        points: list[PointStruct] = []

        canonical = [
            self._create_point(
                point_type="document",
                document=document,
                content=summary,
                embedding=[],
                source_layout=_source_layout(document),
            )
        ]

        # Create chunk points
        for chunk in chunks:
            canonical.append(
                self._create_point(
                    point_type="doc_chunk",
                    document=document,
                    content=chunk.content,
                    embedding=[],
                    chunk_index=chunk.chunk_index,
                    section_title=chunk.section_title,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    source_layout=_source_layout(document),
                )
            )
        for point in canonical:
            points.extend(await self._fragment_point(point, retry_timeout=retry_timeout))
        return points

    async def _fragment_point(
        self, point: PointStruct, *, retry_timeout: float | None = None
    ) -> list[PointStruct]:
        """Embed every source span without multiplying the canonical raw payload."""
        assert self.embedder is not None
        assert point.payload is not None
        return await fragment_point(
            self.embedder,
            point_id=str(point.id) if isinstance(point.id, UUID) else point.id,
            payload=point.payload,
            sparse=NO_SPARSE,
            vectorize=lambda _: NO_SPARSE,
            retry_timeout=retry_timeout,
        )

    def _create_point(
        self,
        point_type: str,
        document: Document,
        content: str,
        embedding: list[float],
        chunk_index: int | None = None,
        section_title: str | None = None,
        char_start: int | None = None,
        char_end: int | None = None,
        source_layout: int | None = None,
    ) -> PointStruct:
        """Create a point, whose sparse vector waits for the document to be counted."""
        # Generate deterministic key for point ID
        if chunk_index is not None:
            key = f"{point_type}:{document.id}:{chunk_index}"
        else:
            key = f"{point_type}:{document.id}"

        # Build payload
        payload: dict = {
            "type": point_type,
            "document_id": str(document.id),
            "content": content,
            "embedding_text_field": "content",
            "content_hash": document.content_hash,
            "filename": document.filename,
            "path": document.path,
            "doc_type": document.doc_type,  # Already string due to use_enum_values=True
            "title": document.title,
            "tags": document.tags,
            "doc_hash": self._doc_hash(document, source_layout),
            "indexed_at": datetime.now(UTC).isoformat(),
        }

        if chunk_index is not None:
            payload["chunk_index"] = chunk_index
        if section_title:
            payload["section_title"] = section_title
        if char_start is not None:
            payload["char_start"] = char_start
        if char_end is not None:
            payload["char_end"] = char_end
        if source_layout is not None:
            payload["source_layout"] = source_layout

        return create_hybrid_point_with_key(key, embedding, NO_SPARSE, payload)

    def _generate_doc_summary(self, document: Document) -> str:
        """Generate auxiliary metadata evidence, never a replacement for body text."""
        parts = [document.filename]
        if document.title and document.title != document.filename:
            parts.append(document.title)
        if document.tags:
            parts.append(f"Tags: {', '.join(document.tags)}")
        return " | ".join(parts)

    def _doc_hash(self, document: Document, source_layout: int | None = None) -> str:
        """
        Generate truncated hash for incremental indexing cache key.

        This combines document identity, source layout, content_hash and mutable
        metadata (title, tags) to detect when a document needs reindexing. The 16-char truncation is
        acceptable here because:
        1. This is only for cache invalidation, not document identity
        2. Full content_hash is preserved in the document record
        3. 64 bits provides sufficient collision resistance for ~10K documents
           (birthday paradox: sqrt(2^64) = 4B collisions before ~50% probability)
        """
        # A tag change or rename replaces only the summary, not the body it describes.
        layout = _source_layout(document) if source_layout is None else source_layout
        content = (
            f"{layout}:{document.id}:{document.content_hash}:"
            f"{document.title or ''}:{','.join(document.tags)}"
        )
        if document.doc_type in {DocumentType.TXT, DocumentType.MD}:
            content += ":whole-file-text-v1"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    async def _get_indexed_hashes(self, document_id: UUID | None = None) -> set[str]:
        """Get hashes of already indexed documents, or of just one.

        Errors are raised, as all documents would be extracted and embedded again if
        they looked unindexed.
        """
        assert self.storage is not None
        conditions = [
            FieldCondition(key="type", match=MatchValue(value="document")),
            FieldCondition(
                key="source_layout",
                match=MatchAny(any=[SOURCE_LAYOUT_VERSION, WORD_LAYOUT_VERSION]),
            ),
        ]
        if document_id is not None:
            conditions.append(
                FieldCondition(key="document_id", match=MatchValue(value=str(document_id)))
            )
        payloads = await self.storage.scroll_points(
            self.collection_name,
            filter_conditions=conditions,
            payload_fields=["doc_hash"],
            limit=10000,
            max_results=0,
        )
        return {payload.get("doc_hash", "") for payload in payloads}

    async def _delete_document_points(self, document_id: UUID) -> None:
        """Delete all points of a document, or raise an IndexDeletionError.

        An error of Qdrant does not prove that the points survived: it may have
        applied the delete and lost only the response. The points are therefore
        read back before reporting failure, and their absence counts as
        success. If that read fails too the outcome is genuinely unknown, and
        failure is the safer answer, because it keeps the document's registration
        and vocabulary contribution for content that may still be searchable.
        """
        assert self.storage is not None
        try:
            await self.storage.delete_by_filter(
                self.collection_name,
                field="document_id",
                value=str(document_id),
            )
        except Exception as e:
            try:
                # A fragment or visual can outlive its canonical text points.
                # It is searchable even though it contributes no vocabulary.
                survivor = await self.storage.scroll_points(
                    self.collection_name,
                    [FieldCondition(key="document_id", match=MatchValue(value=str(document_id)))],
                    payload_fields=["document_id"],
                    limit=1,
                    max_results=1,
                )
            except Exception as read_error:
                logger.warning(
                    f"Could not confirm whether document {document_id} was deleted: {read_error}"
                )
                raise IndexDeletionError(error_message(e)) from e
            if survivor:
                raise IndexDeletionError(error_message(e)) from e

    async def _refresh_indexed_summary(self, document: Document) -> None:
        """Rebuild an indexed document's summary and the contribution it carries.

        The summary text is ``filename | title | Tags: ...``. A tag or filename
        change rewrites that point alone. The document's token set is the union
        of its canonical points, so the new set is that of the stored chunks
        plus the new summary. Terms that also live in a chunk stay in the union
        and are not retired. The document count does not change.

        A document without a stored summary of its content gains none here. That
        of a deleted file has left the index, for example, and a lone summary,
        counted by nobody, would make its next indexing take it for counted.
        """
        points = await self._build_summary(document)
        if not points:
            return
        stored = await self._stored_tokens(document.id)
        tokens = self._token_set([self._generate_doc_summary(document)])
        assert self.storage is not None
        await self._write_counted(
            document.id,
            points,
            tokens | stored.get("doc_chunk", set()),
            set().union(*stored.values()),
            partial(upsert_fragment_group, self.storage, self.collection_name, points),
        )
        logger.debug(f"Refreshed summary point for document {document.id}")

    async def _build_summary(self, document: Document) -> list[PointStruct]:
        """Embed a new summary to replace a stored one, without certifying an older body layout."""
        assert self.storage is not None
        previous = await self.storage.scroll_points(
            self.collection_name,
            filter_conditions=[
                FieldCondition(key="type", match=MatchValue(value="document")),
                FieldCondition(key="document_id", match=MatchValue(value=str(document.id))),
            ],
            payload_fields=["source_layout", "content_hash", FRAGMENT_KEY],
            max_results=0,
        )
        hashes = {p.get("content_hash") for p in previous} - {None}
        if not previous or hashes - {document.content_hash}:
            return []
        layout = next(
            (p.get("source_layout") for p in previous if not is_derived_fragment(p)), None
        )
        point = self._create_point(
            point_type="document",
            document=document,
            content=self._generate_doc_summary(document),
            embedding=[],
            source_layout=layout,
        )
        return await self._fragment_point(point, retry_timeout=SINGLE_WRITE_RETRY_TIMEOUT)

    async def _replace_document_points(
        self,
        document_id: UUID,
        points: list[PointStruct],
    ) -> None:
        """Write validated, byte-bounded groups before pruning obsolete document IDs."""
        if not points:
            raise RuntimeError(f"Point construction produced no points for document {document_id}")
        assert self.storage is not None
        groups: dict[int | str, list[PointStruct]] = {}
        keep_ids = {point.id for point in points}
        if len(keep_ids) != len(points) or 0 in keep_ids:
            raise ValueError("Document replacement contains duplicate or reserved point IDs")
        for point in points:
            payload = point.payload or {}
            if payload.get("document_id") != str(document_id) or payload.get("type") not in {
                "document",
                "doc_chunk",
            }:
                raise ValueError("Document replacement contains a foreign point")
            marker = fragment_marker(payload)
            parent_id = marker["parent_id"] if marker else point.id
            if isinstance(parent_id, UUID):
                parent_id = str(parent_id)
            groups.setdefault(parent_id, []).append(point)
        # Invalidate an existing completion marker before any partial update, and have
        # the document indexed again if this does not get to its end.
        # The final summary publishes it only after body writes and stale-ID cleanup.
        self.document_store.mark_unindexed(document_id)
        await self.storage.update_payload(
            self.collection_name,
            filter_conditions=[
                FieldCondition(key="document_id", match=MatchValue(value=str(document_id))),
                FieldCondition(key="type", match=MatchValue(value="document")),
            ],
            payload={"source_layout": None},
        )
        ordered = sorted(
            groups.values(), key=lambda group: (group[0].payload or {}).get("type") == "document"
        )
        summaries = []
        for group in ordered:
            group.sort(
                key=lambda point: (fragment_marker(point.payload or {}) or {}).get("index", 0)
            )
            if (group[0].payload or {}).get("type") == "document":
                summaries.append(group)
            else:
                await upsert_fragment_group(self.storage, self.collection_name, group)

        client = await self.storage.get_client()
        # Text-only reindexing must also retire visuals from older source bytes.
        # Keep same-hash visuals until a replacement has been prepared.
        content_hash = (points[0].payload or {}).get("content_hash")
        prune_types = list(TEXT_POINT_TYPES)
        preserve = None
        if content_hash:
            prune_types.extend(["doc_image", "doc_page"])
            preserve = Filter(
                must=[
                    VISUAL_FILTER,
                    FieldCondition(key="content_hash", match=MatchValue(value=content_hash)),
                ]
            )
        prune = Filter(
            must=[
                FieldCondition(key="document_id", match=MatchValue(value=str(document_id))),
                FieldCondition(key="type", match=MatchAny(any=prune_types)),
            ],
            must_not=[preserve] if preserve else None,
        )
        offset = None
        while True:
            existing, offset = await client.scroll(
                self.collection_name,
                scroll_filter=prune,
                offset=offset,
                limit=128,
                with_payload=False,
                with_vectors=False,
            )
            stale = [point.id for point in existing if point.id not in keep_ids]
            if stale:
                await client.delete(
                    self.collection_name,
                    points_selector=PointIdsList(points=stale),
                    wait=True,
                    ordering=WriteOrdering.STRONG,
                )
            if offset is None:
                break
        if content_hash:
            self.document_store.delete_stale_visuals(document_id, content_hash)
        for group in summaries:
            await upsert_fragment_group(self.storage, self.collection_name, group)

    # ------------------------------------------------------------------
    # Visual points
    #
    # A visual point embeds one image (a standalone image, or a rendered PDF
    # page) with a short caption. Its multimodal source is kept in
    # ``embedding_source`` and its pixels in the shared MediaStore, so a model
    # swap can re-embed it. It carries no ``content``: the vocabulary
    # contribution stays the text points' alone, and its sparse vector reuses
    # the summary's terms (filename, title, tags), which are registered already.
    #
    # Rendering, normalization and embedding run before the write lock is
    # taken; the lock covers only the point swap and the registry rows.
    # ------------------------------------------------------------------

    async def supports_images(self) -> bool:
        """Whether the active embedding profile embeds images."""
        await self._ensure_components()
        assert self.embedder is not None
        return self.embedder.supports_modality("image")

    async def _visuals_current(self, document: Document, pages: list[int]) -> bool:
        """Whether the stored visuals already cover these pages of this content."""
        rows = self.document_store.list_visuals(document.id)
        if [row.page_number for row in rows] != pages or any(
            row.content_hash != document.content_hash for row in rows
        ):
            return False
        async with self.collection_operation(write=False):
            assert self.storage is not None
            payloads = await self.storage.scroll_points(
                self.collection_name,
                filter_conditions=[
                    FieldCondition(key="document_id", match=MatchValue(value=str(document.id))),
                    VISUAL_FILTER,
                ],
                payload_fields=["content_hash"],
                max_results=0,
            )
        return len(payloads) == len(pages) and all(
            p.get("content_hash") == document.content_hash for p in payloads
        )

    def _visual_point(
        self,
        document: Document,
        page: int,
        part: ImagePart,
        item: MultimodalInput,
        vector: list[float],
    ) -> PointStruct:
        assert self.global_vocab is not None
        assert self.embedder is not None
        point_type = "doc_image" if document.doc_type == DocumentType.IMAGE else "doc_page"
        payload = {
            "type": point_type,
            "modality": "visual",
            "page_number": page,
            "document_id": str(document.id),
            "content_hash": document.content_hash,
            "filename": document.filename,
            "path": document.path,
            "title": document.title,
            "doc_type": document.doc_type,
            "tags": document.tags,
            "media_sha256": part.sha256,
            "media_mime": part.mime,
            "media_width": part.width,
            "media_height": part.height,
            "embedding_source": build_embedding_source(
                item, prep=self.embedder.media_preprocessing
            ),
            "indexed_at": datetime.now(UTC).isoformat(),
        }
        sparse = self.global_vocab.vectorize_document(self._generate_doc_summary(document))
        return create_hybrid_point_with_key(
            f"{point_type}:{document.id}:{page}", vector, sparse, payload
        )

    async def index_document_visuals(
        self,
        document: Document,
        *,
        force: bool = False,
        extraction_method: str = "",
        bulk: bool = False,
    ) -> int:
        """Embed a standalone image or selected PDF pages as visual points.

        Returns the number of points written. A text-only profile skips optional
        PDF visuals but cannot index a visual-only document. Pages no longer
        selected by the policy are removed, even without ``force``. ``bulk``
        outlasts a longer outage of the embedding service.
        """
        if document.doc_type not in {DocumentType.IMAGE, DocumentType.PDF}:
            return 0
        if not await self.supports_images():
            if document.requires_visuals(extraction_method):
                raise ValueError("Visual indexing requires an image-capable embedding profile")
            return 0
        assert self.embedder is not None
        disabled = document.doc_type == DocumentType.PDF and (
            settings.visual_pages == "off" or settings.visual_max_pages == 0
        )
        if disabled:
            pages = []
        else:
            await self._verify_registered_source(document)
            pages = await asyncio.to_thread(visual_pages, document, extraction_method)
        if not pages and document.requires_visuals(extraction_method):
            raise ExtractionError(f"No visual pages selected for {document.filename}")
        if not force and await self._visuals_current(document, pages):
            return 0
        rendered = await asyncio.to_thread(render_visuals, document, pages) if pages else []
        if pages and not rendered:
            raise ExtractionError(f"Could not render any selected pages of {document.filename}")

        store = media_store()
        points: list[PointStruct] = []
        rows: list[DocumentVisual] = []
        for page, image in rendered:
            part = await asyncio.to_thread(store.put_normalized, image)
            caption = document.title or document.filename
            if document.doc_type == DocumentType.PDF:
                caption = f"{caption} (page {page})"
            item = MultimodalInput((TextPart(caption), part))
            vector = await self.embedder.embed_multimodal_single_cached(
                item,
                media_store=store,
                retry_timeout=None if bulk else SINGLE_WRITE_RETRY_TIMEOUT,
            )
            points.append(self._visual_point(document, page, part, item, vector))
            assert part.width is not None and part.height is not None
            rows.append(
                DocumentVisual(
                    document_id=str(document.id),
                    page_number=page,
                    media_sha256=part.sha256,
                    mime=part.mime,
                    width=part.width,
                    height=part.height,
                    status="indexed",
                    indexed_at=datetime.now(UTC).isoformat(),
                    content_hash=document.content_hash,
                )
            )

        if not disabled:
            await self._verify_registered_source(document)
        async with self.collection_operation(write=True):
            current = self.document_store.read(document.id)
            if (
                current is None
                or current.content_hash != document.content_hash
                or not _same_metadata(current, document)
            ):
                raise SourceChangedError("Document changed while its visuals were prepared")
            await self.ensure_collection()
            assert self.storage is not None
            if points:
                await self.storage.upsert_batch(self.collection_name, points)
            client = await self.storage.get_client()
            keep: list[int | str | UUID] = [point.id for point in points]
            await client.delete(
                self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(key="document_id", match=MatchValue(value=str(document.id))),
                        VISUAL_FILTER,
                    ],
                    must_not=[HasIdCondition(has_id=keep)] if keep else None,
                ),
                wait=True,
                ordering=WriteOrdering.STRONG,
            )
            self.document_store.replace_visuals(document.id, rows)
        logger.info(f"Indexed {len(points)} visuals for document {document.id}")
        return len(points)

    async def index_all_visuals(self, *, force: bool = False) -> dict:
        """Visually index every indexed PDF and standalone image."""
        return (await self._index_all_visuals(force))[0]

    async def _index_all_visuals(self, force: bool) -> tuple[dict, CircuitBreakerOpenError | None]:
        """The result, and the error of an embedding outage that ended the run early."""
        documents = pages = 0
        errors: list[str] = []
        outage: CircuitBreakerOpenError | None = None
        for document in self.document_store.iter_all(extraction_status=ExtractionStatus.INDEXED):
            if (
                document.doc_type not in {DocumentType.IMAGE, DocumentType.PDF}
                or document.status == DocumentStatus.DELETED
            ):
                continue
            try:
                written = await self.index_document_visuals(document, force=force, bulk=True)
            except Exception as e:
                if document.requires_visuals() and not isinstance(e, SourceChangedError):
                    error = f"Visual indexing failed: {e}"
                    self.document_store.revert_to_extracted(document, error)
                logger.warning(f"Visual indexing failed for {document.filename}: {e}")
                errors.append(f"{document.filename}: {e}")
                if isinstance(e, CircuitBreakerOpenError):
                    outage = e  # Every other document would wait it out in turn.
                    break
                continue
            if written:
                documents += 1
                pages += written
        return {"documents": documents, "pages": pages, "errors": errors or None}, outage

    async def _refresh_visual_sparse(self, document: Document) -> None:
        """Re-derive visual points' sparse vectors from the current summary terms."""
        assert self.storage is not None
        assert self.global_vocab is not None
        client = await self.storage.get_client()
        condition = Filter(
            must=[
                FieldCondition(key="document_id", match=MatchValue(value=str(document.id))),
                VISUAL_FILTER,
            ]
        )
        offset = None
        sparse = None
        while True:
            records, offset = await client.scroll(
                self.collection_name,
                scroll_filter=condition,
                offset=offset,
                limit=256,
                with_payload=False,
                with_vectors=False,
            )
            if records:
                if sparse is None:
                    sparse = sparse_to_qdrant(
                        self.global_vocab.vectorize_document(self._generate_doc_summary(document))
                    )
                await client.update_vectors(
                    self.collection_name,
                    points=[PointVectors(id=r.id, vector={"sparse": sparse}) for r in records],
                    wait=True,
                )
            if offset is None:
                break

    @embedding_operation(write=True)
    async def relocate_document(self, document_id: UUID, old_path: str, new_path: str) -> None:
        """
        Propagate the move or rename of a document's file into the vector index.

        Every point carries the path and the filename, which are returned with search
        results. The document summary point additionally embeds the filename in its
        searchable content (see ``_generate_doc_summary``), so a rename rebuilds it.
        This is metadata-only and does not need the source file.

        Failures are raised. No later run would notice that the index still has the
        former name, unless the document is indexed again.

        Args:
            document_id: Document UUID
            old_path: Path that the index has
            new_path: Path that the document is registered with by now
        """
        await self._ensure_components()
        assert self.storage is not None  # set by _ensure_components
        filename = Path(new_path).name
        await self.storage.update_payload(
            self.collection_name,
            filter_conditions=[
                FieldCondition(key="document_id", match=MatchValue(value=str(document_id))),
            ],
            payload={"path": new_path, "filename": filename},
        )
        document = self.document_store.read(document_id)
        if document is not None and filename != Path(old_path).name:
            await self._refresh_indexed_summary(document)
            await self._refresh_visual_sparse(document)

    @embedding_operation(write=True)
    async def update_document_tags_in_index(self, document: Document) -> None:
        """
        Propagate a document's current tags into the vector index.

        Every point carries a ``tags`` payload used to filter searches, and the
        document summary point additionally embeds the tags in its searchable
        content (see ``_generate_doc_summary``). A tag change must update both,
        or the index keeps matching and serving the document's previous tags
        until a full reindex. Those summary tokens belong to the document's
        vocabulary contribution, which is updated to the new summary before
        that point is vectorized.

        Updates the tags payload on every existing point and, when the document
        is indexed, regenerates the summary point so its content and vectors
        reflect the new tags. This is metadata-only and does not need the
        source file. Failures reach the caller so it can retry. The summary
        holds a hash of the tags and is only written once the other points have
        them, so ``index_all`` finds a document whose tags did not get here.

        Args:
            document: The document with its updated tags.
        """
        await self._ensure_components()
        assert self.storage is not None  # set by _ensure_components
        # Tag filter payload on every point (no-op if the document is unindexed).
        await self.storage.update_payload(
            self.collection_name,
            filter_conditions=[
                FieldCondition(key="document_id", match=MatchValue(value=str(document.id))),
            ],
            payload={"tags": document.tags},
        )
        # Repeating a tag update need not embed the same summary again.
        if self._doc_hash(document) not in await self._get_indexed_hashes(document.id):
            await self._refresh_indexed_summary(document)
        await self._refresh_visual_sparse(document)

    async def close(self) -> None:
        """Close async resources."""
        if self.storage is not None:
            await self.storage.close()
        if self.embedder is not None:
            await self.embedder.close()
