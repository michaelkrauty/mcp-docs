"""Document indexer for Qdrant with hybrid search support."""

import asyncio
import hashlib
import logging
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from qdrant_client.models import (
    FieldCondition,
    Filter,
    HasIdCondition,
    MatchAny,
    MatchValue,
    PointIdsList,
    PointStruct,
    PointVectors,
    SparseVector,
    WriteOrdering,
)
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
from vector_core.indexing.points import sparse_to_qdrant
from vector_core.storage.embedding_fragments import (
    fragment_marker,
    fragment_point,
    is_derived_fragment,
    upsert_fragment_group,
)
from vector_core.utils.hashing import compute_file_hash

from mcp_docs.embedding import EmbeddingCollection, embedding_operation
from mcp_docs.extraction.extractor import extract_content
from mcp_docs.indexing.chunker import DocumentChunker, chunk_document
from mcp_docs.indexing.visuals import media_store, render_visuals, visual_pages
from mcp_docs.models import (
    Document,
    DocumentChunk,
    DocumentType,
    ExtractedContent,
    ExtractionError,
    ExtractionStatus,
    SourceChangedError,
)
from mcp_docs.payload_indexes import DOCUMENT_PAYLOAD_INDEXES
from mcp_docs.settings import settings
from mcp_docs.storage.database import DocumentStore, DocumentVisual

logger = logging.getLogger(__name__)

# Codebase ID for GlobalVocabulary registration
DOCS_CODEBASE_ID = "docs"
SOURCE_LAYOUT_VERSION = 2
TEXT_POINT_TYPES = ["document", "doc_chunk"]
VISUAL_FILTER = FieldCondition(key="modality", match=MatchValue(value="visual"))


class DocumentIndexer(EmbeddingCollection):
    """
    Indexes documents into Qdrant for hybrid search.

    Uses vector-core components:
    - EmbeddingClient for dense vectors
    - GlobalVocabulary for cross-codebase sparse vectors (two-pass indexing)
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
        self._chunker = DocumentChunker()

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
    # A document's token set is derived from the text of its points (summary
    # plus chunks) rather than from the raw extracted content. That is the same
    # text the removal side reads back from Qdrant, and symmetry is what keeps
    # repeated edits from leaking document frequency. A tag or filename change
    # rewrites only the summary point, so its delta is that same union with the
    # new summary in place of the stored one, and the document count stays put.
    # ------------------------------------------------------------------

    def _token_set(self, texts: Iterable[str]) -> set[str]:
        """Vocabulary token set for one document, given its point texts."""
        tokens: set[str] = set()
        for text in texts:
            assert self.global_vocab is not None
            tokens.update(self.global_vocab.tokenize(text))
        return tokens

    async def _indexed_token_set(self, document_id: UUID) -> tuple[bool, set[str]]:
        """Tokens currently registered for a document, read back from its points.

        Returns ``(is_indexed, tokens)``. An unindexed document has no points
        and contributes nothing, which is distinct from an indexed document
        whose points happen to hold no usable tokens.
        """
        assert self.storage is not None  # set by _ensure_components
        payloads = await self.storage.scroll_points(
            self.collection_name,
            filter_conditions=[
                FieldCondition(key="document_id", match=MatchValue(value=str(document_id))),
                FieldCondition(key="type", match=MatchAny(any=TEXT_POINT_TYPES)),
            ],
            payload_fields=["content", "embedding_fragment"],
            max_results=0,
        )
        return bool(payloads), self._token_set(
            p.get("content") or "" for p in payloads if not is_derived_fragment(p)
        )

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

        Indexing must not fail because the shared vocabulary database was busy:
        a missed delta degrades ranking, while a raised error would lose the
        document. ``index_all(force=True)`` rebuilds the contribution from
        scratch and repairs any drift.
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

    async def _revert_vocabulary_update(self, document_id: UUID, registered: set[str]) -> None:
        """Restore the contribution for a document whose indexing failed.

        Which half of the replace failed decides what is actually stored: an
        embedding failure leaves the previous points intact, while a failed
        upsert after a successful delete leaves none. Rather than guess, read
        the points back and make the contribution describe them.

        Best-effort: a failure here is logged so the original indexing error is
        the one that propagates.
        """
        try:
            still_indexed, stored = await self._indexed_token_set(document_id)
        except Exception as e:
            logger.warning(
                f"Could not read back document {document_id} to repair its "
                f"vocabulary contribution: {e}"
            )
            return
        actual = [stored] if still_indexed else []
        self._update_vocabulary(
            added_tokens=actual,
            removed_tokens=[registered],
            net_doc_change=len(actual) - 1,
        )

    @embedding_operation(write=True)
    async def index_document(
        self,
        document_id: UUID,
        content: str,
        expected_content_hash: str | None = None,
        *,
        mark_indexed: bool = True,
    ) -> int:
        """
        Index a single document.

        The document's vocabulary contribution is updated before its vectors are
        built, so terms this document introduces are known to the vocabulary in
        time to appear in its own sparse vector.

        Args:
            document_id: Document UUID
            content: Extracted document content
            expected_content_hash: Registered hash of the source ``content`` was
                extracted from. When given, the registration and the file on
                disk must still match it, checked under the write lock.
            mark_indexed: Leave false when publishing required visuals next.

        Returns:
            Number of points indexed

        Raises:
            SourceChangedError: If the document was deleted, or it or its
                source changed, since ``content`` was extracted
        """
        await self._ensure_components()
        await self.ensure_collection()

        # Get document metadata
        document = self.document_store.read(document_id)
        if document is None:
            if expected_content_hash is not None:
                raise SourceChangedError("Document was deleted during extraction")
            logger.error(f"Document not found: {document_id}")
            return 0
        if expected_content_hash is not None:
            if document.content_hash != expected_content_hash:
                raise SourceChangedError(
                    "Document registration changed during extraction; "
                    "index it again to use the current source"
                )
            await self._verify_registered_source(document)

        if document.doc_type == DocumentType.IMAGE and not await self.supports_images():
            self.document_store.revert_failed_visuals(document.id, document.content_hash)
            raise ValueError("Image documents require an image-capable embedding profile")

        summary, chunks = self._split_document(document, content)
        added = self._token_set([summary, *(chunk.content for chunk in chunks)])
        was_indexed, previous = await self._indexed_token_set(document_id)

        applied = self._update_vocabulary(
            added_tokens=[added],
            removed_tokens=[previous] if was_indexed else [],
            net_doc_change=0 if was_indexed else 1,
        )

        # Embedding can fail, so preserve the existing index until replacements are ready.
        try:
            points = await self._build_points(document, summary, chunks)
            await self._replace_document_points(document_id, points)
        except Exception:
            if applied:
                await self._revert_vocabulary_update(document_id, added)
            raise

        if mark_indexed:
            self.document_store.update(document_id, extraction_status=ExtractionStatus.INDEXED)
        logger.info(f"Indexed document {document_id}: {len(points)} points")

        return len(points)

    async def index_all(self, force: bool = False, *, include_visuals: bool = False) -> dict:
        """Index text, then publish required visuals outside the text write lock."""
        pending: list[tuple[Document, str]] = []
        result = await self._index_all_text(force, pending)
        # Backfill only already-indexed documents. Required jobs are still
        # EXTRACTED, so --force cannot render them twice.
        if include_visuals and await self.supports_images():
            result["visuals"] = await self.index_all_visuals(force=force)
        if pending:
            visuals = result.setdefault("visuals", {"documents": 0, "pages": 0, "errors": None})
            for document, attempt in pending:
                try:
                    written = await self.index_document_visuals(document, force=True)
                    self.document_store.complete_visual_indexing(document, attempt)
                except Exception as e:
                    self.document_store.finish_indexing_attempt(document.id, attempt, str(e))
                    visuals["errors"] = visuals["errors"] or []
                    visuals["errors"].append(f"{document.filename}: {e}")
                else:
                    result["indexed"] += 1
                    visuals["documents"] += 1
                    visuals["pages"] += written
        return result

    @embedding_operation(write=True)
    async def _index_all_text(self, force: bool, pending: list[tuple[Document, str]]) -> dict:
        """
        Index all extracted documents using two-pass GlobalVocabulary pattern.

        Pass 1: Extract content and collect tokens for GlobalVocabulary training
        Pass 2: Generate embeddings and sparse vectors, create summary + chunk points

        Args:
            force: If True, reindex everything. If False, incremental update.

        Returns:
            Status dict with indexed count, points, errors
        """
        await self._ensure_components()
        await self.ensure_collection()

        # Index the entire corpus. iter_all() streams every matching document;
        # query()/list_summaries() default to a 50-row limit and would silently
        # truncate a larger backlog.
        #
        # Include indexed sources so a changed source-layout policy invalidates
        # old representations. Matching current hashes avoid re-extraction.
        selection = {ExtractionStatus.EXTRACTED, ExtractionStatus.INDEXED}
        docs_to_index = list(self.document_store.iter_all(extraction_status=selection))

        if not docs_to_index:
            logger.info("No documents to index")
            return {"indexed": 0, "total": self.document_store.count()}

        # Filter for incremental updates
        if not force:
            indexed_hashes = await self._get_indexed_hashes()
            docs_to_index = [
                doc
                for doc in docs_to_index
                if self._doc_hash(doc) not in indexed_hashes
                or (doc.extraction_status == ExtractionStatus.EXTRACTED and doc.requires_visuals())
            ]

        if not docs_to_index:
            logger.info("All documents already indexed")
            return {"indexed": 0, "total": self.document_store.count(), "skipped": True}

        logger.info(f"Indexing {len(docs_to_index)} documents")

        # Pass 1: Extract content and collect tokens for GlobalVocabulary
        # We re-extract content here since it's not stored in the database
        units: dict[UUID, tuple[str, list[DocumentChunk]]] = {}
        tokens_by_doc: dict[UUID, set[str]] = {}
        text_metadata: dict[UUID, ExtractedContent] = {}
        extraction_errors: list[str] = []
        unavailable_sources: list[dict[str, str]] = []

        for doc in docs_to_index:
            try:
                if doc.doc_type == DocumentType.IMAGE and not await self.supports_images():
                    self.document_store.revert_failed_visuals(doc.id, doc.content_hash)
                    raise ExtractionError(
                        "Image documents require an image-capable embedding profile"
                    )
                path = Path(doc.path)
                if not path.exists():
                    logger.warning(f"Document file not found: {doc.path}")
                    extraction_errors.append(f"{doc.filename}: file not found")
                    unavailable_sources.append(
                        {
                            "document_id": str(doc.id),
                            "path": doc.path,
                            "reason": "Source unavailable; retained index left unchanged",
                        }
                    )
                    continue

                # Re-extract content for indexing
                if doc.extraction_status == ExtractionStatus.INDEXED:
                    await self._verify_registered_source(doc)
                # Extraction is synchronous and can run for minutes (OCR), so
                # keep it off the event loop that serves MCP requests.
                extracted = await asyncio.to_thread(
                    extract_content, path, DocumentType(doc.doc_type)
                )
                if doc.extraction_status == ExtractionStatus.INDEXED:
                    await self._verify_registered_source(doc)
                if doc.doc_type == DocumentType.PDF:
                    doc.word_count = extracted.word_count
                    doc.page_count = extracted.page_count
                    if doc.requires_visuals(extracted.extraction_method) and not (
                        await self.supports_images()
                    ):
                        self.document_store.revert_failed_visuals(doc.id, doc.content_hash)
                        raise ExtractionError("PDF requires an image-capable embedding profile")
                elif doc.doc_type in {DocumentType.TXT, DocumentType.MD}:
                    text_metadata[doc.id] = extracted
                    if doc.doc_type == DocumentType.MD and not doc.title:
                        doc.title = extracted.title
                summary, chunks = self._split_document(doc, extracted.text)
                units[doc.id] = (summary, chunks)

                # Tokenize the text that will actually be stored as points, so
                # a later reindex or delete subtracts exactly what was added.
                tokens = self._token_set([summary, *(chunk.content for chunk in chunks)])
                tokens_by_doc[doc.id] = tokens
                logger.debug(f"Tokenized {doc.filename}: {len(tokens)} unique tokens")

            except ExtractionError as e:
                logger.warning(f"Failed to extract {doc.filename}: {e}")
                extraction_errors.append(f"{doc.filename}: {e}")
            except Exception as e:
                logger.error(f"Unexpected error extracting {doc.filename}: {e}")
                extraction_errors.append(f"{doc.filename}: {e}")

        if not units:
            logger.error("No documents could be extracted for indexing")
            return {
                "indexed": 0,
                "total": self.document_store.count(),
                "errors": extraction_errors,
                "unavailable_sources": unavailable_sources,
            }

        # Register the vocabulary before Pass 2 vectorizes anything, so every
        # term in this batch is available to every document in it.
        logger.info(f"Registering vocabulary from {len(tokens_by_doc)} documents")
        registered = await self._register_batch_vocabulary(
            docs_to_index, tokens_by_doc, force=force
        )

        # Pass 2: Generate embeddings and create points (summary + chunks)
        total_points = 0
        indexed_count = 0

        for doc in docs_to_index:
            if doc.id not in units:
                continue  # Extraction failed for this doc

            try:
                summary, chunks = units[doc.id]

                # Create both summary AND chunk points (like index_document does)
                points = await self._build_points(doc, summary, chunks)
                if doc.extraction_status == ExtractionStatus.INDEXED:
                    await self._verify_registered_source(doc)
                await self._replace_document_points(doc.id, points)

                total_points += len(points)
                logger.debug(f"Indexed {doc.filename}: {len(points)} points")

                if doc.requires_visuals():
                    pending.append((doc, self.document_store.start_visual_indexing(doc)))
                    continue
                if doc.id in text_metadata:
                    self.document_store.update(
                        doc.id,
                        title=doc.title,
                        word_count=text_metadata[doc.id].word_count,
                        extraction_status=ExtractionStatus.INDEXED,
                    )
                elif doc.doc_type == DocumentType.PDF:
                    self.document_store.update(
                        doc.id,
                        word_count=doc.word_count,
                        page_count=doc.page_count,
                        extraction_status=ExtractionStatus.INDEXED,
                    )
                else:
                    self.document_store.update(doc.id, extraction_status=ExtractionStatus.INDEXED)
                indexed_count += 1

            except Exception as e:
                logger.error(f"Failed to index document {doc.id}: {e}")
                extraction_errors.append(f"{doc.filename}: indexing failed - {e}")
                if registered:
                    await self._revert_vocabulary_update(doc.id, tokens_by_doc[doc.id])

        logger.info(f"Indexed {indexed_count} documents with {total_points} points")

        return {
            "indexed": indexed_count,
            "points": total_points,
            "total": self.document_store.count(),
            "errors": extraction_errors if extraction_errors else None,
            "unavailable_sources": unavailable_sources,
        }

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

    async def _register_batch_vocabulary(
        self,
        docs_to_index: list[Document],
        tokens_by_doc: dict[UUID, set[str]],
        force: bool,
    ) -> bool:
        """Fold one ``index_all`` batch into the docs vocabulary contribution.

        Returns whether the contribution was updated, so Pass 2 does not
        compensate for a delta that never landed.

        A force rebuild reindexes the whole corpus, so it replaces the
        contribution outright. Documents whose extraction failed keep their
        existing points, so their stored tokens are carried over rather than
        dropped: silently retiring the contribution of content that is still
        searchable would understate every one of its terms' document frequency.

        An incremental run only sees the documents that changed, so it applies a
        delta instead. Replacing the contribution there would subtract the
        entire unchanged corpus and reset the document count to the size of the
        batch.
        """
        await self._ensure_components()

        if not force:
            added: list[set[str]] = []
            removed: list[set[str]] = []
            new_documents = 0
            for doc in docs_to_index:
                tokens = tokens_by_doc.get(doc.id)
                if tokens is None:
                    continue  # Extraction failed: its points and tokens both stand
                added.append(tokens)
                was_indexed, previous = await self._indexed_token_set(doc.id)
                if was_indexed:
                    removed.append(previous)
                else:
                    new_documents += 1
            return self._update_vocabulary(
                added_tokens=added,
                removed_tokens=removed,
                net_doc_change=new_documents,
            )

        tokens_per_doc = [tokens_by_doc[doc.id] for doc in docs_to_index if doc.id in tokens_by_doc]
        for doc in docs_to_index:
            if doc.id in tokens_by_doc:
                continue
            was_indexed, stored = await self._indexed_token_set(doc.id)
            if was_indexed:
                tokens_per_doc.append(stored)

        try:
            assert self.global_vocab is not None
            self.global_vocab.register_codebase(DOCS_CODEBASE_ID, tokens_per_doc)
        except Exception as e:
            logger.warning(f"Failed to rebuild the docs vocabulary contribution: {e}")
            return False
        return True

    @embedding_operation(write=True)
    async def delete_document_index(self, document_id: UUID) -> None:
        """
        Remove a document from the index.

        The vocabulary contribution is retired only once the points are
        confirmed gone. Subtracting after a failed delete would leave the
        document searchable while its terms had been written off, which
        understates the document frequency of everything still in it.

        Args:
            document_id: Document UUID to remove
        """
        was_indexed, tokens = await self._indexed_token_set_safe(document_id)
        deleted = await self._delete_document_points(document_id)
        if deleted:
            self.document_store.delete_visuals(document_id)
        if was_indexed and deleted:
            self._update_vocabulary(
                added_tokens=[],
                removed_tokens=[tokens],
                net_doc_change=-1,
            )

    async def _indexed_token_set_safe(self, document_id: UUID) -> tuple[bool, set[str]]:
        """``_indexed_token_set`` for best-effort callers.

        Deletion must proceed even if the tokens cannot be read back; the cost
        is a stale contribution that the next force rebuild repairs, which beats
        leaving the points in place.
        """
        await self._ensure_components()
        try:
            return await self._indexed_token_set(document_id)
        except Exception as e:
            logger.warning(
                f"Could not read document {document_id} back before deleting it "
                f"from the index; its vocabulary contribution is left in place: {e}"
            )
            return False, set()

    def _split_document(
        self,
        document: Document,
        content: str,
    ) -> tuple[str, list[DocumentChunk]]:
        """Split a document into the units that become points.

        Returns the summary text and the chunks that will be stored, so callers
        can derive the document's vocabulary token set without embedding
        anything. A standalone image has no body text, only its summary.
        """
        if document.doc_type == DocumentType.IMAGE:
            return self._generate_doc_summary(document), []
        chunks = chunk_document(document.id, content, document.page_count)

        return self._generate_doc_summary(document), chunks

    async def _build_points(
        self,
        document: Document,
        summary: str,
        chunks: list[DocumentChunk],
    ) -> list[PointStruct]:
        """Embed a document's summary and chunks and turn them into points."""
        points: list[PointStruct] = []

        canonical = [
            self._create_point(
                point_type="document",
                document=document,
                content=summary,
                embedding=[],
                source_layout=SOURCE_LAYOUT_VERSION,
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
                    source_layout=SOURCE_LAYOUT_VERSION,
                )
            )
        for point in canonical:
            points.extend(await self._fragment_point(point))
        return points

    async def _fragment_point(self, point: PointStruct) -> list[PointStruct]:
        """Embed every source span without multiplying the canonical raw payload."""
        assert self.embedder is not None
        assert self.global_vocab is not None
        assert isinstance(point.vector, dict)
        assert point.payload is not None
        sparse = point.vector["sparse"]
        assert isinstance(sparse, SparseVector)
        return await fragment_point(
            self.embedder,
            point_id=str(point.id) if isinstance(point.id, UUID) else point.id,
            payload=point.payload,
            sparse=sparse,
            vectorize=self.global_vocab.vectorize_document,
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
        """Create a Qdrant point with dense + sparse vectors."""
        # Generate deterministic key for point ID
        if chunk_index is not None:
            key = f"{point_type}:{document.id}:{chunk_index}"
        else:
            key = f"{point_type}:{document.id}"

        # Generate sparse vector
        assert self.global_vocab is not None
        sparse = self.global_vocab.vectorize_document(content)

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
            "doc_hash": self._doc_hash(document),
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

        return create_hybrid_point_with_key(key, embedding, sparse, payload)

    def _generate_doc_summary(self, document: Document) -> str:
        """Generate auxiliary metadata evidence, never a replacement for body text."""
        parts = [document.filename]
        if document.title and document.title != document.filename:
            parts.append(document.title)
        if document.tags:
            parts.append(f"Tags: {', '.join(document.tags)}")
        return " | ".join(parts)

    def _doc_hash(self, document: Document) -> str:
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
        content = (
            f"{SOURCE_LAYOUT_VERSION}:{document.id}:{document.content_hash}:"
            f"{document.title or ''}:{','.join(document.tags)}"
        )
        if document.doc_type in {DocumentType.TXT, DocumentType.MD}:
            content += ":whole-file-text-v1"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    async def _get_indexed_hashes(self) -> set[str]:
        """Get hashes of already indexed documents."""
        try:
            assert self.storage is not None
            results = await self.storage.scroll_points(
                self.collection_name,
                filter_conditions=[
                    FieldCondition(key="type", match=MatchValue(value="document")),
                    FieldCondition(
                        key="source_layout", match=MatchValue(value=SOURCE_LAYOUT_VERSION)
                    ),
                ],
                payload_fields=["doc_hash"],
                limit=10000,
                max_results=0,
            )
            # scroll_points returns list of payload dicts, not ScoredPoint objects
            return {p.get("doc_hash", "") for p in results if p}
        except Exception as e:
            logger.debug(f"Could not retrieve indexed hashes (collection may not exist): {e}")
            return set()

    async def _delete_document_points(self, document_id: UUID) -> bool:
        """Delete all points for a document, reporting whether it succeeded.

        Best-effort by design, because most callers would rather continue than
        fail; but the outcome is returned so a caller that draws a conclusion
        from the deletion, such as retiring the document's vocabulary
        contribution, can tell whether the points really went away.

        A raised error does not prove the points survived: Qdrant may have
        applied the delete and lost only the response. The points are therefore
        read back before reporting failure, and their absence counts as
        success. If that read fails too the outcome is genuinely unknown, and
        failure is the safer answer, because it leaves the contribution in
        place for content that may still be searchable.
        """
        # Ensure storage is initialized: this path may run on a cold indexer
        # (e.g. delete_document / remove_document_root right after startup),
        # and without this the missing storage would raise and be swallowed
        # below, silently orphaning the points.
        await self._ensure_components()
        try:
            assert self.storage is not None
            await self.storage.delete_by_filter(
                self.collection_name,
                field="document_id",
                value=str(document_id),
            )
        except Exception as e:
            logger.warning(f"Failed to delete document points: {e}")
            try:
                still_indexed, _ = await self._indexed_token_set(document_id)
            except Exception as read_error:
                logger.warning(
                    f"Could not confirm whether document {document_id} was deleted: {read_error}"
                )
                return False
            return not still_indexed
        return True

    async def _read_summary_vocabulary(self, document_id: UUID) -> tuple[bool, set[str], list[str]]:
        """Read the stored points a summary rewrite has to account for.

        One scroll. Returns ``(is_indexed, old_tokens, chunk_texts)``.
        ``old_tokens`` is the union of every canonical point's content, the
        same set ``_indexed_token_set`` returns. ``chunk_texts`` are the
        ``doc_chunk`` contents from that union, so the caller can swap in a
        new summary without reading the points again. Derived embedding
        fragments are not part of either.
        """
        assert self.storage is not None  # set by _ensure_components
        payloads = await self.storage.scroll_points(
            self.collection_name,
            filter_conditions=[
                FieldCondition(key="document_id", match=MatchValue(value=str(document_id))),
                FieldCondition(key="type", match=MatchAny(any=TEXT_POINT_TYPES)),
            ],
            payload_fields=["content", "type", "embedding_fragment"],
            max_results=0,
        )
        texts: list[str] = []
        chunk_texts: list[str] = []
        for payload in payloads:
            if is_derived_fragment(payload):
                continue
            content = payload.get("content")
            text = content if isinstance(content, str) else ""
            texts.append(text)
            if payload.get("type") == "doc_chunk":
                chunk_texts.append(text)
        return bool(payloads), self._token_set(texts), chunk_texts

    async def _refresh_indexed_summary(self, document: Document) -> None:
        """Rebuild an indexed document's summary and the contribution it carries.

        The summary text is ``filename | title | Tags: ...``. A tag or filename
        change rewrites that point alone. The document's token set is the union
        of its canonical points, which is what ``_indexed_token_set`` reads
        back, so the new set is the stored chunk text plus the new summary. Terms that
        also live in a chunk stay in the union and are not retired. The delta
        is applied before the new summary is vectorized, which is what lets a
        term this change introduces appear in the refreshed sparse vector. The
        document count does not change.

        ``extraction_status`` still decides whether a summary is rebuilt at
        all, so a document that was never indexed cannot gain a point here. No
        stored points means there is nothing to account for: the vocabulary is
        left alone and the summary is refreshed as before. A failed read takes
        that same path. A rebuild that fails after the delta landed is repaired
        from whatever points are actually stored. A delta that never landed is
        not inverted.

        Best-effort: failures are logged, not raised.
        """
        if document.extraction_status != ExtractionStatus.INDEXED:
            return

        new_tokens: set[str] | None = None
        applied = False
        try:
            indexed, old_tokens, chunk_texts = await self._read_summary_vocabulary(document.id)
        except Exception as e:
            logger.warning(
                f"Could not read document {document.id} back before refreshing its "
                f"summary; its vocabulary contribution is left unchanged: {e}"
            )
        else:
            if indexed:
                new_tokens = self._token_set([*chunk_texts, self._generate_doc_summary(document)])
                if new_tokens != old_tokens:
                    applied = self._update_vocabulary(
                        added_tokens=[new_tokens],
                        removed_tokens=[old_tokens],
                        net_doc_change=0,
                    )

        try:
            await self._refresh_summary(document)
            logger.debug(f"Refreshed summary point for document {document.id}")
        except Exception as e:
            if applied and new_tokens is not None:
                await self._revert_vocabulary_update(document.id, new_tokens)
            logger.warning(f"Failed to refresh summary point for document {document.id}: {e}")

    async def _refresh_summary(self, document: Document) -> None:
        """Refresh auxiliary evidence without certifying an older body layout."""
        assert self.storage is not None
        previous = await self.storage.scroll_points(
            self.collection_name,
            filter_conditions=[
                FieldCondition(key="type", match=MatchValue(value="document")),
                FieldCondition(key="document_id", match=MatchValue(value=str(document.id))),
            ],
            payload_fields=["source_layout", "embedding_fragment"],
            max_results=0,
        )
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
        await upsert_fragment_group(
            self.storage, self.collection_name, await self._fragment_point(point)
        )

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
        # Invalidate an existing completion marker before any partial update.
        # The final summary publishes it only after body writes and stale-ID cleanup.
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
        self, document: Document, *, force: bool = False, extraction_method: str = ""
    ) -> int:
        """Embed a standalone image or selected PDF pages as visual points.

        Returns the number of points written. A text-only profile skips optional
        PDF visuals but cannot index a visual-only document. Pages no longer
        selected by the policy are removed, even without ``force``.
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
            vector = await self.embedder.embed_multimodal_single_cached(item, media_store=store)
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
                or current.path != document.path
                or current.tags != document.tags
                or current.title != document.title
                or current.filename != document.filename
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
        documents = pages = 0
        errors: list[str] = []
        for document in self.document_store.iter_all(extraction_status=ExtractionStatus.INDEXED):
            if document.doc_type not in {DocumentType.IMAGE, DocumentType.PDF}:
                continue
            try:
                written = await self.index_document_visuals(document, force=force)
            except Exception as e:
                if document.requires_visuals() and not isinstance(e, SourceChangedError):
                    self.document_store.revert_failed_visuals(document.id, document.content_hash)
                logger.warning(f"Visual indexing failed for {document.filename}: {e}")
                errors.append(f"{document.filename}: {e}")
                continue
            if written:
                documents += 1
                pages += written
        return {"documents": documents, "pages": pages, "errors": errors or None}

    async def _refresh_visual_sparse(self, document: Document) -> None:
        """Re-derive visual points' sparse vectors from the current summary terms."""
        assert self.storage is not None
        assert self.global_vocab is not None
        try:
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
                            self.global_vocab.vectorize_document(
                                self._generate_doc_summary(document)
                            )
                        )
                    await client.update_vectors(
                        self.collection_name,
                        points=[PointVectors(id=r.id, vector={"sparse": sparse}) for r in records],
                        wait=True,
                    )
                if offset is None:
                    break
        except Exception as e:
            logger.warning(f"Failed to refresh visual points for document {document.id}: {e}")

    @embedding_operation(write=True)
    async def update_document_path_in_index(self, document_id: UUID, new_path: str) -> None:
        """
        Update path in vector index payloads for a document's chunks.

        Args:
            document_id: Document UUID
            new_path: New file path
        """
        await self._ensure_components()

        try:
            assert self.storage is not None
            await self.storage.update_payload(
                self.collection_name,
                filter_conditions=[
                    FieldCondition(key="document_id", match=MatchValue(value=str(document_id))),
                ],
                payload={"path": new_path},
            )
            logger.debug(f"Updated path in index for document {document_id}: {new_path}")
        except Exception as e:
            logger.warning(f"Failed to update path in index for document {document_id}: {e}")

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
        source file. Best-effort: failures are logged, not raised.

        Args:
            document: The document with its updated tags.
        """
        await self._ensure_components()
        assert self.storage is not None  # set by _ensure_components
        assert self.embedder is not None
        document_id = document.id

        # Tag filter payload on every point (no-op if the document is unindexed).
        try:
            await self.storage.update_payload(
                self.collection_name,
                filter_conditions=[
                    FieldCondition(key="document_id", match=MatchValue(value=str(document_id))),
                ],
                payload={"tags": document.tags},
            )
        except Exception as e:
            logger.warning(f"Failed to update tags payload for document {document_id}: {e}")

        await self._refresh_indexed_summary(document)
        await self._refresh_visual_sparse(document)

    @embedding_operation(write=True)
    async def update_document_filename_in_index(self, document: Document) -> None:
        """
        Propagate a document's current basename into the vector index.

        Every point carries a ``filename`` payload returned with search results,
        and the document summary point additionally embeds the filename in its
        searchable content (see ``_generate_doc_summary``). A rename must update
        both, or the index keeps reporting and matching the old basename until a
        full reindex. Those summary tokens belong to the document's vocabulary
        contribution, which is updated to the new summary before that point is
        vectorized.

        Updates the filename payload on every existing point and, when the
        document is indexed, regenerates the summary point so its content and
        vectors reflect the new name. Metadata-only; the source file is not
        needed. Best-effort: failures are logged, not raised.

        Args:
            document: The document with its updated filename.
        """
        await self._ensure_components()
        assert self.storage is not None  # set by _ensure_components
        assert self.embedder is not None
        document_id = document.id

        # filename payload on every point (no-op if the document is unindexed).
        try:
            await self.storage.update_payload(
                self.collection_name,
                filter_conditions=[
                    FieldCondition(key="document_id", match=MatchValue(value=str(document_id))),
                ],
                payload={"filename": document.filename},
            )
        except Exception as e:
            logger.warning(f"Failed to update filename payload for document {document_id}: {e}")

        await self._refresh_indexed_summary(document)
        await self._refresh_visual_sparse(document)

    @embedding_operation(write=True)
    async def update_paths_batch_in_index(self, old_prefix: str, new_prefix: str) -> int:
        """
        Batch update paths in vector index for directory moves.

        Args:
            old_prefix: Old path prefix to replace
            new_prefix: New path prefix

        Returns:
            Number of points updated
        """
        await self._ensure_components()

        try:
            # Scroll all points to find those with matching path prefix.
            # Client-side filtering is required because Qdrant's MatchValue
            # is exact-match only (not wildcard/prefix).
            assert self.storage is not None
            results = await self.storage.scroll_points(
                self.collection_name,
                payload_fields=["path"],
                limit=10000,
            )

            if not results:
                logger.debug("No points found in collection")
                return 0

            # Collect unique old paths strictly under the directory. The
            # boundary slash keeps a rename of ".../docs" from rewriting
            # points under a sibling like ".../docs2".
            old_dir = old_prefix.rstrip("/") + "/"
            new_dir = new_prefix.rstrip("/") + "/"
            old_paths: set[str] = set()
            for point_data in results:
                if isinstance(point_data, dict):
                    current_path = point_data.get("path", "")
                    if current_path.startswith(old_dir):
                        old_paths.add(current_path)

            if not old_paths:
                logger.debug(f"No points found with path prefix: {old_prefix}")
                return 0

            # Update each unique path with a single bulk update call
            updated_count = 0
            for old_path in old_paths:
                new_path = new_dir + old_path[len(old_dir) :]
                assert self.storage is not None
                await self.storage.update_payload(
                    self.collection_name,
                    filter_conditions=[
                        FieldCondition(key="path", match=MatchValue(value=old_path)),
                    ],
                    payload={"path": new_path},
                )
                updated_count += 1

            logger.info(
                f"Updated {updated_count} unique paths in index: {old_prefix} -> {new_prefix}"
            )
            return updated_count

        except Exception as e:
            logger.error(f"Failed to batch update paths in index: {e}")
            return 0

    async def close(self) -> None:
        """Close async resources."""
        if self.storage is not None:
            await self.storage.close()
        if self.embedder is not None:
            await self.embedder.close()
