"""Tests for document indexing and chunking."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from vector_core.embeddings.sparse import SparseVector

from mcp_docs.indexing.chunker import DocumentChunker, chunk_document

pytestmark = pytest.mark.usefixtures("embedding_generation")


class TestDocumentChunker:
    """Tests for DocumentChunker."""

    def test_single_chunk_small_document(self) -> None:
        """Small documents stay as single chunk."""
        chunker = DocumentChunker(max_chars=10000)
        text = "This is a small document."
        doc_id = uuid4()

        result = chunker.chunk(doc_id, text)

        assert result.strategy == "single"
        assert len(result.chunks) == 1
        assert result.chunks[0].content == text
        assert result.chunks[0].chunk_index == 0

    def test_empty_text_produces_no_chunks(self) -> None:
        """Empty or whitespace-only text yields no chunks, so no empty-content
        chunk is created or sent to the embedder."""
        chunker = DocumentChunker()
        assert chunker.chunk(uuid4(), "").chunks == []
        assert chunker.chunk(uuid4(), "   \n\t  ").chunks == []

    def test_chunk_by_sections(self) -> None:
        """Documents with H1 headers split at sections."""
        chunker = DocumentChunker(max_chars=100)  # Force split
        text = """# Introduction
This is the introduction section.

# Methods
This is the methods section.

# Results
This is the results section."""
        doc_id = uuid4()

        result = chunker.chunk(doc_id, text)

        # Should detect sections
        assert result.strategy == "sections"
        assert len(result.chunks) >= 1

    def test_chunk_by_paragraphs(self) -> None:
        """Documents without sections split at paragraphs."""
        chunker = DocumentChunker(max_chars=50, min_chars=10)
        text = """First paragraph of the document.

Second paragraph with more content.

Third paragraph with even more content."""
        doc_id = uuid4()

        result = chunker.chunk(doc_id, text)

        # Should use paragraph strategy
        assert result.strategy == "paragraphs"
        assert len(result.chunks) >= 1

    def test_chunk_includes_metadata(self) -> None:
        """Chunks include proper metadata."""
        chunker = DocumentChunker()
        text = "Short document."
        doc_id = uuid4()

        result = chunker.chunk(doc_id, text, page_count=5)

        chunk = result.chunks[0]
        assert chunk.document_id == doc_id
        assert chunk.chunk_index == 0
        assert chunk.char_start == 0
        assert chunk.char_end == len(text)
        assert chunk.page_start == 1
        assert chunk.page_end == 5

    def test_overlap_between_chunks(self) -> None:
        """Paragraph chunks have overlap for context."""
        chunker = DocumentChunker(max_chars=100, overlap_chars=20)
        text = """First paragraph with some content here.

Second paragraph with more content here for testing.

Third paragraph with additional content for verification."""
        doc_id = uuid4()

        result = chunker.chunk(doc_id, text)

        if len(result.chunks) > 1:
            # Check that later chunks might contain overlap content
            assert result.strategy == "paragraphs"


class TestChunkDocumentHelper:
    """Tests for chunk_document convenience function."""

    def test_chunk_document_returns_chunks(self) -> None:
        """chunk_document returns list of DocumentChunks."""
        text = "This is a test document."
        doc_id = uuid4()

        chunks = chunk_document(doc_id, text)

        assert isinstance(chunks, list)
        assert len(chunks) == 1
        assert chunks[0].document_id == doc_id
        assert chunks[0].content == text

    def test_chunk_document_with_page_count(self) -> None:
        """chunk_document passes page_count to chunks."""
        text = "This is a test document."
        doc_id = uuid4()

        chunks = chunk_document(doc_id, text, page_count=10)

        assert chunks[0].page_start == 1
        assert chunks[0].page_end == 10


class TestDocumentIndexerScrollPoints:
    """Regression tests for DocumentIndexer.

    CRIT-1: The indexer was calling nonexistent scroll() method instead of
    scroll_points() with wrong filter format. These tests verify the fix.
    """

    @pytest.mark.asyncio
    async def test_get_indexed_hashes_uses_scroll_points(self) -> None:
        """_get_indexed_hashes uses scroll_points with FieldCondition filter.

        Regression test for CRIT-1: Previously called scroll() which doesn't exist.
        """
        from unittest.mock import AsyncMock, MagicMock

        from mcp_docs.indexing.indexer import DocumentIndexer
        from mcp_docs.storage.database import DocumentStore

        # Create mock dependencies
        mock_store = MagicMock(spec=DocumentStore)
        mock_storage = MagicMock()
        mock_storage.scroll_points = AsyncMock(
            return_value=[
                {"doc_hash": "abc123"},
                {"doc_hash": "def456"},
            ]
        )

        # Create indexer with mocks
        indexer = DocumentIndexer(
            document_store=mock_store,
            storage=mock_storage,
            collection_name="test_collection",
        )

        # Call the method
        result = await indexer._get_indexed_hashes()

        # Verify scroll_points was called (not scroll)
        mock_storage.scroll_points.assert_called_once()
        call_args = mock_storage.scroll_points.call_args

        # Verify correct collection name
        assert call_args[0][0] == "test_collection"

        # Verify filter_conditions uses FieldCondition objects
        filter_conditions = call_args[1]["filter_conditions"]
        assert len(filter_conditions) == 2
        assert filter_conditions[1].key == "source_layout"
        assert filter_conditions[1].match.value == 2
        # The filter should be a FieldCondition for type="document"
        assert filter_conditions[0].key == "type"
        assert filter_conditions[0].match.value == "document"

        # Verify result
        assert result == {"abc123", "def456"}

    @pytest.mark.asyncio
    async def test_get_indexed_hashes_handles_empty_collection(self) -> None:
        """_get_indexed_hashes returns empty set for empty/missing collection."""
        from unittest.mock import AsyncMock, MagicMock

        from mcp_docs.indexing.indexer import DocumentIndexer
        from mcp_docs.storage.database import DocumentStore

        mock_store = MagicMock(spec=DocumentStore)
        mock_storage = MagicMock()
        mock_storage.scroll_points = AsyncMock(return_value=[])

        indexer = DocumentIndexer(
            document_store=mock_store,
            storage=mock_storage,
            collection_name="test_collection",
        )

        result = await indexer._get_indexed_hashes()

        assert result == set()

    @pytest.mark.asyncio
    async def test_get_indexed_hashes_handles_exception(self) -> None:
        """_get_indexed_hashes returns empty set on exception."""
        from unittest.mock import AsyncMock, MagicMock

        from mcp_docs.indexing.indexer import DocumentIndexer
        from mcp_docs.storage.database import DocumentStore

        mock_store = MagicMock(spec=DocumentStore)
        mock_storage = MagicMock()
        mock_storage.scroll_points = AsyncMock(side_effect=Exception("Collection not found"))

        indexer = DocumentIndexer(
            document_store=mock_store,
            storage=mock_storage,
            collection_name="test_collection",
        )

        result = await indexer._get_indexed_hashes()

        # Should return empty set instead of raising
        assert result == set()


class TestDocumentIndexerColdDelete:
    """delete_document_index must work on a not-yet-initialized indexer."""

    @pytest.mark.asyncio
    async def test_delete_document_index_initializes_cold_storage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cold indexer (storage=None) still purges points rather than
        silently orphaning them when delete_document_index runs."""
        from unittest.mock import AsyncMock, MagicMock
        from uuid import uuid4

        from mcp_docs.indexing import indexer as indexer_mod
        from mcp_docs.indexing.indexer import DocumentIndexer
        from mcp_docs.storage.database import DocumentStore

        fake_storage = MagicMock()
        fake_storage.scroll_points = AsyncMock(return_value=[])
        fake_storage.delete_by_filter = AsyncMock()
        monkeypatch.setattr(indexer_mod, "QdrantStorage", lambda *a, **k: fake_storage)
        monkeypatch.setattr(indexer_mod, "EmbeddingClient", MagicMock())
        monkeypatch.setattr(indexer_mod, "GlobalVocabulary", MagicMock())

        indexer = DocumentIndexer(
            document_store=MagicMock(spec=DocumentStore),
            collection_name="test_collection",
        )
        assert indexer.storage is None  # cold indexer

        doc_id = uuid4()
        await indexer.delete_document_index(doc_id)

        # Storage was initialized and the points were actually deleted.
        assert indexer.storage is fake_storage
        fake_storage.delete_by_filter.assert_awaited_once()
        assert fake_storage.delete_by_filter.call_args.kwargs.get("value") == str(doc_id)


class TestDocumentIndexerAtomicReindex:
    """Re-indexing must retain old points until replacements are ready."""

    @pytest.mark.asyncio
    async def test_embedding_failure_keeps_existing_points(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import AsyncMock, MagicMock

        from mcp_docs.indexing.indexer import DocumentIndexer
        from mcp_docs.models import ExtractionStatus
        from mcp_docs.storage.database import DocumentStore

        store = DocumentStore(db_path=tmp_path / "atomic.db")
        try:
            path = tmp_path / "document.txt"
            path.write_text("replacement content")
            doc = store.register(path)
            store.update(doc.id, extraction_status=ExtractionStatus.INDEXED)
            stored_points = {"summary-old", "chunk-old-0", "chunk-old-1"}

            fake_storage = MagicMock()
            fake_storage.scroll_points = AsyncMock(return_value=[])
            fake_storage.delete_by_filter = AsyncMock(
                side_effect=lambda *a, **k: stored_points.clear()
            )
            fake_storage.upsert_batch = AsyncMock()
            fake_embedder = MagicMock()
            fake_embedder.embed_batch = AsyncMock(side_effect=RuntimeError("embedding unavailable"))
            fake_vocab = MagicMock()
            fake_vocab.get_codebase_doc_count.return_value = 1
            indexer = DocumentIndexer(
                document_store=store,
                storage=fake_storage,
                embedder=fake_embedder,
                global_vocab=fake_vocab,
                collection_name="test",
            )
            monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())

            monkeypatch.setattr(
                indexer,
                "_fragment_point",
                AsyncMock(side_effect=RuntimeError("embedding unavailable")),
            )
            with pytest.raises(RuntimeError, match="embedding unavailable"):
                await indexer.index_document(doc.id, "replacement content")

            assert stored_points == {"summary-old", "chunk-old-0", "chunk-old-1"}
            assert store.read(doc.id).extraction_status == ExtractionStatus.INDEXED
            fake_storage.delete_by_filter.assert_not_awaited()
            fake_storage.upsert_batch.assert_not_awaited()
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_reindex_replaces_points_and_removes_orphaned_chunks(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import AsyncMock, MagicMock

        from mcp_docs.indexing.indexer import DocumentIndexer
        from mcp_docs.models import ExtractionStatus
        from mcp_docs.storage.database import DocumentStore

        store = DocumentStore(db_path=tmp_path / "shrink.db")
        try:
            path = tmp_path / "document.txt"
            path.write_text("shorter replacement")
            doc = store.register(path)
            store.update(doc.id, extraction_status=ExtractionStatus.EXTRACTED)
            stored_points = {"summary-old", "chunk-old-0", "chunk-old-1", "chunk-old-2"}
            replacement_points = [
                SimpleNamespace(
                    id=name,
                    payload={"document_id": str(doc.id), "type": point_type, "content": "text"},
                    vector={},
                )
                for name, point_type in (("summary-new", "document"), ("chunk-new-0", "doc_chunk"))
            ]
            call_order: list[str] = []

            async def create_points(*_args, **_kwargs) -> list[SimpleNamespace]:
                call_order.append("create")
                return replacement_points

            async def delete_points(_collection, *, points_selector, **_kwargs) -> None:
                call_order.append("delete")
                stored_points.difference_update(points_selector.points)

            async def upsert_points(_storage, _collection, points) -> None:
                call_order.append("upsert")
                stored_points.update(point.id for point in points)

            fake_storage = MagicMock()
            fake_storage.scroll_points = AsyncMock(return_value=[])
            client = AsyncMock()
            client.scroll.side_effect = lambda *args, **kwargs: (
                [SimpleNamespace(id=point_id) for point_id in stored_points],
                None,
            )
            client.delete.side_effect = delete_points
            fake_storage.get_client = AsyncMock(return_value=client)
            fake_storage.update_payload = AsyncMock()
            monkeypatch.setattr("mcp_docs.indexing.indexer.upsert_fragment_group", upsert_points)
            fake_vocab = MagicMock()
            fake_vocab.vectorize_document.return_value = SparseVector(indices=[1], values=[1.0])
            indexer = DocumentIndexer(
                document_store=store,
                storage=fake_storage,
                embedder=MagicMock(),
                global_vocab=fake_vocab,
                collection_name="test",
            )
            monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
            monkeypatch.setattr(indexer, "_build_points", create_points)

            assert await indexer.index_document(doc.id, "shorter replacement") == 2

            assert call_order == ["create", "upsert", "delete", "upsert"]
            assert stored_points == {point.id for point in replacement_points}
            assert all(point.vector["sparse"].indices == [1] for point in replacement_points)
            assert store.read(doc.id).extraction_status == ExtractionStatus.INDEXED
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_empty_point_construction_fails_without_deleting(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import AsyncMock, MagicMock

        from mcp_docs.indexing.indexer import DocumentIndexer
        from mcp_docs.storage.database import DocumentStore

        store = DocumentStore(db_path=tmp_path / "empty-points.db")
        try:
            path = tmp_path / "document.txt"
            path.write_text("content")
            doc = store.register(path)
            fake_storage = MagicMock()
            fake_storage.scroll_points = AsyncMock(return_value=[])
            fake_storage.delete_by_filter = AsyncMock()
            fake_storage.upsert_batch = AsyncMock()
            fake_vocab = MagicMock()
            fake_vocab.get_codebase_doc_count.return_value = 1
            indexer = DocumentIndexer(
                document_store=store,
                storage=fake_storage,
                embedder=MagicMock(),
                global_vocab=fake_vocab,
                collection_name="test",
            )
            monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
            monkeypatch.setattr(indexer, "_build_points", AsyncMock(return_value=[]))

            with pytest.raises(RuntimeError, match="produced no points"):
                await indexer.index_document(doc.id, "content")

            fake_storage.delete_by_filter.assert_not_awaited()
            fake_storage.upsert_batch.assert_not_awaited()
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_prune_failure_occurs_after_replacements_written(self, monkeypatch) -> None:
        """A failed stale-ID prune cannot prevent replacements from being written."""
        from unittest.mock import AsyncMock, MagicMock

        from mcp_docs.indexing.indexer import DocumentIndexer
        from mcp_docs.storage.database import DocumentStore

        fake_storage = MagicMock()
        fake_storage.scroll_points = AsyncMock(return_value=[])
        fake_storage.delete_by_filter = AsyncMock()
        client = AsyncMock()
        client.scroll.return_value = ([SimpleNamespace(id="stale")], None)
        client.delete.side_effect = RuntimeError("delete unavailable")
        fake_storage.get_client = AsyncMock(return_value=client)
        fake_storage.update_payload = AsyncMock()
        upsert = AsyncMock()
        monkeypatch.setattr("mcp_docs.indexing.indexer.upsert_fragment_group", upsert)
        indexer = DocumentIndexer(
            document_store=MagicMock(spec=DocumentStore),
            storage=fake_storage,
            embedder=MagicMock(),
            global_vocab=MagicMock(),
            collection_name="test",
        )

        doc_id = uuid4()
        point = SimpleNamespace(
            id="replacement", payload={"document_id": str(doc_id), "type": "doc_chunk"}
        )
        with pytest.raises(RuntimeError, match="delete unavailable"):
            await indexer._replace_document_points(doc_id, [point])
        upsert.assert_awaited_once_with(fake_storage, "test", [point])
        fake_storage.delete_by_filter.assert_not_awaited()


class TestDocumentIndexerTagSync:
    """update_document_tags_in_index must refresh the tags filter payload on
    every point and, for an indexed document, rebuild the summary point (which
    embeds the tags in its searchable content)."""

    @pytest.mark.asyncio
    async def test_indexed_document_updates_payload_and_rebuilds_summary(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import AsyncMock, MagicMock

        from mcp_docs.indexing.indexer import DocumentIndexer
        from mcp_docs.models import ExtractionStatus
        from mcp_docs.storage.database import DocumentStore

        store = DocumentStore(db_path=tmp_path / "tagidx.db")
        try:
            f = tmp_path / "d.txt"
            f.write_text("body")
            doc = store.register(f)
            store.update(doc.id, extraction_status=ExtractionStatus.INDEXED)
            doc = store.update_tags(doc.id, ["alpha", "beta"])

            fake_storage = MagicMock()
            fake_storage.scroll_points = AsyncMock(return_value=[{"source_layout": 2}])
            fake_storage.update_payload = AsyncMock()
            fake_storage.upsert_batch = AsyncMock()
            fake_embedder = MagicMock()
            fake_embedder.embed_batch = AsyncMock(return_value=[[0.1, 0.2, 0.3]])

            indexer = DocumentIndexer(
                document_store=store,
                storage=fake_storage,
                embedder=fake_embedder,
                global_vocab=MagicMock(),
                collection_name="test_collection",
            )
            points = [SimpleNamespace(payload={"content": "summary"}, vector={})]
            monkeypatch.setattr(indexer, "_create_point", MagicMock())
            monkeypatch.setattr(indexer, "_fragment_point", AsyncMock(return_value=points))
            sparse = SparseVector(indices=[1], values=[1.0])
            indexer.global_vocab.vectorize_document.return_value = sparse
            upsert = AsyncMock()
            monkeypatch.setattr("mcp_docs.indexing.indexer.upsert_fragment_group", upsert)

            await indexer.update_document_tags_in_index(doc)

            # Tag filter payload updated on all of the document's points.
            fake_storage.update_payload.assert_awaited_once()
            assert fake_storage.update_payload.call_args.kwargs["payload"] == {
                "tags": ["alpha", "beta"]
            }
            # Summary point rebuilt with the new tags in its embedded content.
            summary_text = indexer._create_point.call_args.kwargs["content"]
            assert "alpha" in summary_text and "beta" in summary_text
            upsert.assert_awaited_once_with(fake_storage, "test_collection", points)
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_unindexed_document_only_updates_payload(self, tmp_path) -> None:
        from unittest.mock import AsyncMock, MagicMock

        from mcp_docs.indexing.indexer import DocumentIndexer
        from mcp_docs.storage.database import DocumentStore

        store = DocumentStore(db_path=tmp_path / "tagidx.db")
        try:
            f = tmp_path / "d.txt"
            f.write_text("body")
            doc = store.register(f)  # QUEUED, not indexed
            doc = store.update_tags(doc.id, ["x"])

            fake_storage = MagicMock()
            fake_storage.scroll_points = AsyncMock(return_value=[])
            fake_storage.update_payload = AsyncMock()
            fake_storage.upsert_batch = AsyncMock()
            fake_embedder = MagicMock()
            fake_embedder.embed_batch = AsyncMock()

            indexer = DocumentIndexer(
                document_store=store,
                storage=fake_storage,
                embedder=fake_embedder,
                global_vocab=MagicMock(),
                collection_name="test_collection",
            )

            await indexer.update_document_tags_in_index(doc)

            fake_storage.update_payload.assert_awaited_once()
            # Not indexed: no summary rebuild.
            fake_embedder.embed_batch.assert_not_awaited()
            fake_storage.upsert_batch.assert_not_awaited()
        finally:
            store.close()


class TestIndexAllCompleteCorpus:
    """index_all must index every matching document, not just the 50 most
    recent. Regression for the silent 50-document cap: index_all enumerated via
    the 50-capped query() instead of the unbounded iter_all().

    Both modes enumerate EXTRACTED and INDEXED sources so layout upgrades can
    repair old representations; incremental runs skip matching current hashes."""

    @staticmethod
    def _absent_docs(n: int) -> list:
        from unittest.mock import MagicMock

        # Documents whose files are absent: each gives an error and never needs
        # a real embedder or Qdrant. The error count therefore equals how many
        # documents were enumerated.
        return [
            MagicMock(
                path=f"/nonexistent/iter_doc_{i}.txt",
                filename=f"iter_doc_{i}.txt",
            )
            for i in range(n)
        ]

    @pytest.mark.asyncio
    async def test_index_all_enumerates_extracted_corpus_incremental(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An incremental run enumerates EXTRACTED documents via iter_all();
        the capped query() is not used."""
        from unittest.mock import AsyncMock, MagicMock

        from mcp_docs.indexing.indexer import DocumentIndexer
        from mcp_docs.models import ExtractionStatus
        from mcp_docs.storage.database import DocumentStore

        n = 60
        docs = self._absent_docs(n)

        mock_store = MagicMock(spec=DocumentStore)
        mock_store.iter_all.return_value = iter(docs)
        # The capped path would have yielded only the first 50.
        mock_store.query.return_value = list(docs[:50])
        mock_store.count.return_value = n
        mock_store.is_being_processed.return_value = False

        indexer = DocumentIndexer(document_store=mock_store, collection_name="test_collection")
        monkeypatch.setattr(indexer, "_ensure_components", AsyncMock())
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
        # No already-indexed hashes, so every enumerated doc survives the
        # incremental filter.
        monkeypatch.setattr(indexer, "_get_indexed_hashes", AsyncMock(return_value=set()))

        result = await indexer.index_all(force=False)

        mock_store.iter_all.assert_called_once_with(
            extraction_status={ExtractionStatus.EXTRACTED, ExtractionStatus.INDEXED}
        )
        mock_store.query.assert_not_called()
        # One "file not found" error per enumerated document: all 60, not 50.
        assert len(result["errors"]) == n

    @pytest.mark.asyncio
    async def test_index_all_enumerates_entire_corpus_force(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A force run widens the selection to {EXTRACTED, INDEXED} so an
        already-indexed corpus is enumerated for rebuild (not silently empty)."""
        from unittest.mock import AsyncMock, MagicMock

        from mcp_docs.indexing.indexer import DocumentIndexer
        from mcp_docs.models import ExtractionStatus
        from mcp_docs.storage.database import DocumentStore

        n = 60
        docs = self._absent_docs(n)

        mock_store = MagicMock(spec=DocumentStore)
        mock_store.iter_all.return_value = iter(docs)
        mock_store.query.return_value = list(docs[:50])
        mock_store.count.return_value = n
        mock_store.is_being_processed.return_value = False

        indexer = DocumentIndexer(document_store=mock_store, collection_name="test_collection")
        monkeypatch.setattr(indexer, "_ensure_components", AsyncMock())
        monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
        monkeypatch.setattr(indexer, "_recount_vocabulary", AsyncMock())

        result = await indexer.index_all(force=True)

        mock_store.iter_all.assert_called_once_with(
            extraction_status={ExtractionStatus.EXTRACTED, ExtractionStatus.INDEXED}
        )
        mock_store.query.assert_not_called()
        # One "file not found" error per enumerated document: all 60, not 50.
        assert len(result["errors"]) == n


class TestIndexAllForceRebuild:
    """index_all(force=True) must rebuild the entire corpus even when every
    document is already in the INDEXED state (the production steady state).

    Regression: iter_all filtered strictly on EXTRACTED, so on a healthy
    all-INDEXED corpus the work set was empty and force=True silently no-opped
    (returned indexed:0/total:0 without touching Qdrant), defeating the
    documented bulk-repair path."""

    @staticmethod
    def _register(store, path, status):
        doc = store.register(path)
        store.update(doc.id, extraction_status=status)
        return doc

    @pytest.mark.asyncio
    async def test_force_rebuilds_all_indexed_corpus(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every INDEXED document is enumerated, constructed and replaced."""
        from unittest.mock import AsyncMock, MagicMock

        from mcp_docs.indexing.indexer import DocumentIndexer
        from mcp_docs.models import ExtractionStatus
        from mcp_docs.storage.database import DocumentStore

        n = 3
        store = DocumentStore(db_path=tmp_path / "force.db")
        try:
            for i in range(n):
                f = tmp_path / f"doc_{i}.txt"
                f.write_text(f"content {i}")
                self._register(store, f, ExtractionStatus.INDEXED)

            # Record construction/delete/upsert ordering for each document.
            call_order: list[str] = []

            async def record_create(_doc, _summary, _chunks):
                call_order.append("create")
                return ["POINT"]

            async def record_replace(_doc_id, _points) -> None:
                call_order.append("replace")

            fake_storage = MagicMock()
            fake_storage.scroll_points = AsyncMock(return_value=[])
            fake_vocab = MagicMock()
            fake_vocab.get_codebase_doc_count.return_value = 1
            fake_vocab.tokenize.return_value = ["tok"]

            indexer = DocumentIndexer(
                document_store=store,
                storage=fake_storage,
                embedder=MagicMock(),
                global_vocab=fake_vocab,
                collection_name="test",
            )
            monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
            monkeypatch.setattr(indexer, "_recount_vocabulary", AsyncMock())
            monkeypatch.setattr(indexer, "_publish_document", AsyncMock(side_effect=record_replace))
            monkeypatch.setattr(indexer, "_build_points", AsyncMock(side_effect=record_create))

            result = await indexer.index_all(force=True)

            assert result["indexed"] == n
            assert result["total"] == n
            assert call_order == ["create", "replace"] * n
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_construction_failure_keeps_existing_points(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A bulk re-index failure leaves the document's old points intact."""
        from unittest.mock import AsyncMock, MagicMock

        from mcp_docs.indexing.indexer import DocumentIndexer
        from mcp_docs.models import ExtractionStatus
        from mcp_docs.storage.database import DocumentStore

        store = DocumentStore(db_path=tmp_path / "force-failure.db")
        try:
            path = tmp_path / "document.txt"
            path.write_text("replacement content")
            self._register(store, path, ExtractionStatus.INDEXED)
            stored_points = {"summary-old", "chunk-old-0"}

            fake_storage = MagicMock()
            fake_storage.scroll_points = AsyncMock(return_value=[])
            fake_storage.delete_by_filter = AsyncMock(
                side_effect=lambda *a, **k: stored_points.clear()
            )
            fake_storage.upsert_batch = AsyncMock()
            fake_vocab = MagicMock()
            fake_vocab.get_codebase_doc_count.return_value = 1
            fake_vocab.tokenize.return_value = ["tok"]
            indexer = DocumentIndexer(
                document_store=store,
                storage=fake_storage,
                embedder=MagicMock(),
                global_vocab=fake_vocab,
                collection_name="test",
            )
            monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
            monkeypatch.setattr(
                indexer,
                "_build_points",
                AsyncMock(side_effect=RuntimeError("embedding unavailable")),
            )

            result = await indexer.index_all(force=True)

            assert result["indexed"] == 0
            assert result["errors"] == ["document.txt: indexing failed - embedding unavailable"]
            assert stored_points == {"summary-old", "chunk-old-0"}
            fake_storage.delete_by_filter.assert_not_awaited()
            fake_storage.upsert_batch.assert_not_awaited()
        finally:
            store.close()

    @pytest.mark.asyncio
    async def test_incremental_skips_indexed_and_does_not_reextract(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Current-layout indexed documents are skipped before source extraction."""
        from unittest.mock import AsyncMock, MagicMock

        import mcp_docs.indexing.indexer as indexer_mod
        from mcp_docs.indexing.indexer import DocumentIndexer
        from mcp_docs.models import ExtractionStatus
        from mcp_docs.storage.database import DocumentStore

        store = DocumentStore(db_path=tmp_path / "incremental.db")
        try:
            extracted_doc_paths: set[str] = set()
            for i in range(2):
                f = tmp_path / f"extracted_{i}.txt"
                f.write_text(f"extracted {i}")
                doc = self._register(store, f, ExtractionStatus.EXTRACTED)
                extracted_doc_paths.add(doc.path)

            indexed_doc_paths: set[str] = set()
            for i in range(2):
                f = tmp_path / f"indexed_{i}.txt"
                f.write_text(f"indexed {i}")
                doc = self._register(store, f, ExtractionStatus.INDEXED)
                indexed_doc_paths.add(doc.path)

            # Spy on extraction to prove which documents are re-extracted.
            real_extract = indexer_mod.extract_content
            seen_paths: list[str] = []

            def spy_extract(path, doc_type):
                seen_paths.append(str(path))
                return real_extract(path, doc_type)

            monkeypatch.setattr(indexer_mod, "extract_content", spy_extract)

            fake_storage = MagicMock()
            fake_storage.scroll_points = AsyncMock(return_value=[])
            fake_storage.upsert_batch = AsyncMock()
            fake_vocab = MagicMock()
            fake_vocab.get_codebase_doc_count.return_value = 1
            fake_vocab.tokenize.return_value = ["tok"]

            indexer = DocumentIndexer(
                document_store=store,
                storage=fake_storage,
                embedder=MagicMock(),
                global_vocab=fake_vocab,
                collection_name="test",
            )
            monkeypatch.setattr(indexer, "ensure_collection", AsyncMock())
            monkeypatch.setattr(indexer, "_publish_document", AsyncMock())
            monkeypatch.setattr(indexer, "_build_points", AsyncMock(return_value=["POINT"]))
            current_hashes = {
                indexer._doc_hash(doc) for doc in store.iter_all() if doc.path in indexed_doc_paths
            }
            monkeypatch.setattr(
                indexer, "_get_indexed_hashes", AsyncMock(return_value=current_hashes)
            )

            result = await indexer.index_all(force=False)

            assert result["indexed"] == 2  # only the EXTRACTED documents
            # The INDEXED documents were never re-extracted.
            assert set(seen_paths) == extracted_doc_paths
        finally:
            store.close()


class TestDocumentIndexerEmptyContent:
    """A document whose extracted text is empty must not embed an empty string
    or store an empty-content chunk point; only the filename-based summary
    point is indexed."""

    @pytest.mark.asyncio
    async def test_empty_content_indexes_summary_only(self, tmp_path, monkeypatch) -> None:
        from unittest.mock import AsyncMock, MagicMock

        from mcp_docs.indexing.indexer import DocumentIndexer
        from mcp_docs.storage.database import DocumentStore

        store = DocumentStore(db_path=tmp_path / "empty.db")
        try:
            f = tmp_path / "blank.txt"
            f.write_text("")
            doc = store.register(f)

            fake_storage = MagicMock()
            fake_storage.scroll_points = AsyncMock(return_value=[])
            fake_embedder = MagicMock()
            fake_embedder.embed_batch = AsyncMock(
                side_effect=lambda texts: [[0.1, 0.2, 0.3] for _ in texts]
            )
            indexer = DocumentIndexer(
                document_store=store,
                storage=fake_storage,
                embedder=fake_embedder,
                global_vocab=MagicMock(),
                collection_name="test",
            )
            monkeypatch.setattr(indexer, "_create_point", MagicMock(return_value="POINT"))
            monkeypatch.setattr(indexer, "_fragment_point", AsyncMock(return_value=["POINT"]))

            summary, chunks = indexer._split_document(doc, "")
            points = await indexer._build_points(doc, summary, chunks)

            texts = [call.kwargs["content"] for call in indexer._create_point.call_args_list]
            assert all(t.strip() for t in texts), texts  # no empty string embedded
            assert len(points) == 1  # summary point only, no empty chunk point
        finally:
            store.close()
