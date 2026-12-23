"""Tests for search engine functionality."""

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from mcp_docs.search.engine import DocumentSearchEngine, SearchResult

pytestmark = pytest.mark.usefixtures("embedding_generation")


class TestSearchResult:
    """Tests for SearchResult dataclass."""

    def test_to_dict_full(self) -> None:
        """SearchResult.to_dict includes all fields."""
        result = SearchResult(
            document_id=uuid4(),
            score=0.95,
            content="Test content",
            point_type="document",
            filename="test.pdf",
            path="/docs/test.pdf",
            title="Test Document",
            doc_type="pdf",
            tags=["tag1", "tag2"],
            chunk_index=0,
            section_title="Introduction",
        )

        d = result.to_dict()

        assert "document_id" in d
        assert d["score"] == 0.95
        assert d["content"] == "Test content"
        assert d["point_type"] == "document"
        assert d["filename"] == "test.pdf"
        assert d["path"] == "/docs/test.pdf"
        assert d["title"] == "Test Document"
        assert d["doc_type"] == "pdf"
        assert d["tags"] == ["tag1", "tag2"]
        assert d["chunk_index"] == 0
        assert d["section_title"] == "Introduction"

    def test_to_dict_optional_fields(self) -> None:
        """SearchResult.to_dict excludes None optional fields."""
        result = SearchResult(
            document_id=uuid4(),
            score=0.8,
            content="Content",
            point_type="document",
            filename="doc.txt",
            path="/doc.txt",
            title=None,
            doc_type="text",
            tags=[],
            chunk_index=None,
            section_title=None,
        )

        d = result.to_dict()

        assert "chunk_index" not in d
        assert "section_title" not in d
        assert d["title"] is None


class TestDocumentSearchEngineInit:
    """Tests for DocumentSearchEngine initialization."""

    def test_init_defaults(self) -> None:
        """Engine initializes with all None defaults."""
        engine = DocumentSearchEngine()

        assert engine.storage is None
        assert engine.embedder is None
        assert engine._global_vocab is None
        assert engine._collection_name is None
        assert engine._searcher is None

    def test_init_with_collection_name(self) -> None:
        """Engine accepts explicit collection name."""
        engine = DocumentSearchEngine(collection_name="test_collection")

        assert engine.collection_name == "test_collection"

    def test_global_vocab_property_raises_before_init(self) -> None:
        """Accessing global_vocab before init raises RuntimeError."""
        engine = DocumentSearchEngine()

        with pytest.raises(RuntimeError, match="GlobalVocabulary not initialized"):
            _ = engine.global_vocab


class TestDocumentSearchEngineSearch:
    """Tests for DocumentSearchEngine.search method."""

    @pytest.mark.asyncio
    async def test_search_builds_filter_conditions(self) -> None:
        """Search builds correct filter conditions from parameters."""
        engine = DocumentSearchEngine(collection_name="test")

        # Mock all dependencies
        mock_storage = AsyncMock()
        mock_embedder = AsyncMock()
        mock_embedder.embed_single_cached.return_value = [0.1] * 1024

        mock_vocab = MagicMock()
        mock_vocab.vectorize_query.return_value = MagicMock(indices=[1], values=[0.5])

        mock_searcher = AsyncMock()
        mock_searcher.search.return_value = []

        engine.storage = mock_storage
        engine.embedder = mock_embedder
        engine._global_vocab = mock_vocab
        engine._searcher = mock_searcher

        # Call search with filters
        await engine.search(
            query="test query",
            doc_type="pdf",
            tags=["tag1"],
            include_chunks=False,
        )

        # Verify searcher was called
        mock_searcher.search.assert_called_once()
        call_kwargs = mock_searcher.search.call_args.kwargs

        # Check filter conditions
        conditions = call_kwargs.get("filter_conditions", [])
        assert len(conditions) == 4  # text types, visual exclusion, doc_type, tag

    @pytest.mark.asyncio
    async def test_search_uses_vectorize_query(self) -> None:
        """Search uses vectorize_query not vectorize_document for queries."""
        engine = DocumentSearchEngine(collection_name="test")

        mock_storage = AsyncMock()
        mock_embedder = AsyncMock()
        mock_embedder.embed_single_cached.return_value = [0.1] * 1024

        mock_vocab = MagicMock()
        mock_vocab.vectorize_query.return_value = MagicMock(indices=[1], values=[0.5])
        mock_vocab.vectorize_document.return_value = MagicMock(indices=[2], values=[0.3])

        mock_searcher = AsyncMock()
        mock_searcher.search.return_value = []

        engine.storage = mock_storage
        engine.embedder = mock_embedder
        engine._global_vocab = mock_vocab
        engine._searcher = mock_searcher

        await engine.search(query="test query")

        # Should use vectorize_query, not vectorize_document
        mock_vocab.vectorize_query.assert_called_once_with("test query")
        mock_vocab.vectorize_document.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_converts_results(self) -> None:
        """Search correctly converts HybridSearcher results."""
        engine = DocumentSearchEngine(collection_name="test")

        mock_storage = AsyncMock()
        mock_embedder = AsyncMock()
        mock_embedder.embed_single_cached.return_value = [0.1] * 1024

        mock_vocab = MagicMock()
        mock_vocab.vectorize_query.return_value = MagicMock(indices=[1], values=[0.5])

        # Create mock result
        doc_id = uuid4()
        mock_result = MagicMock()
        mock_result.score = 0.85
        mock_result.payload = {
            "document_id": str(doc_id),
            "content": "Test content",
            "type": "document",
            "filename": "test.pdf",
            "path": "/test.pdf",
            "title": "Test",
            "doc_type": "pdf",
            "tags": ["test"],
        }

        mock_searcher = AsyncMock()
        mock_searcher.search.return_value = [mock_result]

        engine.storage = mock_storage
        engine.embedder = mock_embedder
        engine._global_vocab = mock_vocab
        engine._searcher = mock_searcher

        results = await engine.search(query="test")

        assert len(results) == 1
        assert results[0].document_id == doc_id
        assert results[0].score == 0.85
        assert results[0].content == "Test content"

    @pytest.mark.asyncio
    async def test_search_skips_invalid_document_ids(self) -> None:
        """Search skips results with invalid document IDs."""
        engine = DocumentSearchEngine(collection_name="test")

        mock_storage = AsyncMock()
        mock_embedder = AsyncMock()
        mock_embedder.embed_single_cached.return_value = [0.1] * 1024

        mock_vocab = MagicMock()
        mock_vocab.vectorize_query.return_value = MagicMock(indices=[1], values=[0.5])

        # Create mock result with invalid document_id
        mock_result = MagicMock()
        mock_result.score = 0.85
        mock_result.payload = {
            "document_id": "not-a-valid-uuid",
            "content": "Test",
            "type": "document",
        }

        mock_searcher = AsyncMock()
        mock_searcher.search.return_value = [mock_result]

        engine.storage = mock_storage
        engine.embedder = mock_embedder
        engine._global_vocab = mock_vocab
        engine._searcher = mock_searcher

        results = await engine.search(query="test")

        # Invalid UUID should be skipped
        assert len(results) == 0


class TestDocumentSearchEngineGetChunks:
    """Tests for get_document_chunks method."""

    @pytest.mark.asyncio
    async def test_get_chunks_sorts_by_index(self) -> None:
        """Chunks are returned sorted by chunk_index."""
        engine = DocumentSearchEngine(collection_name="test")

        mock_storage = AsyncMock()
        doc_id = uuid4()

        # Return chunks out of order
        mock_storage.scroll_points.return_value = [
            {
                "document_id": str(doc_id),
                "chunk_index": 2,
                "type": "doc_chunk",
                "content": "C",
                "filename": "f",
                "path": "p",
                "doc_type": "t",
                "tags": [],
            },
            {
                "document_id": str(doc_id),
                "chunk_index": 0,
                "type": "doc_chunk",
                "content": "A",
                "filename": "f",
                "path": "p",
                "doc_type": "t",
                "tags": [],
            },
            {
                "document_id": str(doc_id),
                "chunk_index": 1,
                "type": "doc_chunk",
                "content": "B",
                "filename": "f",
                "path": "p",
                "doc_type": "t",
                "tags": [],
            },
        ]

        engine.storage = mock_storage
        engine.embedder = AsyncMock()
        engine._global_vocab = MagicMock()

        chunks = await engine.get_document_chunks(doc_id)

        assert len(chunks) == 3
        assert chunks[0].chunk_index == 0
        assert chunks[1].chunk_index == 1
        assert chunks[2].chunk_index == 2
        assert chunks[0].content == "A"
        assert chunks[1].content == "B"
        assert chunks[2].content == "C"


class TestTagFilterNormalization:
    """Tag filters must be normalized like stored tags (lowercase+strip)."""

    def test_mixed_case_and_whitespace_normalized(self):
        from mcp_docs.search.engine import _normalize_tag_filters

        assert _normalize_tag_filters(["Finance", "  Tax  ", "ok"]) == [
            "finance",
            "tax",
            "ok",
        ]

    def test_blank_entries_dropped(self):
        from mcp_docs.search.engine import _normalize_tag_filters

        assert _normalize_tag_filters(["", "   ", "real"]) == ["real"]


class TestDocumentSearchEngineFindSimilar:
    """find_similar must distinguish a source document that is absent from the
    index (raise DocumentNotFoundError) from one that is indexed but simply has
    no similar neighbors (return an empty list)."""

    @pytest.mark.asyncio
    async def test_raises_when_source_not_indexed(self) -> None:
        from mcp_docs.models import DocumentNotFoundError

        engine = DocumentSearchEngine(collection_name="test")
        mock_storage = AsyncMock()
        mock_storage.scroll_points.return_value = []  # summary point not in index
        mock_storage.get_client.return_value.scroll.return_value = ([], None)
        engine.storage = mock_storage

        with pytest.raises(DocumentNotFoundError):
            await engine.find_similar(document_id=uuid4())

    @pytest.mark.asyncio
    async def test_returns_empty_when_no_neighbors(self) -> None:
        """An indexed document with no other similar documents returns []."""
        doc_id = uuid4()
        engine = DocumentSearchEngine(collection_name="test")

        mock_storage = AsyncMock()
        # source summary point exists
        mock_storage.scroll_points.return_value = [MagicMock()]
        # the dense-vector lookup returns the source point with a usable vector
        source_point = MagicMock()
        source_point.vector = {"dense": [0.1, 0.2, 0.3]}
        mock_client = AsyncMock()
        mock_client.scroll.return_value = ([source_point], None)
        mock_client.query_points_groups.return_value.groups = []
        mock_storage.get_client.return_value = mock_client
        # Self-exclusion happens in the grouped query, before its result limit.
        engine.storage = mock_storage

        results = await engine.find_similar(document_id=doc_id, exclude_same_document=True)
        assert results == []
        assert mock_client.query_points_groups.await_args.kwargs["query_filter"].must_not[
            0
        ].match.value == str(doc_id)


class TestFindSimilarDocumentsTool:
    """search_documents(similar_to=...) must return an empty list for an indexed document
    with no neighbors, and only return NOT_FOUND when the document is genuinely
    absent from the index."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("query", "text"),
            ("image_path", "photo.png"),
            ("doc_type", "pdf"),
            ("tags", ["a"]),
            ("modality", "all"),
        ],
    )
    async def test_rejects_conflicting_arguments(self, name, value) -> None:
        from mcp_docs.tools.search import search_documents

        engine = AsyncMock()
        with patch("mcp_docs.tools.search.get_search_engine", new=engine):
            result = await search_documents(similar_to=str(uuid4()), **{name: value})
        assert result["error_code"] == "validation_failed"
        assert name in result["message"]
        engine.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_no_neighbors_returns_empty_list(self) -> None:
        from mcp_docs.tools.search import search_documents

        engine = AsyncMock()
        engine.find_similar.return_value = []
        with patch("mcp_docs.tools.search.get_search_engine", new=AsyncMock(return_value=engine)):
            result = await search_documents(similar_to=str(uuid4()))
        assert result == []

    @pytest.mark.asyncio
    async def test_not_indexed_returns_not_found(self) -> None:
        from vector_core.errors import ErrorCode

        from mcp_docs.models import DocumentNotFoundError
        from mcp_docs.tools.search import search_documents

        engine = AsyncMock()
        engine.find_similar.side_effect = DocumentNotFoundError("nope")
        with patch("mcp_docs.tools.search.get_search_engine", new=AsyncMock(return_value=engine)):
            result = await search_documents(similar_to=str(uuid4()))
        assert isinstance(result, dict)
        assert result["error_code"] == ErrorCode.NOT_FOUND.value

    @pytest.mark.asyncio
    async def test_returns_neighbor_dicts(self) -> None:
        from mcp_docs.tools.search import search_documents

        neighbor = SearchResult(
            document_id=uuid4(),
            score=0.9,
            content="c",
            point_type="document",
            filename="n.txt",
            path="/n.txt",
            title=None,
            doc_type="txt",
            tags=[],
        )
        engine = AsyncMock()
        engine.find_similar.return_value = [neighbor]
        with patch("mcp_docs.tools.search.get_search_engine", new=AsyncMock(return_value=engine)):
            result = await search_documents(similar_to=str(uuid4()))
        assert isinstance(result, list)
        assert result[0]["filename"] == "n.txt"


class TestKeywordSearchPagination:
    """keyword_search matches points (one summary point plus one per chunk per
    document), so a single over-fetched scroll page can be filled by a few
    content-heavy documents before `limit` DISTINCT documents are collected. It
    must paginate through the scroll offset, not silently drop matching docs."""

    @staticmethod
    def _pt(doc: str):
        from unittest.mock import MagicMock

        m = MagicMock()
        m.payload = {
            "document_id": doc,
            "filename": f"{doc}.txt",
            "path": f"/{doc}.txt",
            "doc_type": "txt",
            "title": None,
            "tags": [],
        }
        return m

    @pytest.mark.asyncio
    async def test_paginates_past_content_heavy_documents(self) -> None:
        from mcp_docs.tools.search import keyword_search

        # Page 1 (the over-fetch) is consumed by two content-heavy docs whose
        # chunks all match; the distinct docs C, D, E only appear on page 2.
        page1 = [self._pt(d) for d in ["A", "A", "B", "A", "B", "A"]]
        page2 = [self._pt(d) for d in ["C", "D", "E"]]

        mock_client = AsyncMock()
        mock_client.scroll.side_effect = [(page1, "offset1"), (page2, None)]
        engine = AsyncMock()
        engine.storage.get_client.return_value = mock_client
        engine.collection_operation = MagicMock(return_value=AsyncMock())

        with patch(
            "mcp_docs.tools.search.get_search_engine",
            new=AsyncMock(return_value=engine),
        ):
            result = await keyword_search(keyword="invoice", limit=3)

        assert isinstance(result, list)
        # Must collect 3 distinct docs across both pages, not stop at [A, B].
        assert [r["document_id"] for r in result] == ["A", "B", "C"]
        # Only metadata fields are fetched, never the large chunk `content`.
        with_payload = mock_client.scroll.await_args_list[0].kwargs["with_payload"]
        assert isinstance(with_payload, list)
        assert "content" not in with_payload
        assert "document_id" in with_payload

    @pytest.mark.asyncio
    async def test_stops_at_limit_without_extra_scroll(self) -> None:
        from mcp_docs.tools.search import keyword_search

        page1 = [self._pt(d) for d in ["A", "B", "C", "D"]]
        mock_client = AsyncMock()
        mock_client.scroll.side_effect = [(page1, "offset1"), ([], None)]
        engine = AsyncMock()
        engine.storage.get_client.return_value = mock_client
        engine.collection_operation = MagicMock(return_value=AsyncMock())

        with patch(
            "mcp_docs.tools.search.get_search_engine",
            new=AsyncMock(return_value=engine),
        ):
            result = await keyword_search(keyword="x", limit=2)

        assert [r["document_id"] for r in result] == ["A", "B"]
        # The first page already yielded `limit` distinct docs: no second scroll.
        assert mock_client.scroll.await_count == 1


class TestKeywordSearchMatching:
    """keyword_search is documented as case-insensitive. Qdrant only matches
    that way on a field with a full-text index, so the tool must make sure the
    index exists and match the keyword as a phrase on it."""

    @staticmethod
    def _engine(client: AsyncMock) -> AsyncMock:
        engine = AsyncMock()
        engine.storage.get_client.return_value = client
        engine.collection_operation = MagicMock(return_value=AsyncMock())
        engine.collection_name = "physical"
        return engine

    @pytest.mark.asyncio
    async def test_matches_the_keyword_as_a_phrase_on_both_fields(self) -> None:
        from qdrant_client.models import MatchPhrase

        from mcp_docs.tools.search import keyword_search

        client = AsyncMock()
        client.scroll.return_value = ([], None)
        engine = self._engine(client)

        with patch(
            "mcp_docs.tools.search.get_search_engine",
            new=AsyncMock(return_value=engine),
        ):
            await keyword_search(keyword="  Annual Report ")

        engine.ensure_keyword_indexes.assert_awaited_once_with("physical")
        should = client.scroll.await_args.kwargs["scroll_filter"].should
        assert {(c.key, c.match.phrase) for c in should} == {
            ("content", "Annual Report"),
            ("filename", "Annual Report"),
        }
        assert all(isinstance(c.match, MatchPhrase) for c in should)

    @pytest.mark.asyncio
    async def test_keyword_indexes_are_built_once_per_collection(self) -> None:
        from mcp_docs.payload_indexes import KEYWORD_SEARCH_INDEXES

        storage = MagicMock()
        storage.ensure_payload_indexes = AsyncMock(side_effect=[RuntimeError("busy"), None, None])
        engine = DocumentSearchEngine(
            storage=storage, embedder=MagicMock(), global_vocab=MagicMock()
        )

        # A failed build is raised, never remembered as done.
        with pytest.raises(RuntimeError, match="busy"):
            await engine.ensure_keyword_indexes("first")
        await engine.ensure_keyword_indexes("first")
        await engine.ensure_keyword_indexes("first")
        await engine.ensure_keyword_indexes("second")

        assert [call.args for call in storage.ensure_payload_indexes.await_args_list] == [
            ("first", KEYWORD_SEARCH_INDEXES),
            ("first", KEYWORD_SEARCH_INDEXES),
            ("second", KEYWORD_SEARCH_INDEXES),
        ]

    def test_indexing_declares_the_keyword_indexes(self) -> None:
        from mcp_docs.payload_indexes import (
            DOCUMENT_PAYLOAD_INDEXES,
            KEYWORD_SEARCH_INDEXES,
            KEYWORD_TEXT_INDEX,
        )

        assert all(index in DOCUMENT_PAYLOAD_INDEXES for index in KEYWORD_SEARCH_INDEXES)
        assert {field for field, _ in KEYWORD_SEARCH_INDEXES} == {"content", "filename"}
        assert KEYWORD_TEXT_INDEX.lowercase is True
        assert KEYWORD_TEXT_INDEX.phrase_matching is True
