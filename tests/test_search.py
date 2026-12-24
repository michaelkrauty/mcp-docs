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
            content_chars=12,
            truncated=False,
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

        assert d["id"] == str(result.document_id)
        assert "document_id" not in d
        assert d["score"] == 0.95
        assert d["content"] == "Test content"
        assert d["content_chars"] == 12
        assert d["truncated"] is False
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
            content="Content",
            content_chars=7,
            truncated=False,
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

        assert "score" not in d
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


class TestFindSimilarDocuments:
    """search_documents(similar_to=...) must return an empty list for an indexed document
    with no neighbors, and only return NOT_FOUND when the document is genuinely
    absent from the registry or the index."""

    @pytest.fixture
    def similar(self, document_store, sample_text):
        """Search for documents similar to a registered one with a given engine result."""
        from mcp_docs.ops._common import Deps
        from mcp_docs.ops.search import search_documents

        document = document_store.register(sample_text)

        async def run(target=None, limit=10, **outcome):
            engine = AsyncMock()
            engine.find_similar.configure_mock(**outcome)
            deps = Deps(
                get_document_store=lambda: document_store,
                get_search_engine=AsyncMock(return_value=engine),
            )
            result = await search_documents(
                similar_to=target or str(document.id), limit=limit, deps=deps
            )
            if engine.find_similar.await_count:
                kwargs = engine.find_similar.await_args.kwargs
                assert (kwargs["document_id"], kwargs["limit"]) == (document.id, limit + 1)
            return result

        return run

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
        from mcp_docs.ops.search import search_documents

        engine = AsyncMock()
        with patch("mcp_docs.singletons.get_search_engine", new=engine):
            result = await search_documents(similar_to=str(uuid4()), **{name: value})
        assert result["error_code"] == "validation_failed"
        assert name in result["message"]
        engine.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_no_neighbors_returns_empty_list(self, similar) -> None:
        assert await similar(return_value=[]) == {"results": [], "truncated": False, "notes": []}

    @pytest.mark.asyncio
    async def test_not_indexed_returns_not_found(self, similar) -> None:
        from mcp_docs.models import DocumentNotFoundError

        result = await similar(side_effect=DocumentNotFoundError("nope"))
        assert result["error_code"] == "not_found" and "in index" in result["message"]
        assert (await similar("missing.pdf"))["error_code"] == "not_found"

    @pytest.mark.asyncio
    async def test_returns_neighbors_and_whether_there_are_more(self, similar, sample_text) -> None:
        neighbors = [
            SearchResult.from_payload(
                {"document_id": str(uuid4()), "filename": name, "content": "c"}, score=0.9
            )
            for name in ("a.txt", "b.txt")
        ]
        result = await similar(str(sample_text), return_value=neighbors)
        assert [row["filename"] for row in result["results"]] == ["a.txt", "b.txt"]
        assert result["truncated"] is False
        result = await similar(limit=1, return_value=neighbors)
        assert [row["filename"] for row in result["results"]] == ["a.txt"]
        assert result["truncated"] is True


class TestKeywordSearchIndexes:
    """keyword_search is documented as case-insensitive. Qdrant only matches
    that way on a field with a full-text index, so the engine must make sure
    the index exists."""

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
