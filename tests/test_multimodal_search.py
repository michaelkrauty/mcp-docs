"""Multimodal search routing and query image behavior."""

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from PIL import Image
from qdrant_client import QdrantClient, models
from vector_core.search.rank_fusion import reciprocal_rank_fusion
from vector_core.storage.models import Filter, encode

from mcp_docs.ops._common import Deps
from mcp_docs.ops.search import search_documents
from mcp_docs.search.engine import DocumentSearchEngine, SearchResult

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("embedding_generation")]


@pytest.fixture
def engine():
    engine = DocumentSearchEngine(collection_name="test")
    engine.storage = AsyncMock()
    engine.embedder = AsyncMock()
    engine.embedder.supports_modality = MagicMock(return_value=True)
    engine.embedder.embed_single_cached.return_value = [1.0, 0.0]
    engine.embedder.embed_single.return_value = [0.0, 1.0]
    engine.embedder.embed_multimodal_single.return_value = [0.5, 0.5]
    engine._global_vocab = MagicMock()
    engine._searcher = AsyncMock()
    engine._searcher.search.return_value = []
    return engine


async def test_text_filter_excludes_visual_but_keeps_legacy(engine):
    await engine.search("query")
    conditions = engine._searcher.search.call_args.kwargs["filter_conditions"]
    client = QdrantClient(":memory:")
    client.create_collection(
        "test", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE)
    )
    client.upsert(
        "test",
        points=[
            models.PointStruct(id=1, vector=[1.0, 0.0], payload={"type": "document"}),
            models.PointStruct(
                id=2, vector=[1.0, 0.0], payload={"type": "doc_chunk", "modality": "text"}
            ),
            models.PointStruct(
                id=3, vector=[1.0, 0.0], payload={"type": "document", "modality": "visual"}
            ),
        ],
    )
    points, _ = client.scroll(
        "test", scroll_filter=models.Filter.model_validate_json(encode(Filter(must=conditions)))
    )
    assert {point.id for point in points} == {1, 2}
    client.close()


async def test_visual_instruction_and_text_only_rejection(engine, monkeypatch):
    monkeypatch.setattr(
        "mcp_docs.search.engine.settings",
        MagicMock(embedding_visual_query_instruction="visual instruction"),
    )
    await engine.search("query", modality="visual")
    filters = engine._searcher.search.await_args.kwargs["filter_conditions"]
    assert set(next(f.match.any for f in filters if f.key == "type")) == {"doc_image", "doc_page"}
    assert next(f.match.value for f in filters if f.key == "modality") == "visual"
    engine.embedder.embed_single_cached.assert_awaited_once_with(
        "query", role="query", instruction="visual instruction"
    )
    engine.embedder.embed_single.assert_not_awaited()
    engine.embedder.supports_modality.return_value = False
    with pytest.raises(ValueError, match="image-capable"):
        await engine.search("query", modality="visual")


def result(doc_id, point_type="document", chunk_index=None):
    return SearchResult(
        document_id=doc_id,
        score=0.9,
        content="",
        content_chars=0,
        truncated=False,
        point_type=point_type,
        filename="a",
        path="a",
        title=None,
        doc_type="text",
        tags=[],
        chunk_index=chunk_index,
    )


@pytest.mark.parametrize("include_chunks", [True, False])
async def test_all_fuses_rankings(engine, include_chunks):
    a, b, c = uuid4(), uuid4(), uuid4()
    rankings = [
        [result(a), result(b)],
        [result(c), result(b, "doc_chunk" if not include_chunks else "document")],
    ]
    engine._query = AsyncMock(side_effect=rankings)
    with patch(
        "mcp_docs.search.engine.reciprocal_rank_fusion",
        wraps=reciprocal_rank_fusion,
    ) as fusion:
        found = await engine.search("query", modality="all", include_chunks=include_chunks)
    assert fusion.call_count == 1
    assert found[0].document_id == b
    assert {r.document_id for r in found} == {a, b, c}
    assert engine._query.await_count == 2


async def test_all_falls_back_to_text(engine):
    engine.embedder.supports_modality.return_value = False
    await engine.search("query", modality="all")
    engine.embedder.embed_single_cached.assert_awaited_once()
    engine.embedder.embed_single.assert_not_awaited()
    assert engine._searcher.search.await_count == 1


@pytest.mark.parametrize("query", ["", "caption"])
@pytest.mark.parametrize("modality", ["text", "all"])
async def test_image_query_is_inline_and_dense_only(engine, tmp_path, query, modality):
    path = tmp_path / "query.png"
    Image.new("RGB", (4, 4), "red").save(path)
    deps = Deps(get_search_engine=AsyncMock(return_value=engine))
    with patch(
        "mcp_docs.indexing.visuals.media_store",
        side_effect=AssertionError("unexpected media store"),
    ):
        found = await search_documents(query, image_path=str(path), modality=modality, deps=deps)
    assert found["results"] == []
    args = engine.embedder.embed_multimodal_single.call_args
    assert args.kwargs["is_query"] is True
    assert len(args.kwargs["inline_bytes"]) == 1
    parts = args.args[0].parts
    assert len(parts) == (2 if query else 1)
    if query:
        assert parts[0].text == query
    assert all(
        call.kwargs["sparse_weight"] == 0.0 for call in engine._searcher.search.await_args_list
    )
    assert engine._searcher.search.await_count == (2 if modality == "all" else 1)
    engine._global_vocab.vectorize_query.assert_not_called()


async def test_image_query_rejects_invalid_paths_and_text_only(engine, tmp_path):
    deps = Deps(get_search_engine=AsyncMock(return_value=engine))
    with patch("mcp_docs.indexing.visuals.normalize") as normalize:
        for path in (tmp_path / "missing.png", tmp_path):
            response = await search_documents("", image_path=str(path), deps=deps)
            assert "error_code" in response
            assert "not a readable file" in response["message"]
        normalize.assert_not_called()
    path = tmp_path / "query.png"
    Image.new("RGB", (4, 4)).save(path)
    engine.embedder.supports_modality.return_value = False
    with patch("mcp_docs.indexing.visuals.normalize") as normalize:
        response = await search_documents("", image_path=str(path), deps=deps)
        normalize.assert_not_called()
    assert "error_code" in response
    assert "image-capable" in response["message"]
    engine.embedder.embed_multimodal_single.assert_not_awaited()


async def test_image_query_rejects_oversized_file_before_normalizing(engine, tmp_path):
    path = tmp_path / "large.png"
    with path.open("wb") as file:
        file.truncate(50 * 1024 * 1024 + 1)
    deps = Deps(get_search_engine=AsyncMock(return_value=engine))
    with patch("mcp_docs.indexing.visuals.normalize") as normalize:
        response = await search_documents("", image_path=str(path), deps=deps)
        normalize.assert_not_called()
    assert "50 MiB" in response["message"]
    engine.embedder.embed_multimodal_single.assert_not_awaited()
