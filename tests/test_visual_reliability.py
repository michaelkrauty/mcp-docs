"""Visual indexing must respect source identity and concurrent processing state."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from qdrant_client.models import PointStruct
from vector_core.embeddings.sparse import SparseVector

from mcp_docs.indexing.indexer import DocumentIndexer
from mcp_docs.models import ExtractedContent, ExtractionStatus, SourceChangedError
from mcp_docs.ops import indexing
from mcp_docs.ops._common import Deps
from mcp_docs.processing.queue import DocumentProcessor
from mcp_docs.settings import settings
from tests.test_vocabulary_accounting import FakeEmbedder, FakeStorage

pytestmark = pytest.mark.usefixtures("embedding_generation")


@pytest.fixture
def indexer(document_store):
    embedder = FakeEmbedder()
    embedder.supports_modality = MagicMock(return_value=True)
    vocab = MagicMock()
    vocab.tokenize.return_value = []
    vocab.vectorize_document.return_value = SparseVector(indices=[1], values=[1.0])
    indexer = DocumentIndexer(document_store, FakeStorage(), embedder, vocab, "docs")
    indexer.ensure_collection = AsyncMock()
    return indexer


def registered(indexer, path, words=0):
    path.write_bytes(b"registered")
    doc = indexer.document_store.register(path)
    return indexer.document_store.update(
        doc.id, word_count=words, page_count=2, extraction_status=ExtractionStatus.INDEXED
    )


def seed_visual(indexer, doc, page, content_hash):
    indexer.document_store.upsert_visual(
        doc.id,
        page,
        media_sha256="a" * 64,
        mime="image/png",
        width=1,
        height=1,
        content_hash=content_hash,
    )
    point = PointStruct(
        id=str(uuid4()),
        vector={"dense": [1.0, 0.0]},
        payload={
            "document_id": str(doc.id),
            "type": "doc_page",
            "modality": "visual",
            "content_hash": content_hash,
            "page_number": page,
        },
    )
    indexer.storage.points[point.id] = point
    return point.id


async def test_text_only_replacement_prunes_only_stale_visuals(indexer, tmp_path):
    doc = registered(indexer, tmp_path / "doc.pdf", words=20)
    stale = seed_visual(indexer, doc, 1, "old")
    current = seed_visual(indexer, doc, 2, doc.content_hash)
    indexer.embedder.supports_modality.return_value = False
    await indexer.index_document(doc.id, "replacement text")
    assert stale not in indexer.storage.points and current in indexer.storage.points
    assert [v.page_number for v in indexer.document_store.list_visuals(doc.id)] == [2]


async def test_unverified_source_cannot_drive_page_removal(indexer, tmp_path, monkeypatch):
    path = tmp_path / "doc.pdf"
    doc = registered(indexer, path, words=20)
    point_id = seed_visual(indexer, doc, 1, doc.content_hash)
    path.write_bytes(b"changed")
    selection = MagicMock(return_value=[])
    monkeypatch.setattr("mcp_docs.indexing.indexer.visual_pages", selection)
    with pytest.raises(SourceChangedError):
        await indexer.index_document_visuals(doc, force=True)
    selection.assert_not_called()
    assert point_id in indexer.storage.points
    assert indexer.document_store.get_visual(doc.id, 1)


@pytest.mark.parametrize("setting,value", [("visual_pages", "off"), ("visual_max_pages", 0)])
async def test_disabled_selection_needs_no_file(indexer, tmp_path, monkeypatch, setting, value):
    path = tmp_path / "doc.pdf"
    doc = registered(indexer, path, words=20)
    path.unlink()
    monkeypatch.setattr(settings, setting, value)
    assert await indexer.index_document_visuals(doc) == 0


@pytest.mark.parametrize("suffix", ["png", "pdf"])
@pytest.mark.parametrize("failure", ["render", "text_only", "source_changed", "queued"])
async def test_batch_visual_failure_guard(indexer, tmp_path, suffix, failure):
    doc = registered(indexer, tmp_path / f"source.{suffix}")
    store = indexer.document_store
    if failure == "text_only":
        indexer.embedder.supports_modality.return_value = False
    else:

        async def fail(*args, **kwargs):
            if failure == "source_changed":
                raise SourceChangedError("changed")
            if failure == "queued":
                store.update(doc.id, extraction_status=ExtractionStatus.QUEUED)
            raise RuntimeError("no pixels")

        indexer.index_document_visuals = fail
    result = await indexer.index_all_visuals()
    assert result["errors"] and result["pages"] == 0
    expected = {"queued": ExtractionStatus.QUEUED, "source_changed": ExtractionStatus.INDEXED}
    assert store.read(doc.id).extraction_status == expected.get(failure, ExtractionStatus.EXTRACTED)


@pytest.mark.parametrize("method", ["image", "visual_only", "empty"])
@pytest.mark.parametrize("route", ["queue", "operation"])
@pytest.mark.parametrize("changed", [False, True])
async def test_required_visual_failures(indexer, tmp_path, monkeypatch, method, route, changed):
    doc = registered(indexer, tmp_path / ("a.png" if method == "image" else "a.pdf"))
    store = indexer.document_store

    async def fail(*args, **kwargs):
        if changed:
            store.update(doc.id, extraction_status=ExtractionStatus.QUEUED)
            raise SourceChangedError("rescanned")
        raise RuntimeError("render failed")

    indexer.index_document_visuals = fail
    if route == "queue":
        processor = DocumentProcessor(store, indexer=indexer)
        extracted_doc = store.update(doc.id, extraction_status=ExtractionStatus.EXTRACTED)
        assert await processor._index_visuals(extracted_doc, method)
    else:
        extracted = ExtractedContent(
            text="", title=None, word_count=0, page_count=2, extraction_method=method
        )
        monkeypatch.setattr("mcp_docs.extraction.extractor.extract_content", lambda *_: extracted)
        indexer.index_document = AsyncMock(return_value=1)
        deps = Deps(
            get_document_store=lambda: store, get_document_indexer=AsyncMock(return_value=indexer)
        )
        response = await indexing.index_document(str(doc.id), deps=deps)
        assert "error_code" in response
    expected = ExtractionStatus.QUEUED if changed else ExtractionStatus.EXTRACTED
    assert store.read(doc.id).extraction_status == expected


async def test_image_rejected_before_publishing_text_only_summary(indexer, tmp_path):
    doc = registered(indexer, tmp_path / "picture.png")
    indexer.embedder.supports_modality.return_value = False
    with pytest.raises(ValueError, match="image-capable"):
        await indexer.index_document(doc.id, "picture")
    assert not indexer.storage.points
    assert indexer.document_store.read(doc.id).extraction_status == ExtractionStatus.EXTRACTED
    result = await indexer.index_all()
    assert result["indexed"] == 0 and "image-capable" in result["errors"][0]


async def test_refresh_visual_sparse_paginates(indexer, tmp_path):
    doc = registered(indexer, tmp_path / "picture.png")
    client = indexer.storage
    client.scroll = AsyncMock(
        side_effect=[([SimpleNamespace(id=1)], 2), ([SimpleNamespace(id=2)], None)]
    )
    client.update_vectors = AsyncMock()
    await indexer._refresh_visual_sparse(doc)
    assert [call.kwargs["offset"] for call in client.scroll.await_args_list] == [None, 2]
    assert [call.kwargs["points"][0].id for call in client.update_vectors.await_args_list] == [1, 2]


@pytest.mark.parametrize("bulk", [False, True])
async def test_required_visual_retry_after_summary_publication(
    indexer, tmp_path, monkeypatch, bulk
):
    doc = registered(indexer, tmp_path / "scan.pdf")
    store = indexer.document_store
    # Simulate an interruption after the summary was written. Its matching
    # layout hash must not suppress a recovery attempt.
    store.start_visual_indexing(doc)
    await indexer.index_document(doc.id, "", mark_indexed=False)
    assert store.processing_snapshot(doc.id).indexing
    assert indexer._doc_hash(doc) in await indexer._get_indexed_hashes()
    extracted = ExtractedContent(
        text="", title=None, word_count=0, page_count=2, extraction_method="visual_only"
    )
    monkeypatch.setattr("mcp_docs.extraction.extractor.extract_content", lambda *_: extracted)
    monkeypatch.setattr("mcp_docs.indexing.indexer.extract_content", lambda *_: extracted)

    async def publish(document, **kwargs):
        assert document.id == doc.id
        assert indexer.active_collection_name() is None
        snapshot = store.processing_snapshot(doc.id)
        assert snapshot.indexing and snapshot.extraction_status == ExtractionStatus.EXTRACTED
        return 2

    indexer.index_document_visuals = AsyncMock(side_effect=publish)
    deps = Deps(
        get_document_store=lambda: store, get_document_indexer=AsyncMock(return_value=indexer)
    )
    if bulk:
        result = await indexing.index_all_documents(deps=deps)
        assert result["indexed"] == 1 and result["visuals"]["pages"] == 2
    else:
        result = await indexing.index_document(str(doc.id), deps=deps)
        assert result["success"] and result["visuals_indexed"] == 2
    indexer.index_document_visuals.assert_awaited_once()
    snapshot = store.processing_snapshot(doc.id)
    assert not snapshot.indexing and snapshot.extraction_status == ExtractionStatus.INDEXED


@pytest.mark.parametrize("change", ["hash", "queued", "superseded"])
def test_visual_completion_cannot_publish_a_stale_attempt(indexer, tmp_path, change):
    doc = registered(indexer, tmp_path / "scan.pdf")
    store = indexer.document_store
    attempt = store.start_visual_indexing(doc)
    if change == "hash":
        store.update(doc.id, content_hash="changed")
    elif change == "queued":
        store.update(doc.id, extraction_status=ExtractionStatus.QUEUED)
    else:
        store.start_visual_indexing(doc)
    before = store.processing_snapshot(doc.id)
    with pytest.raises(SourceChangedError):
        store.complete_visual_indexing(doc, attempt)
    assert store.processing_snapshot(doc.id) == before
