"""Visual indexing must respect source identity and concurrent processing state."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import anyio
import pytest
from qdrant_client.models import PointStruct
from vector_core.embeddings.sparse import SparseVector
from vector_core.errors import EmbeddingUnavailableError

from mcp_docs.indexing.indexer import DocumentIndexer
from mcp_docs.models import (
    DocumentStatus,
    ExtractedContent,
    ExtractionStatus,
    SourceChangedError,
)
from mcp_docs.ops import indexing
from mcp_docs.ops._common import Deps
from mcp_docs.processing.queue import DocumentProcessor
from mcp_docs.settings import settings
from mcp_docs.storage.database import DocumentVisual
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
    path.write_text(f"registered {path.name}")
    doc = indexer.document_store.register(path)
    return indexer.document_store.update(
        doc.id, word_count=words, page_count=2, extraction_status=ExtractionStatus.INDEXED
    )


def pending(store, doc):
    """The attempt that has yet to publish a document's visuals, if any."""
    query = "SELECT token FROM processing_attempts WHERE document_id = ?"
    return store._get_conn().execute(query, (str(doc.id),)).fetchone()


def seed_visual(indexer, doc, page, content_hash):
    store = indexer.document_store
    visual = DocumentVisual(
        *(str(doc.id), page, "a" * 64, "image/png", 1, 1, "indexed", "now", content_hash)
    )
    store.replace_visuals(doc.id, [*store.list_visuals(doc.id), visual])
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
        with pytest.raises(SourceChangedError if changed else RuntimeError):
            await processor._index_visuals(indexer, extracted_doc, method)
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
    attempt = store.start_indexing(doc)
    await indexer.index_document(doc.id, "", mark_indexed=False)
    assert pending(store, doc)
    store.release_attempt(doc.id, attempt)
    assert indexer._doc_hash(doc) in await indexer._get_indexed_hashes()
    extracted = ExtractedContent(
        text="", title=None, word_count=0, page_count=2, extraction_method="visual_only"
    )
    monkeypatch.setattr("mcp_docs.extraction.extractor.extract_content", lambda *_: extracted)
    monkeypatch.setattr("mcp_docs.indexing.indexer.extract_content", lambda *_: extracted)

    async def publish(document, **kwargs):
        assert document.id == doc.id
        assert indexer.active_collection_name() is None
        assert pending(store, doc)
        assert store.read(doc.id).extraction_status == ExtractionStatus.EXTRACTED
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
    assert not pending(store, doc)
    assert store.read(doc.id).extraction_status == ExtractionStatus.INDEXED


@pytest.mark.parametrize("change", ["hash", "queued", "superseded"])
def test_visual_completion_cannot_publish_a_stale_attempt(indexer, tmp_path, change):
    doc = registered(indexer, tmp_path / "scan.pdf")
    store = indexer.document_store
    attempt = store.start_indexing(doc)
    if change == "hash":
        store.update(doc.id, content_hash="changed")
    elif change == "queued":
        store.update(doc.id, extraction_status=ExtractionStatus.QUEUED)
    else:
        store.start_indexing(doc)
    before = store.read(doc.id), pending(store, doc)
    with pytest.raises(SourceChangedError):
        store.complete_indexing(doc, attempt)
    assert (store.read(doc.id), pending(store, doc)) == before


async def test_visual_outage_is_waited_out_once(indexer, tmp_path):
    """Neither the documents that follow nor those still to be published wait for it again."""
    store = indexer.document_store
    for name in ("a.png", "b.png"):
        registered(indexer, tmp_path / name)
    required = registered(indexer, tmp_path / "c.png")
    store.update(required.id, extraction_status=ExtractionStatus.EXTRACTED)
    requests = []

    async def fail(document, **kwargs):
        requests.append(document.filename)
        raise EmbeddingUnavailableError("http://embed", 0.0, "embedding offline")

    async def text(force, pending):
        pending.append((required, store.start_indexing(required)))
        return {"indexed": 0}

    indexer.index_document_visuals = fail
    indexer._index_all_text = text
    result = await indexer.index_all(include_visuals=True)
    assert len(requests) == 1 and requests != ["c.png"]
    assert result["indexed"] == 0 and len(result["visuals"]["errors"]) == 2
    assert "embedding offline" in store.read(required.id).extraction_error
    assert not pending(store, required)


@pytest.mark.parametrize("force", [False, True])
async def test_deleted_files_are_no_errors(indexer, tmp_path, force):
    """A scan has removed them from the index, and they are not missed there."""
    for name in ("picture.png", "text.txt"):
        path = tmp_path / name
        doc = registered(indexer, path)
        path.unlink()
        indexer.document_store.update(doc.id, status=DocumentStatus.DELETED)
    result = await indexer.index_all(force=force, include_visuals=True)
    assert result["indexed"] == 0 and not result.get("errors")
    assert result["visuals"] == {"documents": 0, "pages": 0, "errors": None}


@pytest.mark.parametrize("force", [False, True])
async def test_document_of_a_running_process_is_left_alone(indexer, tmp_path, force):
    """Another process embeds its visuals, outside of the collection lock."""
    store = indexer.document_store
    doc = registered(indexer, tmp_path / "picture.png")
    attempt = store.start_indexing(doc)
    indexer.index_document_visuals = AsyncMock()
    result = await indexer.index_all(force=force, include_visuals=True)
    assert result["indexed"] == 0 and not result.get("errors")
    processor = DocumentProcessor(store, indexer=indexer)
    await processor.recover()
    assert processor.queue.empty()
    indexer.index_document_visuals.assert_not_awaited()
    store.complete_indexing(doc, attempt)


@pytest.mark.parametrize("bulk", [False, True])
async def test_cancelled_visuals_release_the_document(indexer, tmp_path, monkeypatch, bulk):
    doc = registered(indexer, tmp_path / "picture.png")
    store = indexer.document_store
    extracted = ExtractedContent(
        text="", title=None, word_count=0, page_count=1, extraction_method="image"
    )
    monkeypatch.setattr("mcp_docs.extraction.extractor.extract_content", lambda *_: extracted)
    monkeypatch.setattr("mcp_docs.indexing.indexer.extract_content", lambda *_: extracted)
    deps = Deps(
        get_document_store=lambda: store, get_document_indexer=AsyncMock(return_value=indexer)
    )
    with anyio.CancelScope() as request:

        async def cancel(*args, **kwargs):
            assert pending(store, doc)
            request.cancel()
            await asyncio.sleep(10)

        indexer.index_document_visuals = cancel
        if bulk:
            await indexer.index_all(force=True)
        else:
            await indexing.index_document(str(doc.id), deps=deps)
    assert request.cancelled_caught
    assert store.read(doc.id).extraction_status == ExtractionStatus.EXTRACTED
    assert not pending(store, doc)
