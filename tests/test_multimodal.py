"""Offline coverage for image documents and visual indexing."""

from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image
from vector_core.embeddings.media import MediaStore
from vector_core.embeddings.sparse import SparseVector

from mcp_docs.extraction import extract_content
from mcp_docs.indexing.indexer import DocumentIndexer
from mcp_docs.indexing.visuals import select_pdf_pages
from mcp_docs.models import DocumentType, ExtractedContent
from mcp_docs.ops.documents import register_document
from mcp_docs.scanning import DocumentScanner
from mcp_docs.storage.database import DocumentStore, DocumentVisual


@pytest.fixture
def store(tmp_path):
    store = DocumentStore(db_path=tmp_path / "documents.db")
    yield store
    store.close()


@pytest.fixture
def image_path(tmp_path):
    path = tmp_path / "picture.png"
    Image.new("RGB", (12, 8), "red").save(path)
    return path


@pytest.mark.parametrize("extension", [".png", ".JPG", ".jpeg", ".webp"])
def test_image_type_detection(extension):
    assert DocumentType.from_extension(extension) == DocumentType.IMAGE


@pytest.mark.parametrize("modalities,allowed", [(["text"], False), (["text", "image"], True)])
def test_scanner_image_gate(store, monkeypatch, modalities, allowed):
    monkeypatch.setattr(
        "mcp_docs.scanning.scanner.settings", SimpleNamespace(embedding_modalities=modalities)
    )
    scanner = DocumentScanner(store)
    assert scanner.is_supported(Path("photo.png")) is allowed
    assert scanner.is_supported(Path("notes.txt"))


async def test_text_only_registration_rejected(image_path, monkeypatch):
    monkeypatch.setattr(
        "mcp_docs.ops.documents.settings", SimpleNamespace(embedding_modalities=["text"])
    )
    deps = MagicMock()
    result = await register_document(str(image_path), deps=deps)
    assert result["error_code"] == "validation_failed"
    assert "image-capable" in str(result)
    deps.store.assert_not_called()


def test_image_extraction(image_path):
    result = extract_content(image_path, DocumentType.IMAGE)
    assert result.extraction_method == "image"
    assert result.page_count == 1
    assert result.word_count == 0
    assert result.metadata == {"width": 12, "height": 8, "mime": "image/png"}


def test_visual_registry_crud_and_document_delete(store, image_path):
    document = store.register(image_path)

    def put(*visuals):
        rows = [
            DocumentVisual(str(document.id), page, digest, "image/png", 12, 8, "indexed", "now")
            for page, digest in visuals
        ]
        store.replace_visuals(document.id, rows)

    put((2, "a" * 64))
    put((2, "c" * 64), (1, "b" * 64))
    assert [row.page_number for row in store.list_visuals(document.id)] == [1, 2]
    assert store.get_visual(document.id, 2).media_sha256 == "c" * 64
    assert store.delete_visuals(document.id) == 2
    assert store.get_visual(document.id, 1) is None
    put((1, "d" * 64))
    store.delete(document.id)
    assert store.list_visuals(document.id) == []


@pytest.mark.parametrize(
    "policy,cap,words,method,has_images,expected",
    [
        ("off", 20, 0, "ocr", True, []),
        ("all", 2, 1000, "text", False, [1, 2]),
        ("all", 0, 0, "ocr", True, []),
        ("auto", 20, 1000, "text", False, []),
        ("auto", 20, 1000, "text", True, [1, 2, 3]),
        ("auto", 20, 1, "text", False, [1, 2, 3]),
        ("auto", 20, 1000, "ocr", False, [1, 2, 3]),
    ],
)
def test_pdf_page_selection(
    store, tmp_path, monkeypatch, policy, cap, words, method, has_images, expected
):
    path = tmp_path / "file.pdf"
    path.write_bytes(b"pdf")
    document = store.register(path).model_copy(update={"page_count": 3, "word_count": words})
    monkeypatch.setattr(
        "mcp_docs.indexing.visuals.settings",
        SimpleNamespace(visual_pages=policy, visual_max_pages=cap, scanned_pdf_mode="both"),
    )
    monkeypatch.setattr("mcp_docs.indexing.visuals._has_embedded_images", lambda *args: has_images)
    assert select_pdf_pages(path, document, method) == expected


@pytest.mark.parametrize(
    "mode,modalities,expected",
    [
        ("visual", ["text", "image"], "visual_only"),
        ("both", ["text", "image"], "empty"),
        ("visual", ["text"], "error"),
        ("ocr", ["text", "image"], "error"),
    ],
)
def test_scanned_pdf_modes(tmp_path, monkeypatch, mode, modalities, expected):
    from mcp_docs.extraction.extractor import ContentExtractor, ExtractionError

    monkeypatch.setattr(
        "mcp_docs.extraction.extractor.settings",
        SimpleNamespace(
            embedding_modalities=modalities,
            scanned_pdf_mode=mode,
            ocr_vision_url="",
            visual_pages="auto",
            visual_max_pages=20,
        ),
    )
    monkeypatch.setattr(
        "mcp_docs.extraction.extractor.extract_pdf",
        lambda path: ExtractedContent(
            text="", title=None, page_count=1, word_count=0, unread_pages=[1]
        ),
    )
    path = tmp_path / "scan.pdf"
    path.touch()
    if expected == "error":
        with pytest.raises(ExtractionError):
            ContentExtractor()._extract_pdf(path)
    else:
        assert ContentExtractor()._extract_pdf(path).extraction_method == expected


@pytest.mark.usefixtures("embedding_generation")
@pytest.mark.parametrize("kind", ["image", "pdf"])
async def test_visual_indexing_outside_write_lock(store, image_path, tmp_path, monkeypatch, kind):
    from mcp_docs.indexing.visuals import normalize

    path = image_path
    if kind == "pdf":
        path = tmp_path / "pages.pdf"
        path.write_bytes(b"pdf")
    document = store.register(path)
    locked = False
    storage = MagicMock()
    storage.upsert_batch = AsyncMock()
    client = SimpleNamespace(delete=AsyncMock())
    storage.get_client = AsyncMock(return_value=client)
    vocab = MagicMock()
    vocab.vectorize_document.return_value = SparseVector(indices=[1], values=[0.5])
    embedder = MagicMock()
    embedder.supports_modality.return_value = True
    embedder.media_preprocessing = {}

    async def embed(item, **kwargs):
        assert not locked
        return [0.1, 0.2]

    embedder.embed_multimodal_single_cached = AsyncMock(side_effect=embed)
    indexer = DocumentIndexer(store, storage, embedder, vocab, "visuals")
    indexer.ensure_collection = AsyncMock()

    @asynccontextmanager
    async def operation(*, write=False):
        nonlocal locked
        assert not locked
        locked = write
        try:
            yield
        finally:
            locked = False

    def render(doc, pages):
        assert not locked
        return [(page, normalize(image_path)) for page in pages]

    monkeypatch.setattr(indexer, "collection_operation", operation)
    monkeypatch.setattr("mcp_docs.indexing.indexer.visual_pages", lambda *args: [1])
    monkeypatch.setattr("mcp_docs.indexing.indexer.render_visuals", render)
    monkeypatch.setattr(
        "mcp_docs.indexing.indexer.media_store", lambda: MediaStore(tmp_path / "media")
    )
    assert await indexer.index_document_visuals(document, force=True) == 1
    point = storage.upsert_batch.await_args.args[1][0]
    assert point.payload["type"] == ("doc_image" if kind == "image" else "doc_page")
    assert point.payload["embedding_source"]
    assert "embedding_text" not in point.payload
    assert "embedding_text_field" not in point.payload
    assert point.vector["sparse"].indices == [1]
    assert store.get_visual(document.id, 1).media_sha256 == point.payload["media_sha256"]
    assert store.get_visual(document.id, 1).content_hash == document.content_hash
    client.delete.assert_awaited_once()


@pytest.mark.usefixtures("embedding_generation")
async def test_visual_metadata_updates(store, image_path, monkeypatch):
    from qdrant_client.models import PointStruct

    from .test_vocabulary_accounting import FakeEmbedder, FakeStorage

    storage = FakeStorage()
    document = store.register(image_path)
    point = PointStruct(
        id="c4a7310b-e3d2-4203-a312-5aa0d047a112",
        vector={"dense": [0.1, 0.2]},
        payload={"document_id": str(document.id), "modality": "visual", "type": "doc_image"},
    )
    await storage.upsert_batch("visuals", [point])
    storage.update_vectors = AsyncMock()
    vocab = MagicMock()
    vocab.vectorize_document.return_value = SparseVector(indices=[3], values=[0.5])
    indexer = DocumentIndexer(store, storage, FakeEmbedder(), vocab, "visuals")
    monkeypatch.setattr(indexer, "_refresh_indexed_summary", AsyncMock())
    updated = store.update(document.id, path="/new/renamed.png", filename="renamed.png")
    await indexer.relocate_document(document.id, document.path, updated.path)
    await indexer.update_document_tags_in_index(store.update_tags(document.id, ["new"]))
    assert point.payload["path"] == "/new/renamed.png"
    assert point.payload["filename"] == "renamed.png"
    assert point.payload["tags"] == ["new"]
    assert storage.update_vectors.await_count == 2


@pytest.mark.parametrize("mode", ["ocr", "visual", "both"])
def test_scanned_pdf_ocr_and_visual_selection(mode, store, tmp_path, monkeypatch):
    from mcp_docs.extraction.extractor import ContentExtractor
    from mcp_docs.indexing import visuals

    path = tmp_path / "scan.pdf"
    path.write_bytes(b"scan")
    config = SimpleNamespace(
        embedding_modalities=["text", "image"],
        visual_pages="auto",
        visual_max_pages=1,
        scanned_pdf_mode=mode,
        ocr_vision_url="https://ocr.invalid",
    )
    monkeypatch.setattr("mcp_docs.extraction.extractor.settings", config)
    monkeypatch.setattr(visuals, "settings", config)
    monkeypatch.setattr(
        "mcp_docs.extraction.extractor.extract_pdf",
        lambda _: ExtractedContent(
            text="", title=None, page_count=1, word_count=0, unread_pages=[1]
        ),
    )
    ocr = MagicMock(
        return_value=ExtractedContent(text="words " * 20, title=None, page_count=1, word_count=20)
    )
    monkeypatch.setattr("mcp_docs.extraction.ocr.extract_scanned_pdf_sync", ocr)
    extracted = ContentExtractor().extract(path)
    assert ocr.call_count == (0 if mode == "visual" else 1)
    doc = store.register(path).model_copy(
        update={"page_count": 1, "word_count": extracted.word_count}
    )
    pages = select_pdf_pages(path, doc, extracted.extraction_method)
    assert pages == ([] if mode == "ocr" else [1])


@pytest.mark.usefixtures("embedding_generation")
async def test_image_backfill_search_and_delete(store, image_path, tmp_path, monkeypatch):
    from vector_core import HybridSearcher, QdrantStorage

    from mcp_docs.models import ExtractionStatus
    from mcp_docs.ops._common import Deps
    from mcp_docs.ops.documents import delete_document
    from mcp_docs.search.engine import DocumentSearchEngine
    from tests.memory import MemoryClient

    storage = QdrantStorage(url="http://isolated.invalid", embedding_dim=2)
    storage._client = MemoryClient()
    embedder = MagicMock(media_preprocessing={})
    embedder.supports_modality.return_value = True
    embedder.embed_multimodal_single_cached = AsyncMock(return_value=[1.0, 0.0])
    embedder.embed_single_cached = AsyncMock(return_value=[1.0, 0.0])
    vocab = MagicMock()
    vocab.vectorize_document.return_value = SparseVector(indices=[1], values=[1.0])
    vocab.vectorize_query.return_value = SparseVector(indices=[1], values=[1.0])
    indexer = DocumentIndexer(store, storage, embedder, vocab, "images")
    indexer.ensure_collection = AsyncMock()
    monkeypatch.setattr(
        "mcp_docs.indexing.indexer.media_store", lambda: MediaStore(tmp_path / "media")
    )
    doc = store.register(image_path)
    store.update(doc.id, extraction_status=ExtractionStatus.INDEXED)
    try:
        await storage.create_collection("images", dense_dim=2)
        assert (await indexer.index_all_visuals())["pages"] == 1
        assert (await indexer.index_all_visuals())["pages"] == 0
        assert (await indexer.index_all_visuals(force=True))["pages"] == 1
        assert embedder.embed_multimodal_single_cached.await_count == 2
        engine = DocumentSearchEngine(storage, embedder, vocab, "images")
        engine._searcher = HybridSearcher(storage, dense_weight=1.0, sparse_weight=0.0)
        (hit,) = await engine.search("picture", modality="visual")
        assert hit.point_type == "doc_image" and hit.page_number == 1
        assert hit.content == image_path.name
        assert hit.media_sha256 == store.get_visual(doc.id, 1).media_sha256
        deps = Deps(
            get_document_store=lambda: store,
            get_document_indexer=AsyncMock(return_value=indexer),
            get_integrity_manager=MagicMock(),
        )
        assert (await delete_document(str(doc.id), deps=deps))["success"]
        assert store.count_visuals() == {"documents": 0, "pages": 0}
        assert not await engine.search("picture", modality="visual")
    finally:
        await storage.close()
