from __future__ import annotations

import base64
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from vector_core.embeddings.media import MediaStore

from mcp_docs.models import DocumentType, ExtractionStatus
from mcp_docs.ops import documents, indexing
from mcp_docs.ops._common import Deps


@pytest.mark.asyncio
async def test_page_image_from_media_store_cache(tmp_path, monkeypatch):
    from mcp_docs.indexing import visuals

    document_id = uuid4()
    blobs = MediaStore(tmp_path / "media")
    data = b"cached image bytes"
    digest = blobs.put(data)
    document = SimpleNamespace(id=document_id, doc_type=DocumentType.PDF, path="missing.pdf")
    visual = SimpleNamespace(
        media_sha256=digest, mime="image/png", width=12, height=34, content_hash=""
    )
    store = Mock(read=Mock(return_value=document), get_visual=Mock(return_value=visual))
    monkeypatch.setattr(visuals, "media_store", lambda: blobs)

    result = await documents.get_document_page_image(
        str(document_id), 2, deps=Deps(get_document_store=lambda: store)
    )
    assert result == {
        "document_id": str(document_id),
        "page_number": 2,
        "media_sha256": digest,
        "mime": "image/png",
        "width": 12,
        "height": 34,
        "data_base64": base64.b64encode(data).decode(),
    }
    store.get_visual.assert_called_once_with(document_id, 2)


@pytest.mark.asyncio
async def test_page_image_renders_pdf_on_demand(tmp_path, monkeypatch):
    from pypdf import PdfWriter

    from mcp_docs.indexing import visuals

    pytest.importorskip("pdf2image")
    if not shutil.which("pdfinfo") or not shutil.which("pdftoppm"):
        pytest.skip("PDF rendering requires Poppler")

    path = tmp_path / "document.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with path.open("wb") as file:
        writer.write(file)
    document_id = uuid4()
    document = SimpleNamespace(id=document_id, doc_type=DocumentType.PDF, path=str(path))
    store = Mock(read=Mock(return_value=document), get_visual=Mock(return_value=None))
    monkeypatch.setattr(visuals, "media_store", lambda: MediaStore(tmp_path / "media"))
    result = await documents.get_document_page_image(
        str(document_id), deps=Deps(get_document_store=lambda: store)
    )
    assert result["document_id"] == str(document_id)
    assert result["page_number"] == 1
    assert result["mime"].startswith("image/")
    assert result["width"] > 0 and result["height"] > 0
    assert base64.b64decode(result["data_base64"])
    missing = await documents.get_document_page_image(
        str(document_id), 2, deps=Deps(get_document_store=lambda: store)
    )
    assert "error_code" in missing


@pytest.mark.asyncio
@pytest.mark.parametrize("force", [False, True])
async def test_index_visuals_single_and_all(tmp_path, force):
    path = tmp_path / "document.pdf"
    path.touch()
    document_id = uuid4()
    document = SimpleNamespace(
        id=document_id,
        path=str(path),
        doc_type=DocumentType.PDF,
        extraction_status=ExtractionStatus.INDEXED,
    )
    store = Mock(read=Mock(return_value=document))
    indexer = SimpleNamespace(
        supports_images=AsyncMock(return_value=True),
        index_document_visuals=AsyncMock(return_value=3),
        index_all_visuals=AsyncMock(return_value={"success": True, "visuals_indexed": 7}),
    )
    deps = Deps(
        get_document_store=lambda: store, get_document_indexer=AsyncMock(return_value=indexer)
    )
    result = await indexing.index_document_visuals(str(document_id), force=force, deps=deps)
    assert result == {"success": True, "document_id": str(document_id), "visuals_indexed": 3}
    indexer.index_document_visuals.assert_awaited_once_with(document, force=force)
    result = await indexing.index_document_visuals(force=force, deps=deps)
    assert result == {"success": True, "visuals_indexed": 7}
    indexer.index_all_visuals.assert_awaited_once_with(force=force)


def test_visual_migration_and_atomic_replacement(tmp_path):
    import sqlite3

    from mcp_docs.storage.database import DocumentStore, DocumentVisual

    path = tmp_path / "db.sqlite"
    store = DocumentStore(path)
    source = tmp_path / "a.pdf"
    source.write_bytes(b"pdf")
    doc = store.register(source)
    old = DocumentVisual(str(doc.id), 1, "old", "image/png", 1, 1, "indexed", "now")
    store.replace_visuals(doc.id, [old])
    conn = store._get_conn()
    conn.execute("ALTER TABLE document_visuals DROP COLUMN content_hash")
    conn.commit()
    store._init_db()
    store._init_db()
    assert store.get_visual(doc.id, 1).content_hash == ""
    row = DocumentVisual(str(doc.id), 2, "new", "image/png", 1, 1, "indexed", "now", "hash")
    with pytest.raises(sqlite3.IntegrityError):
        store.replace_visuals(doc.id, [row, row])
    assert store.get_visual(doc.id, 1).media_sha256 == "old"
    store.replace_visuals(doc.id, [row])
    assert store.list_visuals(doc.id) == [row]
    assert store.delete_stale_visuals(doc.id, "hash") == 0
    assert store.delete_stale_visuals(doc.id, "other") == 1


def test_revert_to_extracted_guards_hash_and_status(tmp_path):
    from mcp_docs.storage.database import DocumentStore

    store = DocumentStore(tmp_path / "db.sqlite")
    source = tmp_path / "a.pdf"
    source.write_bytes(b"pdf")
    former = store.register(source)
    doc = store.update(former.id, extraction_status=ExtractionStatus.INDEXED)
    assert not store.revert_to_extracted(former, "boom")  # Others have indexed it since.
    former = doc.model_copy(update={"content_hash": "former"})
    assert not store.revert_to_extracted(former, "boom")
    assert store.revert_to_extracted(doc, "boom")
    assert not store.revert_to_extracted(doc, "late")
    reverted = store.read(doc.id)
    assert (reverted.extraction_status, reverted.extraction_error) == ("extracted", "boom")


@pytest.mark.asyncio
@pytest.mark.parametrize("stale", [True, False])
async def test_page_image_renders_when_cache_stale_or_vanished(tmp_path, monkeypatch, stale):
    from mcp_docs.indexing import visuals

    path = tmp_path / "document.pdf"
    path.touch()
    document_id = uuid4()
    document = SimpleNamespace(
        id=document_id, doc_type=DocumentType.PDF, path=str(path), content_hash="current"
    )
    visual = SimpleNamespace(
        media_sha256="cached",
        mime="image/png",
        width=1,
        height=1,
        content_hash="old" if stale else "current",
    )
    store = Mock(read=Mock(return_value=document), get_visual=Mock(return_value=visual))
    blobs = Mock(read_bytes=Mock(side_effect=FileNotFoundError))
    image = SimpleNamespace(
        data=b"rendered", sha256="rendered", mime="image/png", width=2, height=3
    )
    monkeypatch.setattr(visuals, "media_store", lambda: blobs)
    monkeypatch.setattr(visuals, "render_page", lambda document, page: image)
    result = await documents.get_document_page_image(
        str(document_id), deps=Deps(get_document_store=lambda: store)
    )
    assert result["media_sha256"] == "rendered"
    assert blobs.read_bytes.call_count == (0 if stale else 1)
