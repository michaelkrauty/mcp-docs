"""Which page of a PDF a result is from, also for PDFs that an older release indexed."""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from vector_core import QdrantStorage
from vector_core.embeddings.sparse import SparseVector
from vector_core.storage.models import Filter, PointIdsList

from mcp_docs.extraction import extract_content, ocr
from mcp_docs.extraction.markitdown_extractor import extract_text_markitdown
from mcp_docs.extraction.ocr import _OCRProgress
from mcp_docs.extraction.pdf import update_text
from mcp_docs.indexing.indexer import DocumentIndexer, _join_passages
from mcp_docs.models import ExtractedContent, ExtractionError, ExtractionStatus
from mcp_docs.search.engine import DocumentSearchEngine, _content_fields
from mcp_docs.settings import settings
from tests.memory import MemoryClient
from tests.test_full_coverage import PassageEmbedder, canonical_payload
from tests.test_pdf import annotate, comment, field, hide_page, prose, write_pdf

pytestmark = pytest.mark.usefixtures("embedding_generation")


def test_results_name_the_page_of_the_match():
    text = "Apple " * 500 + "\n\n" + "Banana " * 500 + "needle " + "Cherry " * 500
    starts = [0, text.index("Banana"), text.index("Cherry")]
    payload = {"content": text, "char_start": 0, "page_starts": starts}
    assert _content_fields(payload)["page_number"] == 1
    assert _content_fields(payload, "needle")["page_number"] == 2
    assert _content_fields(payload, "Cherry", full=True)["page_number"] == 3
    # A later passage, whose first word is on another page than the space before it
    later = {**payload, "content": text[starts[1] - 2 :], "char_start": starts[1] - 2}
    assert _content_fields(later)["page_number"] == 2
    fragment = canonical_payload(text, 7, char_start=starts[2]) | {"page_starts": starts}
    assert _content_fields(fragment)["page_number"] == 3
    for unknown in ({"page_starts": []}, {"page_starts": None}, {}):
        assert _content_fields({"content": text, "char_start": 0} | unknown)["page_number"] is None
    assert _content_fields({"page_number": 4, "type": "doc_page"})["page_number"] == 4


@pytest.fixture
async def index(document_store):
    storage = QdrantStorage(url="http://isolated.invalid", embedding_dim=2)
    storage._client = MemoryClient()
    await storage.create_collection("pages", dense_dim=2)
    vocab = MagicMock()
    vocab.tokenize.return_value = []
    vocab.vectorize_document.side_effect = lambda _: SparseVector(indices=[], values=[])
    vocab.vectorize_query.side_effect = lambda _: SparseVector(indices=[], values=[])
    embedder = PassageEmbedder()
    embedder.embed_all = AsyncMock(side_effect=embedder.embed_all)
    indexer = DocumentIndexer(document_store, storage, embedder, vocab, "pages")
    yield indexer
    await storage.close()


async def older(index, path, text: str, page_count: int):
    """Index a PDF like a release that does not know its pages."""
    store = index.document_store
    document = store.register(path)
    store.update(
        document.id,
        page_count=page_count,
        word_count=len(text.split()),
        extraction_status=ExtractionStatus.EXTRACTED,
    )
    await index.index_document(document.id, text)
    index.embedder.embed_all.reset_mock()
    return store.read(document.id)


async def stored_text(index, document) -> str | None:
    return _join_passages(await index._text_payloads(document.id))


async def test_index_all_numbers_pages_without_embedding(index, tmp_path):
    path = write_pdf(
        tmp_path / "a.pdf", *[prose(name) * 3 for name in ("Apple", "Pear", "stellar")]
    )
    content = extract_content(path)
    document = await older(index, path, content.text, 3)
    result = await index.index_all()
    assert (result["page_numbers_added"], result["indexed"]) == (1, 0)
    index.embedder.embed_all.assert_not_awaited()
    points = await index.storage.scroll_points("pages", max_results=0)
    assert len(points) > 3 and all(p["page_starts"] == content.page_starts for p in points)
    assert "page_numbers_added" not in await index.index_all()

    engine = DocumentSearchEngine(index.storage, index.embedder, index.global_vocab, "pages")
    results = await engine.search("stellar", limit=1)
    assert [result.to_dict()["page_number"] for result in results] == [3]
    start = content.text.index("Pear")
    assert (await engine.read_text(document.id, start))[3] == 2
    assert (await engine.get_document_chunks(document.id))[0][0]["page_number"] == 1


async def test_index_all_adds_what_an_older_release_missed(index, tmp_path):
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"), prose("Banana"))
    plain = extract_content(path)
    annotate(path, 1, comment("Seen by nobody"))
    content = extract_content(path)
    document = await older(index, path, plain.text, 2)
    result = await index.index_all()
    assert result["page_numbers_added"] == 1
    assert await stored_text(index, document) == content.text != plain.text
    points = await index.storage.scroll_points("pages", max_results=0)
    assert all(point["page_starts"] == content.page_starts for point in points)
    assert "page_numbers_added" not in await index.index_all()


async def test_index_all_reads_a_pdf_again_whose_pages_were_missing(index, tmp_path):
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"), prose("Banana"), prose("Cherry"))
    hide_page(path, 2)
    document = await older(index, path, extract_text_markitdown(path), 3)
    result = await index.index_all()
    assert (result["indexed"], result.get("page_numbers_added")) == (1, None)
    assert await stored_text(index, document) == extract_content(path).text
    assert (await index.index_all())["skipped"] is True


async def test_a_pdf_without_text_gets_what_can_be_read_now(index, tmp_path):
    """Only its summary and images were in the index."""
    path = annotate(write_pdf(tmp_path / "a.pdf", []), 1, comment("Seen by nobody"))
    document = await older(index, path, "", 1)
    assert await stored_text(index, document) == ""
    assert (await index.index_all())["page_numbers_added"] == 1
    assert await stored_text(index, document) == "Seen by nobody"
    assert (await index.index_all())["skipped"] is True


async def test_a_scan_with_form_fields_is_indexed_without_ocr(index, tmp_path):
    """Neither OCR nor page images are available."""
    path = write_pdf(tmp_path / "a.pdf", [], [])
    with pytest.raises(ExtractionError, match="No text could be extracted"):
        extract_content(path)
    document = index.document_store.register(annotate(path, 2, field("Name", "Jane Roe")))
    index.document_store.update(document.id, extraction_status=ExtractionStatus.EXTRACTED)
    assert (await index.index_all())["indexed"] == 1
    payloads = await index._text_payloads(document.id)
    assert [(p["content"], p["page_starts"]) for p in payloads] == [("Name: Jane Roe", [0, 0])]
    assert index.document_store.read(document.id).word_count == 3


@pytest.mark.parametrize("gone", [True, False])
async def test_a_pdf_that_is_gone_or_changed_is_completed_later(index, tmp_path, gone):
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"), prose("Banana"))
    plain = extract_content(path)
    annotate(path, 1, comment("Seen by nobody"))
    document = await older(index, path, plain.text, 2)
    data = path.read_bytes()
    path.unlink() if gone else path.write_bytes(data + b"\n")
    for _ in range(2):
        result = await index.index_all()
        assert [source["path"] for source in result["unavailable_sources"]] == [str(path)]
        assert (result["indexed"], result.get("page_numbers_added")) == (0, None)
        points = await index.storage.scroll_points("pages", max_results=0)
        assert all(point["page_starts"] == plain.page_starts for point in points)
    assert index.document_store.read(document.id) == document
    index.embedder.embed_all.assert_not_awaited()
    path.write_bytes(data)
    assert "unavailable_sources" not in await index.index_all()
    assert await stored_text(index, document) == extract_content(path).text


@pytest.mark.parametrize("stage", ["update_text", "update_payload"])
async def test_index_all_reports_a_pdf_that_it_could_not_complete(
    index, tmp_path, monkeypatch, stage
):
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"))
    await older(index, path, extract_content(path).text, 1)
    with monkeypatch.context() as patched:
        if stage == "update_text":
            late = MagicMock(side_effect=OSError("late"))
            patched.setattr("mcp_docs.indexing.indexer.update_text", late)
        else:
            patched.setattr(index.storage, stage, AsyncMock(side_effect=TimeoutError("late")))
        assert (await index.index_all())["errors"] == ["a.pdf: late"]
    result = await index.index_all()
    assert (result["page_numbers_added"], result.get("errors")) == (1, None)


SCAN = "Certified statement of every item in the shipment, signed by the manager of the warehouse"


async def test_an_interrupted_upgrade_keeps_text_from_ocr(index, tmp_path, monkeypatch):
    """What could be extracted now is only the comment and a stamp."""
    path = annotate(write_pdf(tmp_path / "a.pdf", [(50, 700, "Received")]), 1, comment("Late"))
    document = await older(index, path, SCAN, 1)
    with monkeypatch.context() as patched:
        patched.setattr(
            index.storage, "update_payload", AsyncMock(side_effect=TimeoutError("late"))
        )
        errors = (await index.index_all())["errors"]
    assert len(errors) == 2 and "former text is kept" in errors[1]
    assert await stored_text(index, document) == SCAN
    assert "former text is kept" in (await index.index_all())["errors"][0]
    assert await stored_text(index, document) == SCAN
    # With OCR, or its cache, it is completed.
    result = _OCRProgress(1, pages={1: SCAN}).to_result(exhausted=False)
    monkeypatch.setattr(ocr, "_load_from_cache", lambda key: result)
    assert (await index.index_all())["indexed"] == 1
    assert await stored_text(index, document) == f"Received\n\n{SCAN}\n\nLate"


@pytest.mark.parametrize("more", ["", " and stamped"])
async def test_passages_without_offsets_are_extracted_again(index, tmp_path, monkeypatch, more):
    """The first releases have not recorded where passages begin, and left out some text."""
    lines = [f"Item {number} was delivered" for number in range(8)]
    path = write_pdf(tmp_path / "a.pdf", *([(50, 700, line)] for line in lines))
    text = extract_content(path).text
    monkeypatch.setattr(settings, "max_chunk_chars", 90)
    monkeypatch.setattr(settings, "chunk_overlap_chars", 30)
    document = await older(index, path, text.replace(lines[4], lines[4] + more), 8)
    client = await index.storage.get_client()
    await client.delete_payload("pages", ["char_start", "char_end", "source_layout"], Filter())
    former = [payload["content"] for payload in await index._text_payloads(document.id)]
    assert len(former) > 2 and sum(map(len, former)) > len(text) + 30
    result = await index.index_all()
    if more:  # It is from OCR, which is not available now.
        assert result["indexed"] == 0 and "former text is kept" in result["errors"][0]
        payloads = await index._text_payloads(document.id)
        assert [payload["content"] for payload in payloads] == former
    else:
        assert result["indexed"] == 1
        assert await stored_text(index, document) == text


async def test_text_with_a_gap_is_extracted_again(index, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "max_chunk_chars", 300)
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"), prose("Banana"))
    content = extract_content(path)
    document = await older(index, path, content.text, 2)
    client = await index.storage.get_client()
    engine = DocumentSearchEngine(index.storage, index.embedder, index.global_vocab, "pages")
    places = await engine._chunk_places(document.id)
    assert len(places) > 3
    await client.delete("pages", points_selector=PointIdsList(points=[places[1][0]]))
    assert await stored_text(index, document) is None
    assert (await index.index_all())["indexed"] == 1
    assert await stored_text(index, document) == content.text


@pytest.mark.parametrize("damaged", [False, True])
async def test_a_pdf_that_is_moved_meanwhile_is_completed(index, tmp_path, monkeypatch, damaged):
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"), prose("Banana"), prose("Cherry"))
    text = extract_content(path).text
    if damaged:  # It has to be extracted again.
        hide_page(path, 2)
        text = extract_text_markitdown(path)
    else:
        annotate(path, 2, comment("Banana split"))
    document = await older(index, path, text, 3)
    moved = tmp_path / "b.pdf"

    def move(*args):
        if path.exists():
            path.rename(moved)
            index.document_store.update(document.id, path=str(moved), filename="b.pdf")
            return update_text(moved, *args[1:])
        return update_text(*args)

    monkeypatch.setattr("mcp_docs.indexing.indexer.update_text", move)
    result = await index.index_all()
    assert not result.get("errors")
    assert result["indexed" if damaged else "page_numbers_added"] == 1
    assert await stored_text(index, document) == extract_content(moved).text
    points = await index.storage.scroll_points("pages", max_results=0)
    assert {point["filename"] for point in points} == {"b.pdf"}


async def test_page_numbers_of_others_are_not_replaced(index, tmp_path, monkeypatch):
    """The text alone can tell less than its extraction, such as OCR text that quotes a header."""
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"), prose("Banana"))
    content = extract_content(path)
    await older(index, path, content.text, 2)
    read = index._text_payloads

    async def meanwhile(document_id):
        payloads = await read(document_id)
        monkeypatch.setattr(index, "_text_payloads", read)
        await index.index_document(document_id, content.text, page_starts=[0, 7])
        return payloads

    monkeypatch.setattr(index, "_text_payloads", meanwhile)
    result = await index.index_all()
    assert (result.get("page_numbers_added"), result.get("errors")) == (None, None)
    points = await index.storage.scroll_points("pages", max_results=0)
    assert all(point["page_starts"] == [0, 7] for point in points)


async def test_only_a_loss_of_words_is_refused_without_ocr(index, tmp_path, monkeypatch):
    path = write_pdf(tmp_path / "a.pdf", [(50, 700, "Received")])
    monkeypatch.setattr(settings, "max_chunk_chars", 20)
    monkeypatch.setattr(settings, "chunk_overlap_chars", 10)
    document = await older(index, path, SCAN, 1)
    # Other settings divide the same text into other passages.
    monkeypatch.setattr(settings, "max_chunk_chars", 1000)
    await index.index_document(document.id, f"{SCAN} and a comment", unread_pages=[1])
    late = "Received, with a comment that is longer than everything that OCR has read from the scan"
    with pytest.raises(ExtractionError, match="former text is kept"):
        await index.index_document(document.id, late, unread_pages=[1])
    assert await stored_text(index, document) == f"{SCAN} and a comment"
    # Nobody asks for OCR if only page images are wanted, and it may have read another file.
    await index.index_document(document.id, late)
    index.document_store.update(document.id, content_hash="changed")
    await index.index_document(document.id, "Received", unread_pages=[1])
    assert await stored_text(index, document) == "Received"


@pytest.mark.parametrize(
    "unread", [{"attempts": {2: 9}}, {"page_count": 1}, {"pages": {1: "Approved by Elia", 2: ""}}]
)
async def test_a_page_that_ocr_cannot_read_again_keeps_its_text(
    index, tmp_path, monkeypatch, unread
):
    path = write_pdf(tmp_path / "a.pdf", [(50, 700, "Approved")], [])
    read = _OCRProgress(2, pages={1: "Approved by Ella", 2: "Signed by Jane"})
    document = await older(index, path, read.to_result(exhausted=False).content.text, 2)
    # OCR has read the first page in another way. It has failed for the second one, left it
    # out, or found nothing there.
    progress = _OCRProgress(**{"page_count": 2, "pages": {1: "Approved by Elia"}} | unread)
    result = progress.to_result(exhausted=True)
    monkeypatch.setattr(ocr, "_load_from_cache", lambda key: result)
    assert "former text is kept" in (await index.index_all(force=True))["errors"][0]
    assert "Signed by Jane" in await stored_text(index, document)
    # The first page can change if it is known where the second one begins.
    read.pages[2] = ""
    await older(index, path, read.to_result(exhausted=False).content.text, 2)
    assert (await index.index_all(force=True))["indexed"] == 1
    assert "Approved by Elia" in await stored_text(index, document)


@pytest.mark.parametrize("offsets", [False, True])
async def test_partial_ocr_keeps_a_signature_when_the_old_page_break_is_unknown(
    index, tmp_path, offsets
):
    path = write_pdf(tmp_path / "a.pdf", [], [])
    document = await older(index, path, "Approved\n\nSigned by Jane", 2)
    client = await index.storage.get_client()
    if not offsets:
        await client.delete_payload("pages", ["char_start"], Filter())
    with pytest.raises(ExtractionError, match="former text is kept"):
        await index.index_document(document.id, "Approved", page_starts=[0, 8], unread_pages=[2])
    assert "Signed by Jane" in (await index._text_payloads(document.id))[0]["content"]
    await index.index_document(
        document.id, "Approved today\n\nSigned by Jane", page_starts=[0, 16], unread_pages=[2]
    )
    assert "today" in await stored_text(index, document)


async def test_every_word_from_ocr_counts_but_not_its_page_headers(index, tmp_path):
    read = _OCRProgress(2, pages={1: "Parcel AP489102"}, attempts={2: 9}).to_result(exhausted=True)
    path = write_pdf(tmp_path / "a.pdf", [(50, 700, "Parcel")], [])
    document = await older(index, path, read.content.text, 2)
    with pytest.raises(ExtractionError, match="former text is kept"):
        await index.index_document(document.id, "Parcel", unread_pages=[1])
    await index.index_document(document.id, "Parcel\n\nAP489102", unread_pages=[1])
    assert await stored_text(index, document) == "Parcel\n\nAP489102"


class Turns:
    """Two writers that share a lock like processes do, and stop where a test wants."""

    def __init__(self, monkeypatch):
        lock = asyncio.Lock()

        @asynccontextmanager
        async def exclusive(*args):
            async with lock:
                yield

        monkeypatch.setattr("mcp_docs.embedding.embedding_collection_lock", exclusive)
        self.reached, self.proceed = asyncio.Event(), asyncio.Event()

    async def stop(self):
        self.reached.set()
        await self.proceed.wait()


def second_writer(index) -> DocumentIndexer:
    return DocumentIndexer(
        index.document_store, index.storage, index.embedder, index.global_vocab, "pages"
    )


async def test_a_second_run_leaves_what_the_first_one_has_indexed(index, tmp_path, monkeypatch):
    path = write_pdf(tmp_path / "a.pdf", prose("Apple"))
    document = index.document_store.register(path)
    index.document_store.update(document.id, extraction_status=ExtractionStatus.EXTRACTED)
    turns, second = Turns(monkeypatch), second_writer(index)
    build = second._build_points

    async def wait(*args, **kwargs):
        points = await build(*args, **kwargs)
        await turns.stop()
        return points

    monkeypatch.setattr(second, "_build_points", wait)
    async with asyncio.timeout(30):
        other = asyncio.create_task(second.index_all())
        await turns.reached.wait()
        assert (await index.index_all())["indexed"] == 1
        index.embedder.embed_all.reset_mock()
        turns.proceed.set()
        assert ((await other)["indexed"], (await other)["errors"]) == (0, None)


async def test_index_all_leaves_a_document_to_the_queue(index, tmp_path, monkeypatch):
    """A worker has published better text, and still embeds the images of its pages."""
    path = write_pdf(tmp_path / "a.pdf", [(50, 700, "Receipt")])
    store = index.document_store
    document = store.register(path)
    store.update(document.id, extraction_status=ExtractionStatus.EXTRACTED)
    turns, second = Turns(monkeypatch), second_writer(index)
    build = second._build_points

    async def wait(*args, **kwargs):
        points = await build(*args, **kwargs)
        await turns.stop()
        return points

    monkeypatch.setattr(second, "_build_points", wait)
    async with asyncio.timeout(30):
        other = asyncio.create_task(second.index_all())
        await turns.reached.wait()
        attempt = store.mark_queued(document.id)
        assert attempt and store.claim(document.id, attempt, require_current=True)
        content = ExtractedContent(text=SCAN, title=None, page_count=1, word_count=15)
        extracted = store.complete_extraction(document, attempt, content)
        await index.index_document(document.id, SCAN, mark_indexed=False)
        turns.proceed.set()
        assert (await other)["indexed"] == 0
        store.complete_indexing(extracted, attempt)
    assert await stored_text(index, document) == SCAN
