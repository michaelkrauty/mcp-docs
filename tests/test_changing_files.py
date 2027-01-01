"""Files that change, move and vanish while their documents are registered and processed."""

import asyncio
import shutil
import threading
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import anyio
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from vector_core import GlobalVocabulary
from vector_core.errors import CircuitBreakerOpenError

from mcp_docs.extraction import ContentExtractor
from mcp_docs.extraction.ocr import IncompleteOCRError
from mcp_docs.models import DocumentStatus, ExtractionStatus
from mcp_docs.ops import documents, indexing, roots
from mcp_docs.ops._common import Deps
from mcp_docs.processing import DocumentProcessor
from mcp_docs.scanning import DocumentScanner
from mcp_docs.storage.database import DocumentStore, compute_file_hash
from tests.test_vocabulary_accounting import DOCS_CODEBASE_ID, _doc_freq, _make_indexer

pytestmark = pytest.mark.usefixtures("embedding_generation")


class World:
    """A directory, its documents and their index, of which only the backends are not real."""

    def __init__(self, base: Path) -> None:
        self.root = base / "root"
        self.root.mkdir()
        self.store = DocumentStore(db_path=base / "documents.db")
        self.vocab = GlobalVocabulary(db_path=base / "vocabulary.db")
        self.indexer, self.storage = _make_indexer(self.store, self.vocab)
        self.indexer.ensure_collection = AsyncMock()
        self.results = []
        self.processor = DocumentProcessor(
            self.store, max_workers=1, indexer=self.indexer, on_complete=self.results.append
        )
        self.deps = Deps(
            get_document_store=lambda: self.store,
            get_document_processor=AsyncMock(return_value=self.processor),
            get_document_indexer=AsyncMock(return_value=self.indexer),
            get_document_scanner=AsyncMock(return_value=DocumentScanner(self.store)),
            get_integrity_manager=lambda: self.integrity,
        )
        self.integrity = MagicMock()
        self.integrity.mark_document_deleted.return_value = 0
        self.store.add_root(str(self.root))

    def write(self, name: str, text: str) -> Path:
        path = self.root / name
        path.write_text(text)
        return path

    async def register(self, name: str) -> dict:
        return await documents.register_document(str(self.root / name), deps=self.deps)

    async def scan(self, root: str = "") -> dict:
        result = await roots.scan_document_root(str(self.root / root), deps=self.deps)
        assert not result["errors"], result["errors"]
        return {
            key: result[f"files_{key}"]
            for key in ("new", "modified", "relocated", "deleted")
            if result[f"files_{key}"]
        }

    async def process(self) -> None:
        await self.processor.start()
        await asyncio.wait_for(self.processor.queue.join(), timeout=60)
        await self.processor.stop()

    def present(self) -> list[tuple[str, str, str]]:
        """Path, content hash and state of each document that is not deleted."""
        return [
            (document.path, document.content_hash, document.extraction_status)
            for document in self.store.iter_all()
            if document.status != DocumentStatus.DELETED
        ]

    def index(self) -> dict[str, str]:
        """The indexed texts and the file each is found under, none of them twice."""
        payloads = [point.payload for point in self.storage.points.values()]
        chunks = [payload for payload in payloads if payload["type"] == "doc_chunk"]
        found = {payload["content"]: payload["filename"] for payload in chunks}
        assert len(found) == len(chunks)
        return found

    def check_counts(self) -> None:
        """The vocabulary counts exactly the documents that have points."""
        points = [point.payload for point in self.storage.points.values()]
        summaries = [payload for payload in points if payload["type"] == "document"]
        assert self.vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == len(summaries)
        for payload in points:
            if payload["type"] == "doc_chunk":
                assert _doc_freq(self.vocab, payload["content"]) == 1


class Gate:
    """Holds a worker up at some point, until it may go on."""

    def __init__(self) -> None:
        self.reached, self.opened = threading.Event(), threading.Event()

    def __call__(self) -> None:
        self.reached.set()
        assert self.opened.wait(60)


@pytest.fixture
def world(tmp_path):
    world = World(tmp_path)
    yield world
    world.store.close()


async def test_files_with_one_content_are_processed_once(world) -> None:
    for name in ("a.txt", "b.txt"):
        world.write(name, "same")
    assert await world.scan() == {"new": 1}
    assert world.processor.queue.qsize() == 1
    await world.process()
    assert world.index().keys() == {"same"}
    # The document does not move from one to the other with every scan.
    before = world.index()
    assert await world.scan() == {} and world.processor.queue.empty()
    assert world.index() == before


async def test_file_in_two_roots_is_processed_once(world) -> None:
    (world.root / "sub").mkdir()
    world.write("sub/a.txt", "one")
    world.store.add_root(str(world.root / "sub"))
    await roots.scan_all_roots(deps=world.deps)
    assert world.processor.queue.qsize() == 1


@pytest.mark.parametrize("failure", ["error", "cancelled", "not deleted"])
async def test_former_content_is_retired_despite_a_failure(world, monkeypatch, failure) -> None:
    """The next registration completes it, or the old text would stay searchable for good."""
    world.write("a.txt", "old")
    world.write("b.txt", "new")
    former = await world.register("a.txt")
    await world.register("b.txt")
    await world.process()
    world.write("a.txt", "new")
    with monkeypatch.context() as context:
        if failure == "cancelled":

            @asynccontextmanager
            async def taken(storage, name):
                await asyncio.sleep(10)
                yield

            context.setattr("mcp_docs.embedding.embedding_collection_lock", taken)
            with anyio.move_on_after(0.05) as request:
                await world.register("a.txt")
            assert request.cancelled_caught
        elif failure == "error":
            context.setattr(world.indexer, "_ensure_components", AsyncMock(side_effect=OSError))
            with pytest.raises(OSError):
                await world.register("a.txt")
        else:
            offline = AsyncMock(side_effect=OSError("offline"))
            context.setattr(world.storage, "delete_by_filter", offline)
            assert "former content" in (await world.register("a.txt"))["message"]
    assert "old" in world.index()
    await world.register("a.txt")
    assert world.index() == {"new": "a.txt"}
    assert world.store.read(UUID(former["id"])).status == DocumentStatus.DELETED
    world.check_counts()


async def test_failed_removal_from_the_index_is_reported_and_retried(world, monkeypatch) -> None:
    path = world.write("a.txt", "one")
    world.write("b.txt", "two")
    await world.scan()
    await world.process()
    path.unlink()
    with monkeypatch.context() as context:
        context.setattr(world.storage, "delete_by_filter", AsyncMock(side_effect=OSError))
        with pytest.raises(AssertionError, match="Could not remove"):
            await world.scan()
    assert world.index() == {"one": "a.txt", "two": "b.txt"} and len(world.present()) == 2
    assert await world.scan() == {"deleted": 1}
    assert world.index() == {"two": "b.txt"}
    world.check_counts()


@pytest.mark.parametrize("text", ["new", "old"])
async def test_file_returns_while_a_scan_deletes_its_document(world, text) -> None:
    """The scan did not find it before, but the registration is newer."""
    path = world.write("a.txt", "old")
    await world.scan()
    await world.process()
    path.unlink()
    delete, returned = world.indexer.delete_document_index, []

    async def return_first(document_id):
        if not returned:
            world.write("a.txt", text)
            returned.append(await world.register("a.txt"))
        await delete(document_id)

    world.indexer.delete_document_index = return_first
    await world.scan()
    assert returned
    await world.process()
    assert world.index() == {text: "a.txt"}
    assert world.present() == [(str(path), compute_file_hash(path), "indexed")]
    assert await world.scan() == {} and world.processor.queue.empty()
    world.check_counts()


async def test_scan_does_not_retire_a_document_registered_anew_meanwhile(world) -> None:
    """It found a text that had another document before, but the registration is newer."""
    world.write("a.txt", "old")
    former = world.write("b.txt", "new")
    await world.scan()
    await world.process()
    former.rename(world.root / "a.txt")
    delete, registered = world.indexer.delete_document_index, []

    async def register_first(document_id):
        if not registered:
            world.write("a.txt", "newest")
            registered.append(await world.register("a.txt"))
        await delete(document_id)

    world.indexer.delete_document_index = register_first
    assert await world.scan() == {"relocated": 1}
    await world.process()
    document = world.store.read(UUID(registered[0]["id"]))
    assert (document.status, document.extraction_status) == ("modified", "indexed")
    assert world.index()["newest"] == "a.txt"
    assert await world.scan() == {"deleted": 1}
    assert world.index() == {"newest": "a.txt"}
    world.check_counts()


async def test_retired_document_is_not_indexed_from_the_queue(world) -> None:
    world.write("b.txt", "new")
    await world.register("b.txt")
    await world.process()
    world.write("a.txt", "old")
    former = await world.register("a.txt")
    world.write("a.txt", "new")
    await world.register("a.txt")
    await world.process()
    assert world.index() == {"new": "a.txt"}
    assert world.store.read(UUID(former["id"])).status == DocumentStatus.DELETED
    world.check_counts()


@pytest.mark.parametrize("change", ["deleted", "changed"])
async def test_file_changes_while_it_is_extracted(world, change) -> None:
    path = world.write("a.txt", "old")
    extracted, resume = threading.Event(), threading.Event()
    extract = ContentExtractor().extract

    def slow(path):
        content = extract(path)
        if content.text == "old":
            extracted.set()
            assert resume.wait(60)
        return content

    world.processor.extractor = MagicMock(extract=slow)
    await world.scan()
    processing = asyncio.create_task(world.process())
    assert await asyncio.to_thread(extracted.wait, 60)
    if change == "deleted":
        path.unlink()
    else:
        world.write("a.txt", "new")
    await world.scan()
    resume.set()
    await processing
    assert world.index() == ({} if change == "deleted" else {"new": "a.txt"})
    world.check_counts()


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("stage", ["hash", "extract", "embed"])
async def test_late_worker_leaves_a_newer_registration_alone(
    world, monkeypatch, stage, workers
) -> None:
    """It holds the second version when the third is registered, and maybe even indexed."""
    path = world.write("a.txt", "first")
    await world.register("a.txt")
    world.write("a.txt", "second")  # Only the worker notices.
    gate = Gate()
    extract, embed = ContentExtractor().extract, world.indexer.embedder.embed_all

    def slow_hash(path):
        content_hash = compute_file_hash(path)
        if stage == "hash" and path.read_text() == "second":
            gate()
        return content_hash

    def slow_extract(path):
        content = extract(path)
        if stage == "extract" and content.text == "second":
            gate()
        return content

    async def slow_embed(texts, **kwargs):
        if stage == "embed" and "second" in texts:
            await asyncio.to_thread(gate)
        return await embed(texts, **kwargs)

    monkeypatch.setattr("mcp_docs.processing.queue.compute_file_hash", slow_hash)
    world.processor.extractor = MagicMock(extract=slow_extract)
    world.indexer.embedder.embed_all = slow_embed
    world.processor.max_workers = workers
    await world.processor.start()
    assert await asyncio.to_thread(gate.reached.wait, 60)
    world.write("a.txt", "third")
    await world.register("a.txt")
    async with asyncio.timeout(60):
        while workers == 2 and not world.results:  # The other one is faster.
            await asyncio.sleep(0.01)
    gate.opened.set()
    await world.process()
    expected = ["skipped", "completed"] if workers == 1 else ["completed", "skipped"]
    assert [result.status.value for result in world.results] == expected
    assert world.present() == [(str(path), compute_file_hash(path), "indexed")]
    assert world.index() == {"third": "a.txt"}
    assert await world.scan() == {} and world.processor.queue.empty()
    world.check_counts()


@pytest.mark.parametrize("undone", [False, True])
async def test_file_changes_right_before_it_is_read(world, undone) -> None:
    """If its text counted as the content before, no scan would find out."""
    path = world.write("a.txt", "old")
    await world.scan()
    changes = ["new"]

    def change_first(path):
        former = path.read_text()
        for text in changes:
            path.write_text(text)
        content = ContentExtractor().extract(path)
        if changes and undone:
            path.write_text(former)
        changes.clear()
        return content

    world.processor.extractor = MagicMock(extract=change_first)
    await world.process()
    assert world.index() == {"old" if undone else "new": "a.txt"}
    assert world.present() == [(str(path), compute_file_hash(path), "indexed")]
    world.check_counts()


async def test_file_that_was_missing_is_there_with_another_text_for_a_moment(world) -> None:
    path = world.write("a.txt", "old")
    await world.scan()
    path.unlink()
    texts = ["new", "old"]

    def appear(path):
        if texts:
            path.write_text(texts.pop(0))
        content = ContentExtractor().extract(path)
        if texts:
            path.unlink()
        return content

    embed = world.indexer.embedder.embed_all

    async def restore_first(texts, **kwargs):
        path.write_text("old")
        return await embed(texts, **kwargs)

    world.processor.extractor = MagicMock(extract=appear)
    world.indexer.embedder.embed_all = restore_first
    await world.process()
    assert world.index() == {"old": "a.txt"}
    assert world.present() == [(str(path), compute_file_hash(path), "indexed")]


async def test_file_changes_while_it_is_embedded(world) -> None:
    path = world.write("a.txt", "old")
    embed = world.indexer.embedder.embed_all

    async def change_first(texts, **kwargs):
        if "old" in texts:
            path.write_text("new")
        return await embed(texts, **kwargs)

    world.indexer.embedder.embed_all = change_first
    await world.scan()
    await world.process()
    assert world.index() == {"new": "a.txt"}
    assert world.present() == [(str(path), compute_file_hash(path), "indexed")]
    world.check_counts()


async def test_file_that_changes_all_the_time_is_indexed_as_it_was_read(world) -> None:
    """A log would never be, if it had to stay the same until it is embedded."""
    path = world.write("log.txt", "start")
    embed = world.indexer.embedder.embed_all

    async def append(texts, **kwargs):
        with path.open("a") as log:
            log.write(" more")
        return await embed(texts, **kwargs)

    world.indexer.embedder.embed_all = append
    await world.scan()
    await world.process()
    ((_, content_hash, status),) = world.present()
    (text,) = world.index()
    assert (status, content_hash) == ("indexed", sha256(text.encode()).hexdigest())
    assert await world.scan() == {"modified": 1}


@pytest.mark.parametrize("change", ["moved", "replaced"])
async def test_failure_with_a_file_that_is_no_longer_there_does_not_count(world, change) -> None:
    """A scan has already found the file elsewhere, so no later one would try again."""
    path = world.write("a.txt", "one")
    await world.scan()
    gate = Gate()

    def fail_first(path):
        if not gate.reached.is_set():
            gate()
            raise ValueError("no such file, or half of one")
        return ContentExtractor().extract(path)

    world.processor.extractor = MagicMock(extract=fail_first)
    processing = asyncio.create_task(world.process())
    assert await asyncio.to_thread(gate.reached.wait, 60)
    if change == "moved":
        path = path.rename(path.with_name("b.txt"))
        assert await world.scan() == {"relocated": 1}
    else:
        path.write_text("two")
    gate.opened.set()
    await processing
    assert world.present() == [(str(path), compute_file_hash(path), "indexed")]
    assert world.index() == {path.read_text(): path.name}
    world.check_counts()


async def test_file_that_keeps_changing_is_left_for_later(world) -> None:
    path = world.write("log.txt", "start")

    def extract(path):
        content = ContentExtractor().extract(path)
        with path.open("a") as log:
            log.write(" more")
        return content

    world.processor.extractor = MagicMock(extract=extract)
    await world.register("log.txt")
    await world.process()
    (result,) = world.results
    assert result.status == "failed" and "keeps changing" in result.error
    waiting = world.store.get_by_path(str(path))
    assert (waiting.extraction_status, waiting.extraction_error) == ("queued", result.error)
    assert not world.index()
    # Also if it has not been touched since.
    world.store.update(waiting.id, content_hash=compute_file_hash(path))
    world.processor.extractor = ContentExtractor()
    await world.scan()
    await world.process()
    assert world.index() == {path.read_text(): "log.txt"}


async def test_file_changes_while_it_waits(world) -> None:
    """Its text must not count as the content that it was registered with."""
    path = world.write("a.txt", "old")
    await world.scan()
    shutil.copyfile(path, path.with_name("b.txt"))
    world.write("a.txt", "new")
    await world.process()
    assert world.index() == {"new": "a.txt"}
    assert await world.scan() == {"new": 1}
    await world.process()
    assert world.index() == {"new": "a.txt", "old": "b.txt"}
    # Back to what it was before the scan
    world.write("a.txt", "newer")
    await world.scan()
    world.write("a.txt", "newest")
    await world.process()
    world.write("a.txt", "newer")
    await world.scan()
    await world.process()
    assert world.index() == {"newer": "a.txt", "old": "b.txt"}
    world.check_counts()


async def test_file_becomes_a_copy_while_it_waits(world) -> None:
    world.write("a.txt", "one")
    world.write("b.txt", "two")
    await world.scan()
    await world.process()
    world.write("a.txt", "three")
    await world.scan()
    world.write("a.txt", "two")
    await world.process()
    assert world.index() == {"two": "b.txt"}
    assert world.results[-1].status == "skipped"
    assert await world.scan() == {}
    world.check_counts()


async def _takeover(world, former: str) -> Path:
    """Let a file that waits with a new text get the one that another file had."""
    a, b = world.write("a.txt", "one"), world.write("b.txt", "two")
    await world.scan()
    await world.process()
    world.write("a.txt", "three")
    if former == "deleted":
        b.unlink()
        assert await world.scan() == {"modified": 1, "deleted": 1}
        world.write("a.txt", "two")
    else:
        assert await world.scan() == {"modified": 1}
        b.rename(a)
    return a


@pytest.mark.parametrize("former", ["deleted", "moved"])
async def test_waiting_file_takes_over_the_content_of_another(world, former) -> None:
    """The document of that content goes on under its name, instead of none at all."""
    path = await _takeover(world, former)
    await world.process()
    assert world.index() == {"two": "a.txt"}
    assert world.present() == [(str(path), compute_file_hash(path), "indexed")]
    assert await world.scan() == {} and world.processor.queue.empty()
    world.check_counts()


@pytest.mark.parametrize("walk", [["a.txt", "b.txt"], ["b.txt", "a.txt"]])
@pytest.mark.parametrize("notice", ["queue", "scan", "register"])
@pytest.mark.parametrize("change", ["copy", "swap"])
async def test_files_that_change_together_keep_a_document_each(
    world, monkeypatch, change, notice, walk
) -> None:
    """A file is backed up and then edited, for example, or takes the name of the other one."""
    monkeypatch.setattr("os.walk", lambda *_, **__: [(str(world.root), [], walk)])
    a, b = world.write("a.txt", "one"), world.write("b.txt", "two")
    await world.scan()
    if notice != "queue":
        await world.process()
    before = {document.path: document.id for document in world.store.iter_all()}
    b.write_text("one")
    a.write_text("three" if change == "copy" else "two")
    if notice == "scan":
        await world.scan()
    elif notice == "register":
        await world.register("b.txt")
    await world.process()
    assert world.index() == {a.read_text(): "a.txt", b.read_text(): "b.txt"}
    assert sorted(world.present()) == [
        (str(path), compute_file_hash(path), "indexed") for path in (a, b)
    ]
    if change == "copy":  # Its document does not move with the former content.
        assert {document.path: document.id for document in world.store.iter_all()} == before
    assert await world.scan() == {} and world.processor.queue.empty()
    world.check_counts()


async def test_copy_of_an_unfinished_file_is_not_left_out(world) -> None:
    """It can only be found under the name of the other file once that is indexed."""
    other = world.root.parent / "other.txt"
    other.write_text("one")
    await world.register("../other.txt")
    other.unlink()
    await world.process()
    assert world.results[-1].status == "failed"
    shutil.copyfile(world.write("a.txt", "one"), other)
    assert await world.scan() == {}
    await world.process()
    assert world.index() == {"one": "other.txt"}


@pytest.mark.parametrize("place", ["ignored", "linked"])
async def test_copy_takes_over_from_a_file_that_scans_do_not_see(world, place) -> None:
    """Earlier releases may have registered the other one, which is then given up."""
    world.write("a.txt", "one")
    await world.scan()
    await world.process()
    if place == "ignored":
        unseen = world.root / "node_modules"
        unseen.mkdir()
        shutil.copyfile(world.root / "a.txt", unseen / "a.txt")
    else:
        (world.root / "sub").mkdir()
        (world.root / "a.txt").rename(world.root / "sub" / "a.txt")
        unseen = world.root / "former"
        unseen.symlink_to(world.root / "sub")
    (document,) = world.store.iter_all()
    world.store.update(document.id, path=str(unseen / "a.txt"))
    assert await world.scan() == {"relocated": 1}
    path = world.root / ("a.txt" if place == "ignored" else "sub/a.txt")
    assert world.present() == [(str(path), document.content_hash, "indexed")]
    assert world.index() == {"one": "a.txt"}
    assert await world.scan() == {}


async def test_scans_leave_out_excluded_files(world, monkeypatch) -> None:
    """Also those that are registered already, but not those that are added by name."""
    (world.root / "drafts").mkdir()
    world.write("a.txt", "one")
    world.write("drafts/b.txt", "two")
    await world.scan()
    await world.process()
    assert world.index() == {"one": "a.txt", "two": "b.txt"}
    monkeypatch.setattr("mcp_docs.scanning.scanner.settings.scan_exclude", ["drafts/*"])
    assert await world.scan() == {"deleted": 1}
    assert world.index() == {"one": "a.txt"} and await world.scan() == {}
    await world.register("drafts/b.txt")
    await world.process()
    assert await world.scan() == {}
    assert world.index() == {"one": "a.txt", "two": "b.txt"}


async def test_registered_copy_takes_the_document_over(world) -> None:
    """A scan leaves it where it is, but this was asked for by name."""
    world.write("a.txt", "one")
    first = await world.register("a.txt")
    await world.process()
    world.write("b.txt", "one")
    assert await world.scan() == {} and world.index() == {"one": "a.txt"}
    second = await world.register("b.txt")
    assert (second["id"], second["already_registered"]) == (first["id"], True)
    assert world.index() == {"one": "b.txt"} and len(world.present()) == 1
    assert "same content" in second["notes"][0] and first["path"] in second["notes"][0]
    assert await world.scan() == {}
    # A moved file is no copy.
    (world.root / "b.txt").rename(world.root / "c.txt")
    (world.root / "a.txt").unlink()
    assert "notes" not in await world.register("c.txt")


async def test_removal_of_a_file_that_a_scan_finds_again_says_so(world, tmp_path) -> None:
    world.write("a.txt", "one")
    await world.scan()
    removed = await documents.delete_document(str(world.root / "a.txt"), deps=world.deps)
    assert str(world.root) in removed["notes"][0] and "scan" in removed["notes"][0]
    assert await world.scan() == {"new": 1}
    outside = tmp_path / "b.txt"
    outside.write_text("two")
    await documents.register_document(str(outside), deps=world.deps)
    assert "notes" not in await documents.delete_document(str(outside), deps=world.deps)


class Killed(BaseException):
    """Stands for the end of the process, after which nothing is cleaned up."""


@pytest.mark.parametrize("command", ["rm", "index", "index --all"])
async def test_killed_command_leaves_a_document_that_is_completed(
    world, monkeypatch, command
) -> None:
    path = world.write("a.txt", "one")
    await world.scan()
    await world.process()
    with monkeypatch.context() as context:
        if command == "rm":
            context.setattr(world.store, "delete", MagicMock(side_effect=Killed))
            operation = documents.delete_document(str(path), deps=world.deps)
        else:
            context.setattr(world.storage, "scroll", AsyncMock(side_effect=Killed))
            context.setattr(world.storage, "update_payload", AsyncMock())
            operation = (
                indexing.index_document(str(path), deps=world.deps)
                if command == "index"
                else world.indexer.index_all(force=True)
            )
        with pytest.raises(Killed):
            await operation
    assert [status for *_, status in world.present()] == ["extracted"]
    await world.scan()
    await world.process()
    assert world.index() == {"one": "a.txt"}
    assert [status for *_, status in world.present()] == ["indexed"]
    world.check_counts()


async def test_unreadable_index_is_not_taken_for_an_empty_one(world, monkeypatch) -> None:
    """All documents would be extracted and embedded again."""
    world.write("a.txt", "one")
    await world.scan()
    await world.process()
    embed = AsyncMock(side_effect=AssertionError)
    monkeypatch.setattr(world.indexer.embedder, "embed_all", embed)
    offline = AsyncMock(side_effect=OSError("offline"))
    monkeypatch.setattr(world.storage, "scroll_points", offline)
    result = await indexing.index_documents(deps=world.deps)
    assert "offline" in result["message"]
    embed.assert_not_awaited()


async def test_removal_needs_no_embedding_service(world, monkeypatch) -> None:
    path = world.write("a.txt", "one")
    await world.scan()
    await world.process()
    monkeypatch.setattr(
        "mcp_docs.embedding.ensure_embedding_collection", AsyncMock(side_effect=OSError("down"))
    )
    assert (await documents.delete_document(str(path), deps=world.deps))["success"]
    assert world.index() == {}


async def test_status_lists_what_is_missing_from_the_index(world, monkeypatch) -> None:
    for name in ("whole", "older", "missing", "partial", "bodiless", "old_bodiless", "waiting"):
        world.write(f"{name}.txt", name)
    world.write("empty.txt", " ")
    await world.scan()
    await world.process()
    ids = {Path(document.path).stem: document.id for document in world.store.iter_all()}
    world.store.update(ids["waiting"], extraction_status=ExtractionStatus.EXTRACTED)
    for payload in [point.payload for point in world.storage.points.values()]:
        name = payload["filename"]
        old = name in ("older.txt", "old_bodiless.txt")
        if old or (name == "partial.txt" and payload["type"] == "document"):
            del payload["source_layout"]
    # New tags replace the summary, but do not complete the text.
    tagged = world.store.update_tags(ids["partial"], ["tag"])
    await world.indexer.update_document_tags_in_index(tagged)
    for name in ("missing", "waiting"):
        await world.storage.delete_by_filter("", "document_id", str(ids[name]))

    _remove_chunks(world, ids["bodiless"])
    _remove_chunks(world, ids["old_bodiless"])

    connection = MagicMock()
    connection.__aenter__.return_value = world.storage
    monkeypatch.setattr("vector_core.QdrantStorage", lambda: connection)
    active = AsyncMock(return_value="docs")
    monkeypatch.setattr(
        "vector_core.storage.embedding_migration.active_embedding_collection", active
    )
    embedding = {"logical_collection_name": "docs"}
    monkeypatch.setattr(indexing, "get_embedding_status", AsyncMock(return_value=embedding))
    status = await indexing.get_status(deps=world.deps)
    gaps = ("missing", "partial", "bodiless", "old_bodiless")
    assert status["unindexed"]["count"] == 4
    assert set(status["unindexed"]["ids"]) == {str(ids[name]) for name in gaps}
    assert "docs index" in status["notes"][0]
    for name in gaps:
        assert (await indexing.index_document(str(ids[name]), deps=world.deps))["success"]
    status = await indexing.get_status(deps=world.deps)
    assert status["unindexed"] == {"count": 0, "ids": []} and "notes" not in status

    active.side_effect = OSError("offline")
    status = await indexing.get_status(deps=world.deps)
    assert status["unindexed"] is None and "offline" in status["notes"][0]
    assert status["documents"] == 8


def _remove_chunks(world, document_id) -> None:
    for key, point in list(world.storage.points.items()):
        payload = point.payload
        if payload["document_id"] == str(document_id) and payload["type"] == "doc_chunk":
            del world.storage.points[key]


async def test_indexing_all_restores_missing_text(world) -> None:
    for name, text in {"a.txt": "one", "b.txt": "two", "empty.txt": " "}.items():
        world.write(name, text)
    await world.scan()
    await world.process()
    complete = world.index()
    _remove_chunks(world, world.store.get_by_path(str(world.root / "a.txt")).id)
    assert world.index() != complete
    assert (await world.indexer.index_all())["indexed"] == 1
    assert world.index() == complete
    assert (await world.indexer.index_all())["skipped"]


@pytest.mark.parametrize("fault", ["ocr", "embedding"])
@pytest.mark.parametrize("everything", [False, True])
async def test_scan_retries_a_refresh_that_met_an_outage(
    world, monkeypatch, fault, everything
) -> None:
    path = world.write("a.txt", "one")
    await world.scan()
    await world.process()
    former = world.index()

    with monkeypatch.context() as patch:
        if fault == "ocr":
            down = MagicMock(side_effect=IncompleteOCRError("a.txt", [2], 3))
            patch.setattr("mcp_docs.extraction.extractor.extract_content", down)
            patch.setattr("mcp_docs.indexing.indexer.extract_content", down)
        else:
            down = AsyncMock(side_effect=CircuitBreakerOpenError("embedding offline", 1))
            patch.setattr(world.indexer, "_build_points", down)
        if everything:
            assert (await world.indexer.index_all(force=True))["errors"]
        else:
            assert "error_code" in await indexing.index_document(str(path), deps=world.deps)
        down.assert_called_once()
    document = world.store.get_by_path(str(path))
    assert document.extraction_status == ExtractionStatus.EXTRACTED
    assert ("OCR incomplete" if fault == "ocr" else "offline") in document.extraction_error
    assert world.index() == former  # It can still be found.

    await world.scan()
    await world.process()
    document = world.store.get_by_path(str(path))
    assert document.extraction_status == ExtractionStatus.INDEXED
    assert document.extraction_error is None


async def test_failed_takeover_is_reported_and_retried(world, monkeypatch) -> None:
    """The text that the file had before would otherwise stay searchable for good."""
    path = await _takeover(world, "deleted")
    with monkeypatch.context() as context:
        offline = AsyncMock(side_effect=OSError("offline"))
        context.setattr(world.storage, "delete_by_filter", offline)
        await world.process()
    result = world.results[-1]
    assert result.status == "failed" and "offline" in result.error
    failed = world.store.get_by_path(str(path))
    assert (failed.extraction_status, failed.extraction_error) == ("failed", result.error)
    assert failed.status != DocumentStatus.DELETED and world.index() == {"one": "a.txt"}
    await world.scan()
    await world.process()
    assert world.index() == {"two": "a.txt"}
    world.check_counts()


@pytest.mark.parametrize("failure", ["points", "summary", "cancelled"])
async def test_name_that_does_not_get_into_the_index_is_corrected(
    world, monkeypatch, failure
) -> None:
    """The registry has the new one, so no later scan would find a difference."""
    path = world.write("old.txt", "one")
    await world.scan()
    await world.process()
    path.rename(path.with_name("new.txt"))
    offline = AsyncMock(side_effect=OSError("offline"))
    with monkeypatch.context() as context:
        if failure == "cancelled":
            context.setattr(world.storage, "update_payload", lambda *_, **__: asyncio.sleep(60))
            with anyio.move_on_after(0.05) as request:
                await world.scan()
            assert request.cancelled_caught
        else:
            if failure == "points":
                context.setattr(world.storage, "update_payload", offline)
            else:
                context.setattr("mcp_docs.indexing.indexer.upsert_fragment_group", offline)
            assert await world.scan() == {"relocated": 1}
    if failure == "cancelled":
        assert await world.scan() == {}
    await world.process()
    assert world.index() == {"one": "new.txt"}
    points = [point.payload for point in world.storage.points.values()]
    assert {(point["type"], point["filename"]) for point in points} == {
        ("document", "new.txt"),
        ("doc_chunk", "new.txt"),
    }
    assert "new.txt" in [point["content"] for point in points]
    assert await world.scan() == {} and world.processor.queue.empty()
    world.check_counts()


@pytest.mark.parametrize("notice", ["queue", "register"])
async def test_file_changes_while_others_use_the_index(world, monkeypatch, notice) -> None:
    """It is no copy any more when its turn comes, and no scan would find it again."""
    path = world.root.parent / "a.txt"
    path.write_text("one")
    await world.register("../a.txt")
    world.write("b.txt", "two")
    await world.scan()
    if notice == "register":
        await world.process()
    path.write_text("two")

    @asynccontextmanager
    async def taken(storage, name):
        if path.read_text() == "two":
            path.write_text("three")
        yield

    monkeypatch.setattr("mcp_docs.embedding.embedding_collection_lock", taken)
    if notice == "register":
        await world.register("../a.txt")
    await world.process()
    assert world.index() == {"three": "a.txt", "two": "b.txt"}
    assert len(world.present()) == 2
    world.check_counts()


@pytest.mark.parametrize("notice", ["register", "scan"])
async def test_deleted_file_returns_under_another_name(world, notice) -> None:
    """A summary written for the new name would make its indexing take it for counted."""
    path = world.write("a.txt", "one")
    await world.scan()
    await world.process()
    path.unlink()
    assert await world.scan() == {"deleted": 1}
    world.write("b.txt", "one")
    relocate = AsyncMock(side_effect=world.indexer.relocate_document)
    world.indexer.relocate_document = relocate
    await (world.register("b.txt") if notice == "register" else world.scan())
    relocate.assert_not_awaited()
    assert not world.storage.points
    await world.process()
    assert world.index() == {"one": "b.txt"}
    assert world.vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 1
    world.check_counts()


@pytest.mark.parametrize("place", ["elsewhere", "other root", "hidden"])
async def test_file_moved_out_of_its_root_stays(world, place) -> None:
    """The next scan of the former root would miss it there, and delete it."""
    path = world.write("a.txt", "one")
    await world.scan()
    await world.process()
    target = world.root / ".hidden" if place == "hidden" else world.root.parent / "elsewhere"
    target.mkdir()
    if place == "other root":
        world.store.add_root(str(target))
    moved = path.rename(target / "a.txt")
    result = await documents.register_document(str(moved), deps=world.deps)
    assert result["document_root"] == (str(target) if place == "other root" else None)
    assert await world.scan() == {} and world.processor.queue.empty()
    assert world.present() == [(str(moved), compute_file_hash(moved), "indexed")]
    assert world.index() == {"one": "a.txt"}
    world.check_counts()


async def test_scan_lets_go_of_a_file_that_was_moved_out_of_its_root(world) -> None:
    """Earlier releases left the document in the root when it was registered elsewhere."""
    path = world.write("a.txt", "one")
    await world.scan()
    await world.process()
    moved = path.rename(world.root.parent / "a.txt")
    (document,) = world.store.iter_all()
    world.store.update(document.id, path=str(moved))
    assert await world.scan() == {}
    assert world.store.read(document.id).document_root is None
    assert world.present() == [(str(moved), document.content_hash, "indexed")]
    # One whose file is gone is deleted all the same.
    world.store.update(document.id, document_root=str(world.root))
    moved.unlink()
    assert await world.scan() == {"deleted": 1}
    assert not world.present() and not world.index()


async def test_document_stays_registered_until_it_has_left_the_index(world, monkeypatch) -> None:
    """Nothing could remove it from the search results any more."""
    path = world.write("a.txt", "one")
    world.write("b.txt", "two")
    await world.scan()
    await world.process()
    delete = partial(documents.delete_document, str(path), deps=world.deps)
    with monkeypatch.context() as context:
        offline = AsyncMock(side_effect=OSError("offline"))
        context.setattr(world.storage, "delete_by_filter", offline)
        result = await delete()
    assert result["error_code"] == "qdrant_error"
    assert "offline" in result["message"] and "stays registered" in result["message"]
    world.integrity.mark_document_deleted.assert_not_called()
    assert len(world.present()) == 2 and world.index() == {"one": "a.txt", "two": "b.txt"}
    assert (await delete())["success"]
    world.integrity.mark_document_deleted.assert_called_once()
    assert len(world.present()) == 1 and world.index() == {"two": "b.txt"}
    world.check_counts()


async def test_root_stays_registered_with_the_documents_that_are_left(world, monkeypatch) -> None:
    for text in ("one", "two", "three"):
        world.write(f"{text}.txt", text)
    await world.scan()
    await world.process()
    root = str(world.root)
    remove = partial(
        roots.remove_document_root, root, delete_documents=True, apply=True, deps=world.deps
    )
    delete = world.storage.delete_by_filter
    with monkeypatch.context() as context:
        second = AsyncMock(side_effect=[None, OSError("offline")])

        async def fail_second(*args, **kwargs):
            await second()
            await delete(*args, **kwargs)

        context.setattr(world.storage, "delete_by_filter", fail_second)
        result = await remove()
    assert result["error_code"] == "qdrant_error" and "offline" in result["message"]
    assert result["details"] == {
        "documents_deleted": 1,
        "documents_left": 2,
        "sources_marked_deleted": 0,
    }
    assert world.store.get_root(root) and len(world.present()) == len(world.index()) == 2
    world.check_counts()
    assert (await remove())["documents_deleted"] == 2
    assert world.store.get_root(root) is None and not world.present() and not world.index()
    world.check_counts()


async def test_root_removal_spares_a_document_that_leaves_the_root(world) -> None:
    """Its file is moved and registered elsewhere while the others are removed."""
    for text in ("one", "two"):
        world.write(f"{text}.txt", text)
    await world.scan()
    await world.process()
    root = str(world.root)
    _, path = (Path(row.path) for row in world.store.iter_summaries(document_root=root))
    moved = world.root.parent / path.name
    removals = []

    async def get_indexer():
        removals.append(None)
        if len(removals) == 2:
            await documents.register_document(str(path.rename(moved)), deps=world.deps)
        return world.indexer

    result = await roots.remove_document_root(
        root,
        delete_documents=True,
        apply=True,
        deps=replace(world.deps, get_document_indexer=get_indexer),
    )
    assert result["success"] and result["documents_deleted"] == 1
    assert world.present() == [(str(moved), compute_file_hash(moved), "indexed")]
    assert world.index() == {moved.read_text(): moved.name}
    world.check_counts()


@pytest.mark.parametrize("walk", [["log.txt", "log1.txt"], ["log1.txt", "log.txt"]])
async def test_rotated_file(world, monkeypatch, walk) -> None:
    """A file is renamed, and another one takes its name before the scan."""
    path = world.write("log.txt", "first")
    await world.scan()
    await world.process()
    path.rename(path.with_name("log1.txt"))
    world.write("log.txt", "second")
    monkeypatch.setattr("os.walk", lambda *_, **__: [(str(world.root), [], walk)])
    await world.scan()
    await world.process()
    assert world.index() == {"first": "log1.txt", "second": "log.txt"}
    assert await world.scan() == {}
    world.check_counts()


async def test_content_of_a_former_document_returns(world) -> None:
    f, g = (world.write(name, text) for name, text in (("f.txt", "one"), ("g.txt", "two")))
    await world.scan()
    await world.process()
    g.rename(f)
    assert await world.scan() == {"relocated": 1, "deleted": 1}
    await world.process()
    assert world.index() == {"two": "f.txt"}
    f.write_text("one")
    assert await world.scan() == {"modified": 1, "deleted": 1}
    await world.process()
    assert world.index() == {"one": "f.txt"}
    assert await world.scan() == {} and world.processor.queue.empty()
    world.check_counts()


async def test_document_that_became_a_copy_leaves_the_index(world) -> None:
    world.write("a.txt", "one")
    world.write("b.txt", "two")
    await world.scan()
    await world.process()
    world.write("a.txt", "two")
    assert await world.scan() == {"deleted": 1}
    assert world.index() == {"two": "b.txt"}
    # Its file takes over when the original is gone.
    (world.root / "b.txt").unlink()
    assert await world.scan() == {"relocated": 1}
    await world.process()
    assert world.index() == {"two": "a.txt"}
    assert await world.scan() == {}
    world.check_counts()


@pytest.mark.parametrize("name", ["a.txt", "b.txt"])
async def test_missing_file_that_returns_is_processed(world, name) -> None:
    path = world.write("a.txt", "one")
    await world.scan()
    path.unlink()
    await world.process()
    document = next(world.store.iter_all())
    assert (document.extraction_status, document.status) == ("failed", "active")
    world.write(name, "one")
    await world.scan()
    await world.process()
    assert world.index() == {"one": name}


async def test_failure_is_only_retried_once_the_file_was_touched(world) -> None:
    path = world.write("a.docx", "no document")
    await world.scan()
    await world.process()
    document = next(world.store.iter_all())
    assert document.extraction_status == "failed"
    conn = world.store._get_conn()
    for minutes, attempts in ((1, 0), (-1, 1)):  # From the failure to the last change of the file
        failed = datetime.now(UTC) + timedelta(minutes=minutes)
        with conn:
            conn.execute("UPDATE documents SET indexed_at = ?", (failed.isoformat(),))
        path.chmod(0o600)
        assert await world.scan() == {} and world.processor.queue.qsize() == attempts


async def test_written_but_unmarked_document_is_completed(world) -> None:
    """The process may have ended right after it had written the points."""
    world.write("a.txt", "one")
    document = await world.register("a.txt")
    await world.process()
    world.store.update(UUID(document["id"]), extraction_status=ExtractionStatus.EXTRACTED)
    assert (await world.indexer.index_all())["indexed"] == 1
    assert world.store.read(UUID(document["id"])).extraction_status == "indexed"
    world.check_counts()


async def test_scan_resumes_an_interrupted_indexing(world) -> None:
    path = world.write("a.txt", "one")
    document = world.store.register(path, document_root=str(world.root))
    world.store.update(document.id, extraction_status=ExtractionStatus.EXTRACTED)
    assert await world.scan() == {}
    await world.process()
    assert world.index() == {"one": "a.txt"}
    assert world.present() == [(str(path), document.content_hash, "indexed")]


NAMES = st.sampled_from(["a.txt", "b.txt", "sub/c.txt", "../elsewhere.txt"])
STEPS = st.one_of(
    st.tuples(st.just("write"), NAMES, st.sampled_from(["one", "two", "three"])),
    st.tuples(st.sampled_from(["copy", "rename"]), NAMES, NAMES),
    st.tuples(st.sampled_from(["delete", "register"]), NAMES),
    st.tuples(st.just("scan"), st.sampled_from(["", "sub"])),
    st.just(("process",)),
)


@pytest.mark.parametrize("nested", [False, True])
@given(st.lists(STEPS, min_size=3, max_size=14))
@settings(
    deadline=None,
    max_examples=40,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)
def test_index_follows_the_files(nested, steps) -> None:
    """Whatever happens, each file that was noticed can be found by its text."""

    async def run(world: World) -> None:
        (world.root / "sub").mkdir()
        if nested:
            world.store.add_root(str(world.root / "sub"))
        outside = world.root.parent / "elsewhere.txt"
        registered = False  # The file outside of the root, which scans do not look for
        for action, *arguments in steps:
            known = str(outside) in [name for name, *_ in world.present()]
            path, *target = [(world.root / argument).resolve() for argument in arguments] or [None]
            if action == "write":
                path.write_text(arguments[1])
            elif action == "scan":
                await world.scan(arguments[0] if nested else "")
            elif action == "process":
                waiting = [Path(name) for name, _, status in world.present() if status == "queued"]
                await world.process()
                index = world.index()
                assert all(path.read_text() in index for path in waiting if path.exists())
            elif path.exists() and [path] != target:
                if action == "register":
                    await world.register(*arguments)
                    registered |= path == outside
                elif action == "copy":
                    shutil.copyfile(path, *target)
                else:
                    shutil.move(path, *target) if target else path.unlink()
                    registered &= path != outside
            if known and outside.exists():  # It only gives way to a document of this content.
                present = {name: content_hash for name, content_hash, _ in world.present()}
                assert str(outside) in present or compute_file_hash(outside) in present.values()
        if registered:
            await world.register("../elsewhere.txt")
        for _ in range(2):
            await world.scan()
            await world.process()
        files = {path.name: path.read_text() for path in world.root.rglob("*.txt")}
        index = world.index()
        assert index.keys() >= {*files.values(), *([outside.read_text()] if registered else [])}
        for text, name in index.items():
            assert name == outside.name or files[name] == text
        before = list(world.store.iter_all())
        await roots.scan_all_roots(deps=world.deps)
        assert list(world.store.iter_all()) == before and world.processor.queue.empty()
        world.check_counts()
        present = [document for document in before if document.status != DocumentStatus.DELETED]
        assert len({document.path for document in present}) == len(present)
        root_of = DocumentScanner(world.store).root_of
        assert all(root_of(Path(d.path)) == d.document_root for d in present)

    with TemporaryDirectory() as directory:
        world = World(Path(directory))
        try:
            asyncio.run(run(world))
        finally:
            world.store.close()


async def test_indexing_a_single_file_updates_its_word_and_page_counts(world, monkeypatch):
    from tests.test_pdf import prose, write_pdf

    path = write_pdf(world.root / "letter.pdf", prose("Apple"), prose("Pear"))
    doc = world.store.register(path)
    world.store.update(
        doc.id, word_count=1, page_count=1, extraction_status=ExtractionStatus.INDEXED
    )
    monkeypatch.setattr(world.indexer, "supports_images", AsyncMock(return_value=False))
    assert (await indexing.index_document(str(doc.id), deps=world.deps))["success"]
    current = world.store.read(doc.id)
    assert current.page_count == 2
    assert current.word_count == len(next(iter(world.index())).split()) > 1


@pytest.mark.parametrize("route", ["single", "all", "scan", "server"])
async def test_unfinished_table_replaces_old_full_text(world, monkeypatch, route):
    from mcp_docs.settings import settings as config

    path = world.write("sales.csv", "Region,Amount\n" + "West,1\n" * 200)
    doc_id = UUID((await world.register(path.name))["id"])
    await world.process()
    original = world.index()
    assert next(iter(original)).count("West") == 200
    monkeypatch.setattr(config, "table_max_chars", 100)
    await world.scan()
    assert world.processor.queue.empty() and world.index() == original
    # An interrupted publication left the previous full text in the index.
    world.store.mark_unindexed(doc_id)
    # Even if a registry retains the extraction, recovery must read the file.
    with world.store._get_conn() as conn:
        conn.execute("ALTER TABLE documents ADD COLUMN extracted_text TEXT")
        conn.execute("UPDATE documents SET extracted_text = ?", (next(iter(original)),))
    if route == "single":
        result = await indexing.index_document(str(doc_id), deps=world.deps)
        assert result["profiled_tables"] == 1
    elif route == "all":
        monkeypatch.setattr(world.indexer, "supports_images", AsyncMock(return_value=False))
        result = await indexing.index_all_documents(deps=world.deps)
        assert result["profiled_tables"] == 1
    else:
        if route == "scan":
            await world.scan()
        else:
            await world.processor.recover()
        await world.process()
    assert "West (200)" in next(iter(world.index()))
    shown = await documents.get_document(str(doc_id), deps=world.deps)
    assert shown["profiled_tables"] == world.store.count_profiled_tables() == 1
    assert "sample rows" in shown["coverage"]
    monkeypatch.setattr(config, "table_max_chars", 10000)
    await indexing.index_document(str(doc_id), deps=world.deps)
    assert world.store.count_profiled_tables() == 0 and world.index() == original
