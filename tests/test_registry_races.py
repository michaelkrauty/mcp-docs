"""Registration can change without taking the collection write lock."""

import pytest

from mcp_docs.ops import documents, roots
from tests.test_changing_files import World


@pytest.fixture
async def world(tmp_path, embedding_generation):
    world = World(tmp_path)
    yield world
    await world.processor.stop()
    world.store.close()


@pytest.mark.parametrize("remove_root", [False, True])
async def test_removal_spares_a_restored_tombstone(world, remove_root):
    path = world.write("a.txt", "one")
    await world.scan()
    await world.process()
    doc = world.store.get_by_path(str(path))
    path.unlink()
    assert await world.scan() == {"deleted": 1}
    delete = world.indexer.delete_document_index

    async def restore(document_id):
        await delete(document_id)
        path.write_text("one")
        assert (await world.register("a.txt"))["id"] == str(doc.id)

    world.indexer.delete_document_index = restore
    if remove_root:
        result = await roots.remove_document_root(
            str(world.root), delete_documents=True, apply=True, deps=world.deps
        )
    else:
        result = await documents.delete_document(str(doc.id), deps=world.deps)
    assert result["error_code"] == "conflict"
    assert world.store.get_root(str(world.root))
    assert world.store.is_being_processed(doc.id)
    world.integrity.mark_document_deleted.assert_not_called()
    await world.process()
    assert world.index() == {"one": "a.txt"}


@pytest.mark.parametrize("claimed", [False, True])
async def test_retirement_spares_an_inner_root_registration(world, claimed):
    inner = world.root / "sub"
    inner.mkdir()
    path = world.write("sub/a.txt", "one")
    await world.scan()
    await world.process()
    doc = world.store.get_by_path(str(path))
    path.unlink()
    delete = world.indexer.delete_document_index
    attempts = []

    async def adopt(document_id):
        await delete(document_id)
        world.store.add_root(str(inner))
        path.write_text("one")
        await world.register("sub/a.txt")
        if claimed:
            attempts.append(world.store.mark_queued(document_id))
            assert world.store.claim(document_id, attempts[0])

    world.indexer.delete_document_index = adopt
    await world.scan()
    current = world.store.read(doc.id)
    assert current.document_root == str(inner) and current.status == "active"
    assert not world.index()
    if claimed:
        # The submission by the registration no longer counts.
        await world.process()
        assert world.store.read_owned(doc.id, attempts[0]) == current and not world.index()
    else:
        assert current.extraction_status == "queued"
        await roots.scan_document_root(str(inner), deps=world.deps)
        await world.process()
        assert world.index() == {"one": "a.txt"}


@pytest.mark.parametrize("misses", [1, 2])
async def test_duplicate_winner_keeps_its_indexed_path(world, monkeypatch, misses):
    world.write("a.txt", "same")
    path = world.write("b.txt", "same")
    await world.register("b.txt")
    await world.process()
    winner = world.store.get_by_path(str(path))
    lookup = world.store.get_by_hash

    def stale_lookup(content_hash):
        # The other registration finished after the preflight or the insert decision.
        nonlocal misses
        if misses:
            misses -= 1
            return None
        return lookup(content_hash)

    monkeypatch.setattr(world.store, "get_by_hash", stale_lookup)
    result = await world.register("a.txt")
    assert result["error_code"] == "conflict"
    assert world.store.read(winner.id) == winner
    assert world.index() == {"same": "b.txt"} and world.processor.queue.empty()


@pytest.mark.parametrize("claimed", [False, True])
async def test_failed_rename_between_publication_and_completion(world, claimed):
    path = world.write("a.txt", "one")
    await world.scan()
    doc = world.store.get_by_path(str(path))
    publish = world.indexer.index_document
    scans, attempts = [], []

    async def rename_after_publication(*args, **kwargs):
        count = await publish(*args, **kwargs)
        if not scans:
            path.rename(path.with_name("b.txt"))
            scans.append(await roots.scan_document_root(str(world.root), deps=world.deps))
        return count

    async def fail_rename(document_id, old_path, new_path):
        if claimed:
            attempts.append(world.store.mark_queued(document_id))
            assert world.store.claim(document_id, attempts[0])
        raise OSError("rename unavailable")

    world.indexer.index_document = rename_after_publication
    world.indexer.relocate_document = fail_rename
    await world.process()
    assert any("rename unavailable" in error for error in scans[0]["errors"])
    if claimed:
        assert world.store.read_owned(doc.id, attempts[0]).extraction_status == "processing"
    else:
        assert world.index() == {"one": "b.txt"}
        assert world.store.read(doc.id).extraction_status == "indexed"
        world.check_counts()
