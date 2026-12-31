"""Document operations must never query or mutate an incompatible generation."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from mcp_docs import singletons
from mcp_docs.embedding import document_embedding_text
from mcp_docs.indexing.indexer import DocumentIndexer
from mcp_docs.models import ExtractedContent, ExtractionStatus, SourceChangedError
from mcp_docs.search.engine import DocumentSearchEngine


@pytest.fixture
def routing(monkeypatch):
    events = []

    @asynccontextmanager
    async def lock(storage, logical_name):
        assert logical_name == "documents"
        events.append("locked")
        try:
            yield
        finally:
            events.append("unlocked")

    async def ensure(storage, logical_name, embedder, resolver, *, lock_held=False):
        assert logical_name == "documents"
        assert resolver is document_embedding_text
        if lock_held:
            assert events[-1] == "locked"
        events.append("resolved")
        return SimpleNamespace(physical_name="documents_generation_new")

    async def active(storage, logical_name):
        assert logical_name == "documents"
        events.append("resolved")
        return "documents_generation_new"

    ensure_mock = AsyncMock(side_effect=ensure)
    monkeypatch.setattr("mcp_docs.embedding.active_embedding_collection", active)
    monkeypatch.setattr("mcp_docs.embedding.ensure_embedding_collection", ensure_mock)
    monkeypatch.setattr("mcp_docs.embedding.embedding_collection_lock", lock)
    return events, ensure_mock


def components():
    async def no_records(*args, **kwargs):
        return
        yield

    storage = AsyncMock()
    storage.scroll_points.return_value = []
    storage.scroll_records = MagicMock(side_effect=no_records)
    embedder = AsyncMock()
    embedder.embed_batch.side_effect = lambda texts: [[0.1, 0.2] for _ in texts]
    embedder.split_text = MagicMock(
        side_effect=lambda text, **kwargs: [SimpleNamespace(start=0, end=len(text), text=text)]
    )
    embedder.embed_all.side_effect = lambda texts, **kwargs: [[0.1, 0.2] for _ in texts]
    embedder.embed_single_cached.return_value = [0.1, 0.2]
    vocab = MagicMock()
    vocab.tokenize.return_value = ["example"]
    vocab.vectorize_document.return_value = SimpleNamespace(indices=[1], values=[1.0])
    return storage, embedder, vocab


async def test_child_task_does_not_reuse_parent_generation_after_exit(routing):
    events, ensure = routing
    storage, embedder, vocab = components()
    indexer = DocumentIndexer(MagicMock(), storage, embedder, vocab, "documents")
    parent_finished = asyncio.Event()

    async def child_write():
        await parent_finished.wait()
        assert indexer.collection_name == "documents"
        await indexer.delete_document_index(uuid4())

    async with indexer.collection_operation(write=True):
        child = asyncio.create_task(child_write())
    parent_finished.set()
    await child
    assert events == ["locked", "resolved", "unlocked"] * 2
    assert storage.delete_by_filter.await_args.args[0] == "documents_generation_new"


async def test_search_resolves_generation_before_embedding(routing):
    events, ensure = routing
    storage, embedder, vocab = components()
    engine = DocumentSearchEngine(storage, embedder, vocab, "documents")
    engine._searcher = AsyncMock()
    engine._searcher.search.return_value = []

    async def embed(query, *, role):
        assert role == "query"
        assert events == ["resolved"]
        return [0.1, 0.2]

    embedder.embed_single_cached.side_effect = embed
    assert await engine.search("example") == []
    assert engine._searcher.search.await_args.kwargs["collection"] == "documents_generation_new"
    embedder.embed_single_cached.assert_awaited_once_with("example", role="query")
    assert engine.collection_name == "documents"
    ensure.assert_awaited_once()


async def test_migration_failure_prevents_search(monkeypatch):
    storage, embedder, vocab = components()
    engine = DocumentSearchEngine(storage, embedder, vocab, "documents")
    engine._searcher = AsyncMock()
    monkeypatch.setattr(
        "mcp_docs.embedding.ensure_embedding_collection",
        AsyncMock(side_effect=RuntimeError("incomplete migration")),
    )
    with pytest.raises(RuntimeError, match="incomplete migration"):
        await engine.search("example")
    embedder.embed_single_cached.assert_not_awaited()
    engine._searcher.search.assert_not_awaited()
    assert engine.collection_name == "documents"


async def test_incremental_index_migrates_indexed_missing_source(
    routing, document_store, sample_text
):
    events, ensure = routing
    doc = document_store.register(sample_text)
    document_store.update(doc.id, extraction_status=ExtractionStatus.INDEXED)
    before = document_store.read(doc.id)
    sample_text.unlink()
    storage, embedder, vocab = components()
    indexer = DocumentIndexer(document_store, storage, embedder, vocab, "documents")

    result = await indexer.index_all()
    assert result["indexed"] == 0
    assert result["total"] == 1
    assert result["unavailable_sources"][0]["document_id"] == str(doc.id)
    # First to look for PDFs without page numbers, then to index
    assert events == ["resolved", "locked", "resolved", "unlocked"]
    assert document_store.read(doc.id) == before
    vocab.register_codebase.assert_not_called()
    vocab.update_codebase_incremental.assert_not_called()
    embedder.embed_batch.assert_not_awaited()


async def test_index_document_persists_input_and_is_only_locked_to_write(
    routing, document_store, sample_text, monkeypatch
):
    """Embedding can take minutes, for which others would wait."""
    events, ensure = routing
    doc = document_store.register(sample_text)
    storage, embedder, vocab = components()
    indexer = DocumentIndexer(document_store, storage, embedder, vocab, "documents")

    written = []
    vectors = embedder.embed_all.side_effect

    async def embed(texts, **kwargs):
        assert events == ["resolved"]
        return vectors(texts, **kwargs)

    async def upsert(target_storage, collection, points):
        assert events == ["resolved", "locked", "resolved"]
        assert target_storage is storage
        assert collection == "documents_generation_new"
        written.extend(p.payload[p.payload["embedding_text_field"]] for p in points)

    embedder.embed_all.side_effect = embed
    monkeypatch.setattr("mcp_docs.indexing.indexer.upsert_fragment_group", upsert)
    storage.get_client.return_value.scroll.return_value = ([], None)
    assert await indexer.index_document(doc.id, "Previously extracted text") == 2
    assert written == ["Previously extracted text", doc.filename]
    storage.delete_by_filter.assert_not_awaited()
    assert storage.get_client.return_value.scroll.await_args.args[0] == "documents_generation_new"
    assert ensure.await_count == 2
    assert events == ["resolved", "locked", "resolved", "unlocked"]
    assert indexer.collection_name == "documents"
    assert [text for call in embedder.embed_all.await_args_list for text in call.args[0]] == [
        doc.filename,
        "Previously extracted text",
    ]


@pytest.mark.parametrize("change", [None, "tags", "content"])
async def test_index_all_is_only_locked_to_write(
    routing, document_store, sample_text, monkeypatch, change
):
    """Others can write while it embeds one document after another."""
    events, _ = routing
    doc = document_store.register(sample_text)
    document_store.update(doc.id, extraction_status=ExtractionStatus.EXTRACTED)
    storage, embedder, vocab = components()
    indexer = DocumentIndexer(document_store, storage, embedder, vocab, "documents")
    vectors = embedder.embed_all.side_effect

    async def embed(texts, **kwargs):
        assert events.count("locked") == events.count("unlocked")
        if change == "tags":
            document_store.update_tags(doc.id, ["new"])
        elif change == "content":
            document_store.update(doc.id, content_hash="changed")
        return vectors(texts, **kwargs)

    embedder.embed_all.side_effect = embed
    upsert = AsyncMock()
    monkeypatch.setattr("mcp_docs.indexing.indexer.upsert_fragment_group", upsert)
    storage.get_client.return_value.scroll.return_value = ([], None)
    result = await indexer.index_all()
    status = document_store.read(doc.id).extraction_status
    if change is None:
        assert (result["indexed"], result["errors"], status) == (1, None, "indexed")
        assert upsert.await_count == 2
    else:
        assert (result["indexed"], len(result["errors"]), status) == (0, 1, "extracted")
        upsert.assert_not_awaited()


@pytest.mark.parametrize("change", ["tags", "filename", "content", "deleted"])
async def test_change_while_embedding(routing, document_store, sample_text, monkeypatch, change):
    doc = document_store.register(sample_text)
    storage, embedder, vocab = components()
    indexer = DocumentIndexer(document_store, storage, embedder, vocab, "documents")
    vectors = embedder.embed_all.side_effect
    pending = [change]

    async def embed(texts, **kwargs):
        if pending:
            pending.clear()
            if change == "tags":
                document_store.update_tags(doc.id, ["new"])
            elif change == "filename":
                document_store.update(doc.id, filename="renamed.txt")
            elif change == "content":
                document_store.update(doc.id, content_hash="changed")
            else:
                document_store.delete(doc.id)
        return vectors(texts, **kwargs)

    embedder.embed_all.side_effect = embed
    upsert = AsyncMock()
    monkeypatch.setattr("mcp_docs.indexing.indexer.upsert_fragment_group", upsert)
    storage.get_client.return_value.scroll.return_value = ([], None)
    if change in ("content", "deleted"):
        with pytest.raises(SourceChangedError):
            await indexer.index_document(doc.id, "text")
        upsert.assert_not_awaited()
        vocab.update_codebase_incremental.assert_not_called()
        return
    assert await indexer.index_document(doc.id, "text") == 2
    current = document_store.read(doc.id)
    for call in upsert.await_args_list:
        for point in call.args[2]:
            assert (point.payload["tags"], point.payload["filename"]) == (
                current.tags,
                current.filename,
            )


@pytest.mark.parametrize("change", ["tags", "name"])
async def test_summary_refresh_binds_generation(
    change, routing, document_store, sample_text, monkeypatch
):
    doc = document_store.register(sample_text)
    doc = document_store.update(doc.id, extraction_status=ExtractionStatus.INDEXED)
    storage, embedder, vocab = components()
    storage.scroll_points.return_value = [{"source_layout": 2}]
    storage.get_client.return_value.scroll.return_value = ([], None)
    indexer = DocumentIndexer(document_store, storage, embedder, vocab, "documents")
    upsert = AsyncMock()
    monkeypatch.setattr("mcp_docs.indexing.indexer.upsert_fragment_group", upsert)
    if change == "tags":
        await indexer.update_document_tags_in_index(doc)
    else:
        await indexer.relocate_document(doc.id, "/former.txt", doc.path)
    assert storage.update_payload.await_args.args[0] == "documents_generation_new"
    target_storage, collection, points = upsert.await_args.args
    assert target_storage is storage
    assert collection == "documents_generation_new"
    assert points[0].payload["embedding_text_field"] == "content"
    assert "embedding_text" not in points[0].payload


async def test_delete_and_chunk_reads_bind_generation(routing):
    storage, embedder, vocab = components()
    indexer = DocumentIndexer(MagicMock(), storage, embedder, vocab, "documents")
    await indexer.delete_document_index(uuid4())
    assert storage.delete_by_filter.await_args.args[0] == "documents_generation_new"
    engine = DocumentSearchEngine(storage, embedder, vocab, "documents")
    assert await engine.get_document_chunks(uuid4()) == ([], 0)
    assert await engine.keyword_search("example") == []
    collections = {call.args[0] for call in storage.scroll_records.call_args_list}
    assert collections == {"documents_generation_new"}


async def test_similarity_freezes_target_for_vector_read_and_query(routing):
    storage, embedder, vocab = components()
    storage.scroll_points.return_value = [{"document_id": str(uuid4())}]
    storage.get_client.return_value.scroll.return_value = (
        [SimpleNamespace(vector={"dense": [0.1, 0.2]})],
        None,
    )
    storage.get_client.return_value.query_points_groups.return_value = SimpleNamespace(groups=[])
    engine = DocumentSearchEngine(storage, embedder, vocab, "documents")
    assert await engine.find_similar(uuid4()) == []
    assert storage.get_client.return_value.scroll.await_args.args[0] == "documents_generation_new"
    assert (
        storage.get_client.return_value.query_points_groups.await_args.args[0]
        == "documents_generation_new"
    )


@pytest.mark.parametrize("kind", ["document", "doc_chunk"])
async def test_document_text_uses_persisted_content_without_source(kind):
    assert (
        await document_embedding_text(
            {"type": kind, "content": "Full stored content", "path": "/missing/source"}
        )
        == "Full stored content"
    )


async def test_large_document_point_retains_one_copy_of_embedding_input(
    document_store, sample_text
):
    from vector_core.storage.models import encode

    doc = document_store.register(sample_text)
    storage, embedder, vocab = components()
    indexer = DocumentIndexer(document_store, storage, embedder, vocab, "documents")
    content = "Retained document evidence.\n" * 700_000
    point = indexer._create_point("doc_chunk", doc, content, [1.0, 0.0], chunk_index=0)
    payload = point.payload
    assert payload["embedding_text_field"] == "content"
    assert "embedding_text" not in payload
    assert payload["content"] == content
    encoded = encode({"points": [point]})
    # A second copy of this source input would exceed the common 32 MiB limit.
    assert len(encoded) < 32 * 1024 * 1024
    assert 2 * len(json.dumps(content).encode()) > 32 * 1024 * 1024
    restored = json.loads(encoded)["points"][0]["payload"]
    assert await document_embedding_text(restored) == content


async def test_document_reference_contract_precedence_and_invalid_reference():
    from vector_core.storage.embedding_migration import EmbeddingMigrationError

    assert (
        await document_embedding_text(
            {
                "type": "document",
                "embedding_text_field": "retained",
                "retained": "Exact input",
                "content": "Different display content",
            }
        )
        == "Exact input"
    )
    assert (
        await document_embedding_text(
            {
                "type": "document",
                "embedding_text": "Explicit input",
                "embedding_text_field": "missing",
                "content": "Display content",
            }
        )
        == "Explicit input"
    )
    with pytest.raises(EmbeddingMigrationError):
        await document_embedding_text(
            {
                "type": "document",
                "embedding_text_field": "missing",
                "content": "Display content",
            }
        )


async def test_shared_payload_resolves_via_authoritative_store(monkeypatch):
    resolver = AsyncMock(return_value="Full untruncated glossary definition")
    monkeypatch.setattr("mcp_docs.embedding.resolve_shared_embedding_text", resolver)
    payload = {"type": "glossary", "glossary_id": str(uuid4())}
    assert await document_embedding_text(payload) == "Full untruncated glossary definition"
    resolver.assert_awaited_once_with(payload)


@pytest.mark.parametrize(
    "payload, expected",
    [
        ({"type": "note", "title": "Retained note", "tags": ["tag"]}, "Retained note\nTags: tag"),
        ({"type": "chunk", "note_id": "note", "content": "Full note chunk"}, "Full note chunk"),
        ({"type": "fact", "content": "Retained fact"}, "Retained fact"),
    ],
)
async def test_docs_first_shared_legacy_payloads(payload, expected):
    assert await document_embedding_text(payload) == expected


async def test_docs_first_glossary_uses_full_definition(tmp_path, monkeypatch):
    from vector_core.glossary.store import GlossaryStore
    from vector_core.settings import settings
    from vector_core.utils.hashing import hash_content

    monkeypatch.setattr(settings, "shared_data_dir", tmp_path)
    store = GlossaryStore()
    definition = "Complete definition " * 150
    try:
        entry = store.create("TERM", "Expansion", definition)
        payload = {
            "type": "glossary",
            "glossary_id": str(entry.id),
            "term": entry.term,
            "expansion": entry.expansion,
            "definition": definition[:2000],
            "domain": entry.domain,
            "aliases": entry.aliases,
            "entry_hash": hash_content(f"{entry.term}|{entry.expansion}|{definition}"),
        }
        assert await document_embedding_text(payload) == f"TERM Expansion {definition}"
    finally:
        store.close()


async def test_real_migration_retains_unavailable_document_and_index_state(
    document_store, sample_text, tmp_path, monkeypatch
):
    from qdrant_client.models import PointStruct, SparseVector
    from vector_core import EmbeddingClient, QdrantStorage
    from vector_core.settings import settings
    from vector_core.storage.embedding_migration import (
        EmbeddingMigrationError,
        active_embedding_collection,
    )

    from tests.memory import MemoryClient

    monkeypatch.setattr(settings, "cache_dir", tmp_path / "cache")
    doc = document_store.register(sample_text)
    document_store.update(doc.id, extraction_status=ExtractionStatus.INDEXED)
    before = document_store.read(doc.id)
    sample_text.unlink()
    storage = QdrantStorage(url="http://isolated.invalid", embedding_dim=2)
    storage._client = MemoryClient()
    embedder = EmbeddingClient(model="replacement", dim=3)
    embedder.embed_single = AsyncMock(return_value=[1.0, 0.0, 0.0])
    embedder.embed_all = AsyncMock(
        side_effect=lambda texts, **kwargs: [[1.0, 0.0, 0.0] for _ in texts]
    )
    vocab = MagicMock()
    try:
        await storage.create_collection("documents", dense_dim=2)
        raw = await storage.get_client()
        points = [
            PointStruct(
                id=number,
                vector={"dense": [1.0, 0.0], "sparse": SparseVector(indices=[1], values=[1.0])},
                payload={
                    "type": kind,
                    "document_id": str(doc.id),
                    "content": content,
                    "doc_hash": "unchanged",
                    "content_hash": doc.content_hash,
                    "path": str(sample_text),
                    "chunk_index": 0,
                },
            )
            for number, kind, content in [
                (1, "document", "Retained summary"),
                (2, "doc_chunk", "Retained full chunk"),
            ]
        ]
        await raw.upsert("documents", points, wait=True)
        original, _ = await raw.scroll("documents", with_vectors=True)
        indexer = DocumentIndexer(document_store, storage, embedder, vocab, "documents")
        result = await indexer.index_all()
        assert result["indexed"] == 0
        assert result["total"] == 1
        assert result["unavailable_sources"][0]["document_id"] == str(doc.id)
        target = await active_embedding_collection(storage, "documents")
        assert target != "documents"
        migrated, _ = await raw.scroll(target, with_vectors=True)
        assert {p.id for p in migrated} == {0, 1, 2}
        assert document_store.read(doc.id) == before
        assert (await raw.scroll("documents", with_vectors=True))[0] == original
        assert [text for call in embedder.embed_all.await_args_list for text in call.args[0]] == [
            "Retained summary",
            "Retained full chunk",
        ]
        assert all(call.kwargs["role"] == "document" for call in embedder.embed_all.await_args_list)
        for point in migrated:
            if point.id:
                assert len(point.vector["dense"]) == 3
                assert point.vector["sparse"] == original[0].vector["sparse"]
                assert point.payload["doc_hash"] == "unchanged"

        # A second configured identity builds from the current complete generation.
        newer = EmbeddingClient(model="same-dimension-change", dim=3)
        newer.embed_single = AsyncMock(return_value=[0.0, 1.0, 0.0])
        newer.embed_all = AsyncMock(
            side_effect=lambda texts, **kwargs: [[0.0, 1.0, 0.0] for _ in texts]
        )
        engine = DocumentSearchEngine(storage, newer, vocab, "documents")
        # Reading stored text does not start that. Searching by meaning does.
        assert (await engine.get_document_chunks(doc.id))[1] == 1
        assert await active_embedding_collection(storage, "documents") == target
        async with engine.collection_operation(write=False):
            pass
        assert await active_embedding_collection(storage, "documents") != target
        with pytest.raises(EmbeddingMigrationError, match="superseded"):
            await indexer.update_document_tags_in_index(doc)
        assert document_store.read(doc.id) == before
        vocab.update_codebase_incremental.assert_not_called()
        await newer.close()
    finally:
        await embedder.close()
        await storage.close()


@pytest.mark.parametrize("tool", ["update_document_tags", "delete_document"])
async def test_source_metadata_unchanged_when_generation_unavailable(
    tool, document_store, sample_text, monkeypatch
):
    from mcp_docs.ops import documents

    doc = document_store.register(sample_text)
    indexer = AsyncMock()
    indexer.collection_operation = MagicMock(side_effect=RuntimeError("generation unavailable"))
    monkeypatch.setattr(singletons, "get_document_store", lambda: document_store)
    monkeypatch.setattr(singletons, "get_document_indexer", AsyncMock(return_value=indexer))
    args = {"document_id": str(doc.id)}
    if tool == "update_document_tags":
        args["tags"] = ["changed"]
    with pytest.raises(RuntimeError, match="generation unavailable"):
        await getattr(documents, tool)(**args)
    assert document_store.read(doc.id) == doc


@pytest.mark.parametrize("tool", ["update_document_tags", "delete_document"])
@pytest.mark.parametrize("document_id", ["invalid-uuid", str(uuid4())])
async def test_invalid_document_request_never_initializes_migration(
    tool, document_id, document_store, monkeypatch
):
    from mcp_docs.ops import documents

    get_indexer = AsyncMock()
    monkeypatch.setattr(singletons, "get_document_store", lambda: document_store)
    monkeypatch.setattr(singletons, "get_document_indexer", get_indexer)
    args = {"document_id": document_id}
    if tool == "update_document_tags":
        args["tags"] = ["tag"]
    await getattr(documents, tool)(**args)
    get_indexer.assert_not_awaited()


@pytest.mark.parametrize("tool", ["update_document_tags", "delete_document"])
async def test_source_and_index_mutations_share_generation_lock(
    tool, document_store, sample_text, monkeypatch
):
    from mcp_docs.ops import documents

    doc = document_store.register(sample_text)
    storage, embedder, vocab = components()
    indexer = DocumentIndexer(document_store, storage, embedder, vocab, "documents")
    lock = asyncio.Lock()
    updating = asyncio.Event()
    migration_attempted = asyncio.Event()
    observed = []

    @asynccontextmanager
    async def held(storage, logical_name):
        async with lock:
            yield

    monkeypatch.setattr("mcp_docs.embedding.embedding_collection_lock", held)
    monkeypatch.setattr(
        "mcp_docs.embedding.ensure_embedding_collection",
        AsyncMock(return_value=SimpleNamespace(physical_name="documents_generation_new")),
    )
    monkeypatch.setattr(singletons, "get_document_store", lambda: document_store)
    monkeypatch.setattr(singletons, "get_document_indexer", AsyncMock(return_value=indexer))
    monkeypatch.setattr(singletons, "get_integrity_manager", MagicMock())

    async def write_index(*args, **kwargs):
        assert lock.locked()
        updating.set()
        await migration_attempted.wait()
        assert observed == []  # Migration cannot snapshot half the mutation.

    if tool == "delete_document":
        storage.delete_by_filter.side_effect = write_index
    else:
        storage.update_payload.side_effect = write_index

    async def migrate():
        await updating.wait()
        migration_attempted.set()
        async with lock:
            observed.append(document_store.read(doc.id))

    migration = asyncio.create_task(migrate())
    if tool == "delete_document":
        await documents.delete_document(str(doc.id))
    else:
        await documents.update_document_tags(str(doc.id), ["updated"])
    await migration
    assert observed == [None] if tool == "delete_document" else observed[0].tags == ["updated"]


async def test_duplicate_relocation_preflights_before_registry_change(
    document_store, sample_text, tmp_path, monkeypatch
):
    from mcp_docs.ops import documents

    doc = document_store.register(sample_text)
    relocated = tmp_path / "relocated.txt"
    relocated.write_bytes(sample_text.read_bytes())
    indexer = AsyncMock()
    indexer.collection_operation = MagicMock(side_effect=RuntimeError("superseded"))
    monkeypatch.setattr(singletons, "get_document_store", lambda: document_store)
    monkeypatch.setattr(singletons, "get_document_indexer", AsyncMock(return_value=indexer))
    with pytest.raises(RuntimeError, match="superseded"):
        await documents.register_document(str(relocated))
    assert document_store.read(doc.id) == doc


@pytest.mark.parametrize("all_roots", [False, True])
async def test_scan_locks_registry_changes_but_enqueues_after_unlock(
    all_roots, document_store, sample_text, monkeypatch
):
    from mcp_docs.tools import roots

    root = document_store.add_root(str(sample_text.parent))
    storage, embedder, vocab = components()
    indexer = DocumentIndexer(document_store, storage, embedder, vocab, "documents")
    held = False

    @asynccontextmanager
    async def lock(storage, logical_name):
        nonlocal held
        held = True
        try:
            yield
        finally:
            held = False

    async def scan(*args):
        assert held
        enqueue, delete, _ = args[-3:]
        await enqueue(uuid4(), sample_text)
        await delete(uuid4())
        result = SimpleNamespace(to_dict=lambda: {"scanned": True})
        return [result] if all_roots else result

    async def enqueue(*args):
        assert not held

    scanner = AsyncMock()
    scanner.scan_root.side_effect = scan
    scanner.scan_all_roots.side_effect = scan
    processor = AsyncMock()
    processor.enqueue.side_effect = enqueue
    monkeypatch.setattr("mcp_docs.embedding.embedding_collection_lock", lock)
    monkeypatch.setattr(
        "mcp_docs.embedding.ensure_embedding_collection",
        AsyncMock(return_value=SimpleNamespace(physical_name="documents_generation_new")),
    )
    monkeypatch.setattr(singletons, "get_document_store", lambda: document_store)
    monkeypatch.setattr(singletons, "get_document_indexer", AsyncMock(return_value=indexer))
    monkeypatch.setattr(singletons, "get_document_scanner", AsyncMock(return_value=scanner))
    monkeypatch.setattr(singletons, "get_document_processor", AsyncMock(return_value=processor))
    if all_roots:
        await roots.manage_roots("scan")
    else:
        await roots.manage_roots("scan", root.path)
    processor.enqueue.assert_awaited_once()


async def test_deleted_duplicate_is_enqueued_as_new_registration(
    document_store, sample_text, tmp_path, monkeypatch
):
    from mcp_docs.ops import documents

    old = document_store.register(sample_text)
    relocated = tmp_path / "new.txt"
    relocated.write_bytes(sample_text.read_bytes())

    @asynccontextmanager
    async def operation(**kwargs):
        document_store.delete(old.id)
        yield

    indexer = AsyncMock()
    indexer.collection_operation = operation
    processor = AsyncMock()
    monkeypatch.setattr(singletons, "get_document_store", lambda: document_store)
    monkeypatch.setattr(singletons, "get_document_indexer", AsyncMock(return_value=indexer))
    monkeypatch.setattr(singletons, "get_document_processor", AsyncMock(return_value=processor))
    result = await documents.register_document(str(relocated))
    new = document_store.get_by_path(str(relocated))
    assert new.id != old.id
    assert not result.get("already_registered")
    processor.enqueue.assert_awaited_once_with(new.id)
    indexer.relocate_document.assert_not_awaited()


async def test_deferred_enqueue_continues_after_failure(tmp_path):
    from mcp_docs.ops.roots import _enqueue_pending

    processor = AsyncMock()
    processor.enqueue.side_effect = [RuntimeError("queue failure"), None]
    pending = {uuid4(): tmp_path / "first", uuid4(): tmp_path / "second"}
    result = SimpleNamespace(root_path=str(tmp_path), errors=[])
    await _enqueue_pending(processor, pending, [result])
    assert processor.enqueue.await_count == 2
    assert result.errors == [f"{tmp_path / 'first'}: enqueue failed: queue failure"]


async def test_deferred_queue_rejection_is_visible(tmp_path):
    from mcp_docs.ops.roots import _enqueue_pending

    processor = AsyncMock()
    processor.enqueue.side_effect = [False, True]
    result = SimpleNamespace(root_path=str(tmp_path), errors=[])
    await _enqueue_pending(
        processor, {uuid4(): tmp_path / "one", uuid4(): tmp_path / "two"}, [result]
    )
    assert processor.enqueue.await_count == 2
    assert len(result.errors) == 1
    assert "Processing queue rejected" in result.errors[0]


async def test_deferred_enqueue_errors_respect_scanner_cap(tmp_path, caplog):
    from mcp_docs.ops.roots import _enqueue_pending
    from mcp_docs.scanning.scanner import MAX_ERRORS

    processor = AsyncMock()
    processor.enqueue.return_value = False
    result = SimpleNamespace(root_path=str(tmp_path), errors=["prior"] * (MAX_ERRORS - 1))
    pending = {uuid4(): tmp_path / str(i) for i in range(3)}
    await _enqueue_pending(processor, pending, [result])
    assert processor.enqueue.await_count == 3
    assert len(result.errors) == MAX_ERRORS
    assert len(caplog.records) == 1


def test_processing_attempt_survives_metadata_changes(document_store, sample_text):
    doc = document_store.register(sample_text)
    attempt = document_store.mark_queued(doc.id)
    assert document_store.claim(doc.id, attempt)
    document_store.update(doc.id, title="Unrelated metadata change")
    failed = ExtractionStatus.FAILED
    assert document_store.end_processing_attempt(doc.id, attempt, failed, "extraction failure")
    document = document_store.read(doc.id)
    assert (document.extraction_status, document.extraction_error) == (failed, "extraction failure")


def test_new_processing_attempt_rejects_old_failure(document_store, sample_text):
    doc = document_store.register(sample_text)
    old = document_store.mark_queued(doc.id)
    assert document_store.claim(doc.id, old)
    new = document_store.mark_queued(doc.id)
    assert document_store.claim(doc.id, new) and old != new
    assert not document_store.claim(doc.id, old)
    failed = ExtractionStatus.FAILED
    assert not document_store.end_processing_attempt(doc.id, old, failed, "stale failure")
    assert document_store.read(doc.id).extraction_status == ExtractionStatus.PROCESSING
    assert document_store.end_processing_attempt(doc.id, new, failed, "current failure")


async def test_unavailable_index_keeps_the_extraction(document_store, sample_text):
    """Its error is not one of the document, which the next server start retries."""
    from mcp_docs.processing.queue import DocumentProcessor, ProcessingStatus, ProcessingTask

    doc = document_store.register(sample_text)
    indexer = AsyncMock()
    indexer.index_document.side_effect = RuntimeError("superseded")
    extractor = MagicMock()
    extractor.extract.return_value = ExtractedContent(
        text="Extracted text", title="New title", page_count=1, word_count=2
    )
    processor = DocumentProcessor(
        document_store, indexer=indexer, extractor=extractor, require_indexing=True
    )
    try:
        task = ProcessingTask(doc.id, document_store.mark_queued(doc.id))
        result = await processor._process(task)
        assert (result.status, result.error) == (ProcessingStatus.FAILED, "superseded")
        current = document_store.read(doc.id)
        assert current.title == "New title"
        assert current.extraction_status == ExtractionStatus.EXTRACTED
        assert current.extraction_error == "superseded"
        await processor.recover()
        assert processor.queue.qsize() == 1
    finally:
        processor._executor.shutdown(wait=True)


async def test_stale_worker_failure_preserves_newer_indexed_attempt(document_store, sample_text):
    from mcp_docs.processing.queue import DocumentProcessor, ProcessingStatus, ProcessingTask

    doc = document_store.register(sample_text)

    async def superseded(*args, **kwargs):
        document_store.update(doc.id, extraction_status=ExtractionStatus.INDEXED)
        raise RuntimeError("superseded")

    indexer = AsyncMock()
    indexer.index_document.side_effect = superseded
    processor = DocumentProcessor(document_store, indexer=indexer, require_indexing=True)
    try:
        task = ProcessingTask(doc.id, document_store.mark_queued(doc.id))
        result = await processor._process(task)
        assert result.status == ProcessingStatus.FAILED
        assert document_store.read(doc.id).extraction_status == ExtractionStatus.INDEXED
        assert document_store.read(doc.id).extraction_error is None
    finally:
        processor._executor.shutdown(wait=True)
