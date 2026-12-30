"""Repair the shared vocabulary without opening the registry or binding an embedder."""

import json
import sqlite3
from contextlib import asynccontextmanager, closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from vector_core import EmbeddingClient, GlobalVocabulary, QdrantStorage, sparse_to_qdrant
from vector_core.storage import embedding_migration
from vector_core.storage.embedding_fragments import FRAGMENT_KEY
from vector_core.storage.models import Record, SparseVector

from mcp_docs import cli, singletons
from mcp_docs.indexing.indexer import DOCS_CODEBASE_ID, DocumentIndexer
from mcp_docs.models import ExtractionStatus
from mcp_docs.ops.indexing import repair_vocabulary
from tests.test_vocabulary_accounting import FakeStorage, _doc_freq


@pytest.fixture
def vocab(tmp_path, monkeypatch):
    vocabulary = GlobalVocabulary(tmp_path / "vocab.db")
    monkeypatch.setattr(GlobalVocabulary, "get_instance", MagicMock(return_value=vocabulary))
    yield vocabulary
    vocabulary.close()


@pytest.fixture
def reader(monkeypatch):
    """The real discovery and scroll code sees only read methods and two points per page."""
    points = FakeStorage()
    alias = SimpleNamespace(alias_name="documents__active", collection_name="retained")

    async def scroll(collection, *, scroll_filter, offset, limit, with_payload, with_vectors):
        assert collection == "retained"
        assert with_vectors in (False, ["sparse"])
        page, offset = await points.scroll(collection, scroll_filter, offset, min(2, limit))
        return [
            Record(
                id=record.id,
                payload={k: v for k, v in record.payload.items() if k in with_payload},
                vector=record.vector if with_vectors else None,
            )
            for record in page
        ], offset

    client = SimpleNamespace(
        get_aliases=AsyncMock(return_value=SimpleNamespace(aliases=[alias])),
        scroll=AsyncMock(side_effect=scroll),
        points=points.points,
    )
    monkeypatch.setattr(QdrantStorage, "_get_client", AsyncMock(return_value=client))
    monkeypatch.setenv("VECTOR_COLLECTION_NAME", "documents")
    monkeypatch.setattr(singletons, "get_document_store", MagicMock(side_effect=AssertionError))
    monkeypatch.setattr(EmbeddingClient, "from_settings", MagicMock(side_effect=AssertionError))
    monkeypatch.setattr(
        "mcp_docs.embedding.ensure_embedding_collection", AsyncMock(side_effect=AssertionError)
    )
    monkeypatch.setattr(cli, "_configure_logging", MagicMock())
    return client


def point(owner, text, kind="doc_chunk", sparse=None, **extra):
    return Record(
        id=str(uuid4()),
        payload={"document_id": str(owner), "type": kind, "content": text, **extra},
        vector={"sparse": sparse} if sparse is not None else None,
    )


def test_cli_previews_without_opening_vocabulary_and_only_applies_explicitly(reader, vocab, capsys):
    owner = uuid4()
    reader.points.update(enumerate([point(owner, "alpha", "document"), point(owner, "beta")]))
    vocab.register_codebase(DOCS_CODEBASE_ID, [{"ghost"}])
    assert cli.main(["repair-vocabulary"]) == 0
    preview = capsys.readouterr()
    assert "documents: 1" in preview.out and "text_points: 2" in preview.out
    assert "--apply" in preview.err and "root" not in preview.err
    GlobalVocabulary.get_instance.assert_not_called()
    assert reader.scroll.await_args.kwargs["with_vectors"] is False
    assert "content" not in reader.scroll.await_args.kwargs["with_payload"]
    assert _doc_freq(vocab, "ghost") == 1

    assert cli.main(["--json", "repair-vocabulary", "--apply"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "dry_run": False,
        "collection": "retained",
        "documents": 1,
        "text_points": 2,
        "terms": 2,
    }
    assert _doc_freq(vocab, "ghost") == 0 and _doc_freq(vocab, "beta") == 1


async def test_repair_counts_canonical_points_once_across_pages(
    reader, vocab, document_store, tmp_path
):
    documents = []
    for status in (ExtractionStatus.QUEUED, ExtractionStatus.FAILED):
        path = tmp_path / f"{status}.txt"
        path.write_text(str(status))
        doc = document_store.register(path)
        documents.append(document_store.update(doc.id, extraction_status=status))
        path.unlink()
    queued, failed = documents
    vocab.register_codebase("other", [{"shared", "outside"}])
    vocab.register_codebase(DOCS_CODEBASE_ID, [{"ghost", "max", "retries"}])
    old_split = sparse_to_qdrant(vocab.vectorize_document("max retries"))
    marker = {
        "schema": 1,
        "parent_id": 1,
        "index": 1,
        "count": 2,
        "source_hash": "a" * 64,
        "start": 1,
        "end": 2,
    }
    records = [
        point(queued.id, "shared shared", "document"),
        point(failed.id, "shared beta"),
        point(uuid4(), "the", sparse=SparseVector(indices=[], values=[])),
        point(queued.id, "max_retries", sparse=old_split),
        point(queued.id, "shared alpha", sparse=SparseVector(indices=[1000000], values=[1.0])),
        point(failed.id, "fragment", **{FRAGMENT_KEY: marker}),
        point(uuid4(), "visual", "doc_page"),
        point(uuid4(), "unrelated", "note"),
    ]
    reader.points.update(enumerate(records))
    for _ in range(2):
        result = await repair_vocabulary(apply=True)
        assert result["documents"] == 3 and result["text_points"] == 5 and result["terms"] == 5
        assert vocab.get_codebase_doc_count(DOCS_CODEBASE_ID) == 3
        assert _doc_freq(vocab, "shared") == 3
        for term in ("outside", "max", "retries", "alpha", "beta"):
            assert _doc_freq(vocab, term) == 1
        for term in ("max_retries", "ghost", "fragment", "visual", "unrelated"):
            assert _doc_freq(vocab, term) == 0
    assert [document_store.read(doc.id) for doc in documents] == documents
    # The next edit or removal must subtract the exact terms the repair just credited.
    async with QdrantStorage() as storage:
        indexer = DocumentIndexer(
            document_store, storage, global_vocab=vocab, collection_name="retained"
        )
        expected = {"shared", "max", "retries", "alpha"}
        assert await indexer._indexed_token_set(queued.id) == (True, expected)


async def test_repair_batches_document_sets_and_recovers_sparse_only_points(reader, vocab):
    vocab.register_codebase(DOCS_CODEBASE_ID, [{"legacy"}])
    sparse = sparse_to_qdrant(vocab.vectorize_document("legacy"))
    records = [point(uuid4(), None, sparse=sparse) for _ in range(65)]
    reader.points.update(enumerate(records))
    result = await repair_vocabulary(apply=True)
    assert result["documents"] == _doc_freq(vocab, "legacy") == len(records)
    batches = [
        call.kwargs["scroll_filter"].must[-1].match.any
        for call in reader.scroll.await_args_list
        if call.kwargs["with_vectors"] and call.kwargs["offset"] is None
    ]
    assert len(batches) == 2 and sum(map(len, batches)) == len(records)


async def test_lock_spans_discovery_scroll_and_registration(reader, vocab, monkeypatch):
    events = []
    record = point(uuid4(), "retained")

    @asynccontextmanager
    async def lock(storage, logical_name):
        assert logical_name == "documents"
        events.append("lock")
        try:
            yield
        finally:
            events.append("unlock")

    monkeypatch.setattr(embedding_migration, "embedding_collection_lock", lock)
    aliases = reader.get_aliases.return_value
    reader.get_aliases.side_effect = lambda: events.append("discover") or aliases
    reader.scroll.side_effect = lambda *a, **kw: events.append("scroll") or ([record], None)
    monkeypatch.setattr(vocab, "register_codebase_frequencies", lambda *a: events.append("write"))
    assert (await repair_vocabulary(apply=True))["documents"] == 1
    assert events == ["lock", "discover", "scroll", "scroll", "write", "unlock"]


def test_missing_collection_is_not_an_empty_corpus(reader, vocab, capsys):
    reader.get_aliases.return_value.aliases.clear()
    reader.get_collections = AsyncMock(return_value=SimpleNamespace(collections=[]))
    assert cli.main(["repair-vocabulary", "--apply", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "collection_not_found"
    reader.scroll.assert_not_awaited()
    GlobalVocabulary.get_instance.assert_not_called()


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("scroll", "lost second page"),
        ("incomplete", "counts changed"),
        ("document_id", "no document ID"),
        ("content", "no recoverable terms"),
        ("write", "write denied"),
    ],
)
async def test_failed_repair_keeps_previous_contribution(reader, vocab, failure, reason):
    vocab.register_codebase(DOCS_CODEBASE_ID, [{"previous"}])
    before = vocab.get_codebase_stats(DOCS_CODEBASE_ID)
    records = [point(uuid4(), "replacement") for _ in range(3)]
    if failure == "scroll":
        reader.scroll.side_effect = [(records, None), (records[:2], 2), OSError("lost second page")]
    elif failure == "incomplete":
        reader.scroll.side_effect = [(records, None), (records[:2], None)]
    elif failure == "write":
        with closing(sqlite3.connect(vocab.db_path)) as conn:
            conn.execute("""
                CREATE TRIGGER abort_write BEFORE INSERT ON codebase_contributions BEGIN
                    SELECT RAISE(ABORT, 'write denied');
                END
            """)
    else:
        del records[-1].payload[failure]
    reader.points.update(enumerate(records))
    result = await repair_vocabulary(apply=True)
    assert result["error_code"] == "internal_error" and reason in result["message"]
    assert vocab.get_codebase_stats(DOCS_CODEBASE_ID) == before
    assert _doc_freq(vocab, "previous") == 1 and _doc_freq(vocab, "replacement") == 0
